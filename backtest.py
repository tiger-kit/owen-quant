"""事件驱动回测引擎。

简化撮合规则：
- stop 单：当 K 线 high ≥ entry（多）或 low ≤ entry（空）时触发，成交价 = entry（保守）
- limit 单：当 K 线 low ≤ entry（多）或 high ≥ entry（空）时触发，成交价 = entry
- market 单：信号 K 收盘价立即成交
- 持仓中：先检查止损（保守先判负面），再检查止盈，最后判断超时与反向信号
- 手续费 + 滑点统一从 PnL 中扣除
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd

from config import Config
from signals import Signal
from strategy import ScalpStrategy


@dataclass
class Position:
    side: str
    entry: float
    stop: float
    target: float
    size: float
    open_bar: int
    source: str
    entry_order_type: str  # "limit" / "stop" / "market" — 决定入场是 maker 还是 taker


@dataclass
class Trade:
    side: str
    source: str
    entry_price: float
    exit_price: float
    stop: float
    target: float
    size: float
    open_bar: int
    close_bar: int
    open_time: pd.Timestamp
    close_time: pd.Timestamp
    pnl: float
    pnl_pct: float
    reason: str


@dataclass
class BacktestResult:
    trades: List[Trade] = field(default_factory=list)
    equity: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    daily_pnl: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))


def _position_size(equity: float, entry: float, stop: float, risk: float) -> float:
    dist = abs(entry - stop)
    if dist <= 0:
        return 0.0
    return (equity * risk) / dist


def _entry_fee_rate(order_type: str, cfg: Config) -> float:
    # 限价单 = maker；stop/market 单 = taker
    return cfg.execution.maker_fee if order_type == "limit" else cfg.execution.taker_fee


def _exit_fee_rate(reason: str, cfg: Config) -> float:
    # target 命中 → 用挂出的限价止盈单平仓 = maker
    # stop / timeout → 市价平 = taker
    return cfg.execution.maker_fee if reason == "target" else cfg.execution.taker_fee


def _apply_costs(
    pnl: float,
    size: float,
    entry: float,
    exit_price: float,
    cfg: Config,
    entry_order_type: str,
    exit_reason: str,
) -> float:
    entry_fee_rate = _entry_fee_rate(entry_order_type, cfg)
    exit_fee_rate = _exit_fee_rate(exit_reason, cfg)
    fees = entry * size * entry_fee_rate + exit_price * size * exit_fee_rate
    # 滑点：仅在 taker 侧承担（maker 限价单成交价就是挂单价，无滑点）
    entry_slip = 0.0 if entry_order_type == "limit" else entry * size * cfg.execution.slippage
    exit_slip = 0.0 if exit_reason == "target" else exit_price * size * cfg.execution.slippage
    return pnl - fees - entry_slip - exit_slip


def run(df: pd.DataFrame, cfg: Config, htf_df: pd.DataFrame | None = None) -> BacktestResult:
    strat = ScalpStrategy(cfg, htf_df=htf_df)
    df = strat.prepare(df)

    equity = cfg.initial_capital
    equity_curve: List[tuple[pd.Timestamp, float]] = []
    pending: List[tuple[Signal, int]] = []  # (signal, expire_bar)
    position: Optional[Position] = None
    trades: List[Trade] = []

    # 日内风控
    daily_state = {"date": None, "loss_count": 0, "start_equity": equity, "blocked": False}

    n = len(df)
    cols = df.columns

    for i in range(n):
        bar = df.iloc[i]
        ts = df.index[i]

        # 日切：重置当日风控
        cur_date = ts.date()
        if daily_state["date"] != cur_date:
            daily_state.update(date=cur_date, loss_count=0, start_equity=equity, blocked=False)

        # —— 1. 处理已有持仓 ——
        if position is not None:
            exit_price = None
            reason = None

            if position.side == "long":
                if bar["low"] <= position.stop:
                    exit_price, reason = position.stop, "stop"
                elif bar["high"] >= position.target:
                    exit_price, reason = position.target, "target"
            else:
                if bar["high"] >= position.stop:
                    exit_price, reason = position.stop, "stop"
                elif bar["low"] <= position.target:
                    exit_price, reason = position.target, "target"

            # 超时
            if exit_price is None and (i - position.open_bar) >= cfg.strategy.max_holding_bars:
                exit_price, reason = bar["close"], "timeout"

            if exit_price is not None:
                if position.side == "long":
                    raw = (exit_price - position.entry) * position.size
                else:
                    raw = (position.entry - exit_price) * position.size
                pnl = _apply_costs(
                    raw, position.size, position.entry, exit_price, cfg,
                    entry_order_type=position.entry_order_type, exit_reason=reason,
                )
                equity += pnl

                trades.append(
                    Trade(
                        side=position.side,
                        source=position.source,
                        entry_price=position.entry,
                        exit_price=exit_price,
                        stop=position.stop,
                        target=position.target,
                        size=position.size,
                        open_bar=position.open_bar,
                        close_bar=i,
                        open_time=df.index[position.open_bar],
                        close_time=ts,
                        pnl=pnl,
                        pnl_pct=pnl / cfg.initial_capital,
                        reason=reason,
                    )
                )
                if pnl < 0:
                    daily_state["loss_count"] += 1
                position = None

        # —— 2. 日内风控触发后跳过新开仓 ——
        if equity <= 0:
            equity_curve.append((ts, equity))
            break

        daily_dd = (daily_state["start_equity"] - equity) / max(daily_state["start_equity"], 1)
        if (
            daily_dd >= cfg.strategy.daily_loss_limit
            or daily_state["loss_count"] >= cfg.strategy.daily_loss_count_limit
        ):
            daily_state["blocked"] = True

        # —— 3. 检查 pending 订单（限价/止损单） ——
        if position is None and not daily_state["blocked"]:
            still_pending: List[tuple[Signal, int]] = []
            for sig, expire in pending:
                if i > expire:
                    continue
                filled = False
                fill_price = None
                if sig.order_type == "stop":
                    if sig.side == "long" and bar["high"] >= sig.entry:
                        fill_price = max(sig.entry, bar["open"])
                        filled = True
                    elif sig.side == "short" and bar["low"] <= sig.entry:
                        fill_price = min(sig.entry, bar["open"])
                        filled = True
                elif sig.order_type == "limit":
                    if sig.side == "long" and bar["low"] <= sig.entry:
                        fill_price = sig.entry
                        filled = True
                    elif sig.side == "short" and bar["high"] >= sig.entry:
                        fill_price = sig.entry
                        filled = True

                if filled and position is None:
                    size = _position_size(equity, fill_price, sig.stop, cfg.strategy.risk_per_trade)
                    if size > 0:
                        position = Position(
                            side=sig.side,
                            entry=fill_price,
                            stop=sig.stop,
                            target=sig.target,
                            size=size,
                            open_bar=i,
                            source=sig.source,
                            entry_order_type=sig.order_type,
                        )
                else:
                    still_pending.append((sig, expire))
            pending = still_pending

        # —— 4. 生成新信号 ——
        if not daily_state["blocked"] and position is None and len(pending) < 4:
            new_sigs = strat.signals_at(i, df)
            for sig in new_sigs:
                if sig.order_type == "market":
                    fill_price = bar["close"]
                    size = _position_size(equity, fill_price, sig.stop, cfg.strategy.risk_per_trade)
                    if size > 0 and position is None:
                        position = Position(
                            side=sig.side,
                            entry=fill_price,
                            stop=sig.stop,
                            target=sig.target,
                            size=size,
                            open_bar=i,
                            source=sig.source,
                            entry_order_type=sig.order_type,
                        )
                        break
                else:
                    pending.append((sig, i + sig.expire_bars))

        equity_curve.append((ts, equity))

    eq_series = pd.Series(
        [v for _, v in equity_curve], index=[t for t, _ in equity_curve], name="equity"
    )

    daily_pnl = pd.Series(
        [t.pnl for t in trades],
        index=[t.close_time for t in trades],
    ).resample("1D").sum() if trades else pd.Series(dtype=float)

    return BacktestResult(trades=trades, equity=eq_series, daily_pnl=daily_pnl)


def summarize(res: BacktestResult, cfg: Config) -> dict:
    trades = res.trades
    if not trades:
        return {
            "trades": 0, "win_rate": 0.0, "pnl": 0.0, "pnl_pct": 0.0,
            "final_equity": cfg.initial_capital, "avg_win": 0.0, "avg_loss": 0.0,
            "profit_factor": 0.0, "max_dd": 0.0, "by_source": {}, "by_month": {},
        }

    pnl_total = sum(t.pnl for t in trades)
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]
    win_rate = len(wins) / len(trades)

    avg_win = sum(t.pnl for t in wins) / len(wins) if wins else 0.0
    avg_loss = sum(t.pnl for t in losses) / len(losses) if losses else 0.0
    profit_factor = (sum(t.pnl for t in wins) / abs(sum(t.pnl for t in losses))) if losses else float("inf")

    eq = res.equity
    roll_max = eq.cummax()
    dd = (eq - roll_max) / roll_max
    max_dd = dd.min()

    by_source: dict = {}
    for t in trades:
        s = by_source.setdefault(t.source, {"n": 0, "win": 0, "pnl": 0.0})
        s["n"] += 1
        s["win"] += 1 if t.pnl > 0 else 0
        s["pnl"] += t.pnl

    # 按月稳定性
    by_month: dict = {}
    for t in trades:
        key = t.close_time.strftime("%Y-%m")
        m = by_month.setdefault(key, {"n": 0, "win": 0, "pnl": 0.0})
        m["n"] += 1
        m["win"] += 1 if t.pnl > 0 else 0
        m["pnl"] += t.pnl

    return {
        "trades": len(trades),
        "win_rate": win_rate,
        "pnl": pnl_total,
        "pnl_pct": pnl_total / cfg.initial_capital,
        "final_equity": eq.iloc[-1] if len(eq) else cfg.initial_capital,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": profit_factor,
        "max_dd": max_dd,
        "by_source": by_source,
        "by_month": by_month,
    }
