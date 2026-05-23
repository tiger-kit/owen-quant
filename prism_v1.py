"""Prism v1：regime-aware 动量 + 均值回归组合策略。

核心思想：
1. 用日线 regime 决定当前用哪个子策略（动量 / 反转）
2. trend regime → 4h Donchian breakout + ATR trailing（顺势）
3. range regime → 1h Bollinger 反转 + RSI 过滤（逆势）

与 PDF/PA 策略的本质区别：
- 不再把每个突破都视为"会失败" → 在趋势市跟突破
- 在震荡市才做反转，且要求双重确认（BB + RSI）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import pandas as pd

from data_loader import load_klines


# ----------------------- Config -----------------------
@dataclass
class Params:
    # Regime (1d)
    ema_fast: int = 20
    ema_slow: int = 50
    adx_period: int = 14
    adx_trend: float = 25.0   # ADX > 25 视为强趋势
    adx_range: float = 20.0   # ADX < 20 视为震荡

    # 动量子策略（4h）
    momentum_donchian: int = 40
    momentum_atr_period: int = 14
    momentum_trail_mult: float = 3.0
    momentum_long_only: bool = False  # 双向

    # 反转子策略（1h）
    rev_bb_period: int = 20
    rev_bb_std: float = 2.0
    rev_rsi_period: int = 14
    rev_rsi_oversold: float = 30.0
    rev_rsi_overbought: float = 70.0
    rev_atr_period: int = 14
    rev_stop_atr: float = 1.5
    rev_target_atr: float = 1.5  # 回到 BB 中线 ≈ 1.5 ATR
    rev_max_bars: int = 24       # 1h × 24 = 1 天

    # 风控 & 成本
    risk_per_trade: float = 0.005
    max_concurrent: int = 1
    daily_loss_limit: float = 0.03
    taker_fee: float = 0.0004
    maker_fee: float = 0.0002
    slippage: float = 0.0002
    initial_capital: float = 10000.0


# ----------------------- Indicators -----------------------
def _atr(df: pd.DataFrame, n: int) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def _adx(df: pd.DataFrame, n: int) -> pd.Series:
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = up.where((up > dn) & (up > 0), 0.0)
    minus_dm = dn.where((dn > up) & (dn > 0), 0.0)
    atr_v = _atr(df, n) * n
    plus_di = 100 * plus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr_v.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr_v.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0)


def _rsi(close: pd.Series, n: int) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ru = up.ewm(alpha=1 / n, adjust=False).mean()
    rd = down.ewm(alpha=1 / n, adjust=False).mean()
    rs = ru / rd.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


# ----------------------- Regime (1d) -----------------------
def build_1d_regime(df_1d: pd.DataFrame, p: Params) -> pd.DataFrame:
    """Return 1d DataFrame with regime column: trend_up/trend_down/range/undefined."""
    out = df_1d.copy()
    out["ema_fast"] = out["close"].ewm(span=p.ema_fast, adjust=False).mean()
    out["ema_slow"] = out["close"].ewm(span=p.ema_slow, adjust=False).mean()
    out["adx"] = _adx(out, p.adx_period)

    regime = pd.Series("undefined", index=out.index, dtype="object")
    cond_up = (out["close"] > out["ema_fast"]) & (out["ema_fast"] > out["ema_slow"]) & (out["adx"] > p.adx_trend)
    cond_dn = (out["close"] < out["ema_fast"]) & (out["ema_fast"] < out["ema_slow"]) & (out["adx"] > p.adx_trend)
    cond_rng = (out["adx"] < p.adx_range) & ~cond_up & ~cond_dn
    regime[cond_up] = "trend_up"
    regime[cond_dn] = "trend_down"
    regime[cond_rng] = "range"
    out["regime"] = regime
    return out


def align_regime_to_ltf(ltf_df: pd.DataFrame, regime_1d: pd.DataFrame) -> pd.Series:
    """把 1d regime 对齐到任意 LTF 时间轴。"""
    r = regime_1d[["regime"]].copy()
    # 1d 收盘 = 次日 00:00 UTC，平移使过滤无 lookahead
    r.index = r.index + pd.Timedelta(days=1)
    merged = pd.merge_asof(
        ltf_df.reset_index().rename(columns={ltf_df.index.name or "index": "ts"}),
        r.reset_index().rename(columns={r.index.name or "index": "ts"}),
        on="ts",
        direction="backward",
    ).set_index("ts")
    return merged["regime"].fillna("undefined")


# ----------------------- Subsystem 1: Momentum (4h) -----------------------
def momentum_indicators(df: pd.DataFrame, p: Params) -> pd.DataFrame:
    out = df.copy()
    out["dch"] = out["high"].rolling(p.momentum_donchian).max().shift(1)
    out["dcl"] = out["low"].rolling(p.momentum_donchian).min().shift(1)
    out["atr"] = _atr(out, p.momentum_atr_period)
    return out


# ----------------------- Subsystem 2: Mean Reversion (1h) -----------------------
def reversion_indicators(df: pd.DataFrame, p: Params) -> pd.DataFrame:
    out = df.copy()
    out["bb_mid"] = out["close"].rolling(p.rev_bb_period).mean()
    out["bb_std"] = out["close"].rolling(p.rev_bb_period).std()
    out["bb_up"] = out["bb_mid"] + p.rev_bb_std * out["bb_std"]
    out["bb_dn"] = out["bb_mid"] - p.rev_bb_std * out["bb_std"]
    out["rsi"] = _rsi(out["close"], p.rev_rsi_period)
    out["atr"] = _atr(out, p.rev_atr_period)
    return out


# ----------------------- Backtest engine -----------------------
@dataclass
class Position:
    side: str
    entry: float
    size: float
    bar: int
    subsystem: str  # "momentum" / "reversion"
    # 动量：trailing stop
    trail_stop: Optional[float] = None
    # 反转：固定 stop/target + 持仓上限
    stop: Optional[float] = None
    target: Optional[float] = None
    max_close_bar: Optional[int] = None


@dataclass
class Trade:
    side: str
    subsystem: str
    entry: float
    exit: float
    size: float
    pnl: float
    open_ts: pd.Timestamp
    close_ts: pd.Timestamp
    reason: str


def _cost(entry: float, exit_p: float, size: float, p: Params, exit_is_target: bool) -> float:
    # 入场动量用 stop 触发 = taker；反转用 limit = maker
    entry_rate = p.taker_fee  # 这版动量入场也是市价/止损，统一 taker
    exit_rate = p.maker_fee if exit_is_target else p.taker_fee
    fees = entry * size * entry_rate + exit_p * size * exit_rate
    entry_slip = entry * size * p.slippage
    exit_slip = 0 if exit_is_target else exit_p * size * p.slippage
    return fees + entry_slip + exit_slip


def run_backtest(
    df_4h: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_1d: pd.DataFrame,
    p: Params,
) -> dict:
    # 1) Regime
    regime_1d = build_1d_regime(df_1d, p)
    df_4h = momentum_indicators(df_4h, p)
    df_1h = reversion_indicators(df_1h, p)
    df_4h["regime"] = align_regime_to_ltf(df_4h, regime_1d)
    df_1h["regime"] = align_regime_to_ltf(df_1h, regime_1d)

    # 2) 合并时间轴：用 1h 作为主时间轴（更细），4h 信号在每个 4h 边界判断
    # 简化：分别处理两个子策略，最后合并交易
    momentum_trades = _run_momentum(df_4h, p)
    reversion_trades = _run_reversion(df_1h, p)

    all_trades = momentum_trades + reversion_trades
    all_trades.sort(key=lambda t: t.open_ts)

    return _summarize(all_trades, p)


def _run_momentum(df: pd.DataFrame, p: Params) -> list[Trade]:
    pos: Optional[Position] = None
    trades: list[Trade] = []
    for i in range(len(df)):
        row = df.iloc[i]
        # 1) 持仓中更新 trailing stop 与检查出场
        if pos is not None and pos.subsystem == "momentum":
            if pos.side == "long":
                new_stop = row["close"] - p.momentum_trail_mult * row["atr"]
                if new_stop > pos.trail_stop:
                    pos.trail_stop = new_stop
                triggered = row["low"] <= pos.trail_stop
                exit_price = pos.trail_stop if triggered else None
            else:
                new_stop = row["close"] + p.momentum_trail_mult * row["atr"]
                if new_stop < pos.trail_stop:
                    pos.trail_stop = new_stop
                triggered = row["high"] >= pos.trail_stop
                exit_price = pos.trail_stop if triggered else None

            if exit_price is not None:
                raw = (exit_price - pos.entry) * pos.size if pos.side == "long" else (pos.entry - exit_price) * pos.size
                cost = _cost(pos.entry, exit_price, pos.size, p, exit_is_target=False)
                trades.append(Trade(
                    side=pos.side, subsystem="momentum",
                    entry=pos.entry, exit=exit_price, size=pos.size,
                    pnl=raw - cost,
                    open_ts=df.index[pos.bar], close_ts=df.index[i],
                    reason="trail_stop",
                ))
                pos = None

        # 2) 无持仓时入场
        if pos is None and pd.notna(row["dch"]) and pd.notna(row["atr"]) and row["atr"] > 0:
            regime = row["regime"]
            stop_dist = p.momentum_trail_mult * row["atr"]
            size = (p.initial_capital * p.risk_per_trade) / stop_dist  # 用初始资本简化

            if regime == "trend_up" and row["close"] > row["dch"]:
                pos = Position(
                    side="long", entry=row["close"], size=size, bar=i,
                    subsystem="momentum", trail_stop=row["close"] - stop_dist,
                )
            elif regime == "trend_down" and (not p.momentum_long_only) and row["close"] < row["dcl"]:
                pos = Position(
                    side="short", entry=row["close"], size=size, bar=i,
                    subsystem="momentum", trail_stop=row["close"] + stop_dist,
                )
    return trades


def _run_reversion(df: pd.DataFrame, p: Params) -> list[Trade]:
    pos: Optional[Position] = None
    trades: list[Trade] = []
    for i in range(len(df)):
        row = df.iloc[i]
        # 1) 持仓中检查 stop/target/超时
        if pos is not None and pos.subsystem == "reversion":
            exit_price = None
            reason = None
            if pos.side == "long":
                if row["low"] <= pos.stop:
                    exit_price, reason = pos.stop, "stop"
                elif row["high"] >= pos.target:
                    exit_price, reason = pos.target, "target"
            else:
                if row["high"] >= pos.stop:
                    exit_price, reason = pos.stop, "stop"
                elif row["low"] <= pos.target:
                    exit_price, reason = pos.target, "target"
            if exit_price is None and i >= pos.max_close_bar:
                exit_price, reason = row["close"], "timeout"

            if exit_price is not None:
                raw = (exit_price - pos.entry) * pos.size if pos.side == "long" else (pos.entry - exit_price) * pos.size
                cost = _cost(pos.entry, exit_price, pos.size, p, exit_is_target=(reason == "target"))
                trades.append(Trade(
                    side=pos.side, subsystem="reversion",
                    entry=pos.entry, exit=exit_price, size=pos.size,
                    pnl=raw - cost,
                    open_ts=df.index[pos.bar], close_ts=df.index[i],
                    reason=reason,
                ))
                pos = None

        # 2) 入场：仅 range regime 且 BB 触及 + RSI 极值
        if pos is None and pd.notna(row["bb_up"]) and pd.notna(row["atr"]) and row["atr"] > 0:
            if row["regime"] != "range":
                continue
            # 多头：close < bb_dn 且 RSI < oversold
            if row["close"] < row["bb_dn"] and row["rsi"] < p.rev_rsi_oversold:
                entry = row["close"]
                stop = entry - p.rev_stop_atr * row["atr"]
                target = row["bb_mid"]
                if target > entry and entry > stop:
                    size = (p.initial_capital * p.risk_per_trade) / (entry - stop)
                    pos = Position(
                        side="long", entry=entry, size=size, bar=i,
                        subsystem="reversion", stop=stop, target=target,
                        max_close_bar=i + p.rev_max_bars,
                    )
            elif row["close"] > row["bb_up"] and row["rsi"] > p.rev_rsi_overbought:
                entry = row["close"]
                stop = entry + p.rev_stop_atr * row["atr"]
                target = row["bb_mid"]
                if target < entry and entry < stop:
                    size = (p.initial_capital * p.risk_per_trade) / (stop - entry)
                    pos = Position(
                        side="short", entry=entry, size=size, bar=i,
                        subsystem="reversion", stop=stop, target=target,
                        max_close_bar=i + p.rev_max_bars,
                    )
    return trades


def _summarize(trades: list[Trade], p: Params) -> dict:
    if not trades:
        return {"trades": 0, "pnl_pct": 0.0, "win_rate": 0.0, "pf": 0.0, "max_dd": 0.0,
                "by_subsystem": {}, "by_month": {}}

    # 重建权益曲线（按交易关闭顺序累计）
    eq = p.initial_capital
    eq_points = []
    for t in sorted(trades, key=lambda x: x.close_ts):
        eq += t.pnl
        eq_points.append((t.close_ts, eq))
    eq_series = pd.Series([v for _, v in eq_points], index=[t for t, _ in eq_points])
    roll_max = eq_series.cummax()
    dd = (eq_series - roll_max) / roll_max
    max_dd = float(dd.min())

    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]
    pf = (sum(t.pnl for t in wins) / abs(sum(t.pnl for t in losses))) if losses else float("inf")

    by_subsystem: dict = {}
    for t in trades:
        s = by_subsystem.setdefault(t.subsystem, {"n": 0, "win": 0, "pnl": 0.0})
        s["n"] += 1
        s["win"] += 1 if t.pnl > 0 else 0
        s["pnl"] += t.pnl

    by_month: dict = {}
    for t in trades:
        key = pd.Timestamp(t.close_ts).strftime("%Y-%m")
        m = by_month.setdefault(key, {"n": 0, "win": 0, "pnl": 0.0})
        m["n"] += 1
        m["win"] += 1 if t.pnl > 0 else 0
        m["pnl"] += t.pnl

    pnl_total = sum(t.pnl for t in trades)
    return {
        "trades": len(trades),
        "pnl": pnl_total,
        "pnl_pct": pnl_total / p.initial_capital,
        "win_rate": len(wins) / len(trades),
        "avg_win": sum(t.pnl for t in wins) / len(wins) if wins else 0,
        "avg_loss": sum(t.pnl for t in losses) / len(losses) if losses else 0,
        "pf": pf,
        "max_dd": max_dd,
        "final_equity": float(eq_series.iloc[-1]),
        "by_subsystem": by_subsystem,
        "by_month": by_month,
        "trades_list": trades,
    }


# ----------------------- CLI -----------------------
def print_report(r: dict, label: str = "") -> None:
    print(f"\n=== {label} ===" if label else "\n=== 报告 ===")
    print(f"笔数={r['trades']}  胜率={r['win_rate']*100:.1f}%  PnL={r['pnl_pct']*100:+.2f}%  "
          f"PF={r['pf']:.2f}  MDD={r['max_dd']*100:.2f}%  avg_W=${r['avg_win']:.1f}  avg_L=${r['avg_loss']:.1f}")
    if r["by_subsystem"]:
        print("子系统分布:")
        for k, v in r["by_subsystem"].items():
            wr = f"{v['win']/v['n']*100:.0f}%" if v["n"] else "-"
            print(f"  {k}: 笔数={v['n']} 胜率={wr} PnL={v['pnl']:+.2f}")
    if r["by_month"]:
        print("按月分布:")
        cum = 0.0
        for ym in sorted(r["by_month"]):
            m = r["by_month"][ym]
            cum += m["pnl"]
            wr = f"{m['win']/m['n']*100:.0f}%" if m["n"] else "-"
            print(f"  {ym}: n={m['n']:>2} wr={wr:>5} pnl={m['pnl']:>+8.1f}  累计={cum:>+8.1f}")


def main():
    days = 365
    df_4h = load_klines("BTCUSDT", "4h", days)
    df_1h = load_klines("BTCUSDT", "1h", days)
    df_1d = load_klines("BTCUSDT", "1d", days)
    print(f"4h: {len(df_4h)}  1h: {len(df_1h)}  1d: {len(df_1d)}")

    p = Params()
    r = run_backtest(df_4h, df_1h, df_1d, p)
    print_report(r, f"Prism v1 默认参数 {days}d")


if __name__ == "__main__":
    main()
