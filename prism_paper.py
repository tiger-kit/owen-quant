"""Prism Paper Trading 引擎。

设计目标：长期运行（30-60 天），每 4h 整点收盘后判断一次。
不实际下单，仅模拟撮合 + 记录权益曲线。

用法:
    python prism_paper.py start --capital 10000           # 初始化（或 --reset 重置）
    python prism_paper.py tick                            # 跑一次心跳（cron 调用）
    python prism_paper.py status                          # 查看当前状态
    python prism_paper.py status --full                   # 含全部历史

策略配置：Donchian 40 + ATR×3 trailing + EMA200 过滤 + 双向（来自 v1.1 最佳配置）

状态文件：./paper_state.json
日志文件：./paper.log
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

from data_loader import load_klines
from prism_v1_1 import Params, compute_indicators


STATE_FILE = Path(__file__).parent / "paper_state.json"
LOG_FILE = Path(__file__).parent / "paper.log"


# ----------------------- State -----------------------
@dataclass
class PaperPosition:
    side: str
    entry: float
    size: float
    open_ts: str
    trail_stop: float


@dataclass
class PaperTrade:
    side: str
    entry: float
    exit: float
    size: float
    open_ts: str
    close_ts: str
    pnl: float
    reason: str


@dataclass
class PaperState:
    initial_capital: float = 10000.0
    equity: float = 10000.0
    start_time: str = ""
    last_update: str = ""
    last_processed_ts: str = ""    # 最近一根已处理 K 的开盘时间
    position: Optional[dict] = None
    trades: list[dict] = field(default_factory=list)
    params: dict = field(default_factory=dict)

    @classmethod
    def load(cls) -> "PaperState":
        if not STATE_FILE.exists():
            raise RuntimeError(f"状态文件不存在：{STATE_FILE}。请先运行 'start' 子命令初始化。")
        data = json.loads(STATE_FILE.read_text())
        return cls(**data)

    def save(self) -> None:
        STATE_FILE.write_text(json.dumps(asdict(self), indent=2, default=str))


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_now()}] {msg}"
    print(line)
    LOG_FILE.open("a").write(line + "\n")


# ----------------------- Subcommands -----------------------
def cmd_start(args: argparse.Namespace) -> None:
    if STATE_FILE.exists() and not args.reset:
        print(f"状态已存在 ({STATE_FILE})。加 --reset 强制重置。")
        sys.exit(1)
    p = Params(direction=args.direction)
    state = PaperState(
        initial_capital=args.capital,
        equity=args.capital,
        start_time=_now(),
        last_update=_now(),
        last_processed_ts="",
        position=None,
        trades=[],
        params={
            "symbol": args.symbol,
            "timeframe": args.timeframe,
            "donchian": p.donchian,
            "atr_period": p.atr_period,
            "atr_trail_mult": p.atr_trail_mult,
            "ema_filter": p.ema_filter,
            "use_ema_filter": p.use_ema_filter,
            "direction": p.direction,
            "risk_per_trade": p.risk_per_trade,
            "taker_fee": p.taker_fee,
            "slippage": p.slippage,
        },
    )
    state.save()
    _log(f"✓ 启动 paper trading：资本=${args.capital:,.0f} 方向={args.direction} "
         f"{args.symbol} {args.timeframe} Donch{p.donchian} ATR×{p.atr_trail_mult} EMA{p.ema_filter}")


def cmd_tick(args: argparse.Namespace) -> None:
    state = PaperState.load()
    pp = state.params

    # 拉最新数据（多拉 N 根用于计算指标）
    days_needed = max(20, int(pp["ema_filter"] * 4 / 24) + 5)  # 4h: 250 EMA → ~42 天
    df = load_klines(pp["symbol"], pp["timeframe"], days=days_needed, verbose=False)
    if df.empty:
        _log("⚠ 数据为空，跳过 tick")
        return

    # 重建 Params
    p = Params(
        donchian=pp["donchian"],
        atr_period=pp["atr_period"],
        atr_trail_mult=pp["atr_trail_mult"],
        ema_filter=pp["ema_filter"],
        use_ema_filter=pp["use_ema_filter"],
        direction=pp["direction"],
        risk_per_trade=pp["risk_per_trade"],
        taker_fee=pp["taker_fee"],
        slippage=pp["slippage"],
        initial_capital=state.initial_capital,
    )
    df = compute_indicators(df, p)

    # 只处理"已收盘"的 K 线：即最后一根可能是当前正在形成的，跳过
    # Binance 返回的最后一根可能是 in-progress；保守起见，drop 最后一根
    if len(df) < 2:
        _log("⚠ 数据不足，跳过 tick")
        return
    closed = df.iloc[:-1]

    # 找到 last_processed_ts 之后的新 K
    if state.last_processed_ts:
        new_bars = closed[closed.index > pd.Timestamp(state.last_processed_ts)]
    else:
        # 第一次 tick：只看最近 1 根
        new_bars = closed.iloc[-1:]

    if new_bars.empty:
        _log(f"无新已收盘 K（最后一根 = {closed.index[-1]}）")
        state.last_update = _now()
        state.save()
        return

    for ts, row in new_bars.iterrows():
        _process_bar(state, p, ts, row)

    state.last_update = _now()
    state.last_processed_ts = str(closed.index[-1])
    state.save()


def _process_bar(state: PaperState, p: Params, ts: pd.Timestamp, row: pd.Series) -> None:
    pos = state.position

    # 1) 持仓中：更新 trailing 与检查出场
    if pos is not None:
        if pos["side"] == "long":
            new_stop = row["close"] - p.atr_trail_mult * row["atr"]
            if new_stop > pos["trail_stop"]:
                pos["trail_stop"] = new_stop
            triggered = row["low"] <= pos["trail_stop"]
            exit_price = pos["trail_stop"] if triggered else None
        else:
            new_stop = row["close"] + p.atr_trail_mult * row["atr"]
            if new_stop < pos["trail_stop"]:
                pos["trail_stop"] = new_stop
            triggered = row["high"] >= pos["trail_stop"]
            exit_price = pos["trail_stop"] if triggered else None

        if exit_price is not None:
            raw = (exit_price - pos["entry"]) * pos["size"] if pos["side"] == "long" else (pos["entry"] - exit_price) * pos["size"]
            cost = (pos["entry"] + exit_price) * pos["size"] * (p.taker_fee + p.slippage)
            pnl = raw - cost
            state.equity += pnl
            trade = {
                "side": pos["side"],
                "entry": pos["entry"],
                "exit": exit_price,
                "size": pos["size"],
                "open_ts": pos["open_ts"],
                "close_ts": str(ts),
                "pnl": pnl,
                "reason": "trail_stop",
            }
            state.trades.append(trade)
            _log(f"✓ 平仓 {pos['side']:>5} @ ${exit_price:,.2f}  pnl=${pnl:+,.2f}  权益=${state.equity:,.2f}")
            state.position = None
            pos = None

    # 2) 无持仓时入场检查
    if pos is None and pd.notna(row["dch"]) and pd.notna(row["atr"]) and row["atr"] > 0:
        stop_dist = p.atr_trail_mult * row["atr"]
        size = (state.equity * p.risk_per_trade) / stop_dist

        ema_up_ok = (not p.use_ema_filter) or (row["close"] > row["ema_long"])
        ema_dn_ok = (not p.use_ema_filter) or (row["close"] < row["ema_long"])

        if p.direction in ("long", "both") and ema_up_ok and row["close"] > row["dch"]:
            state.position = {
                "side": "long",
                "entry": float(row["close"]),
                "size": float(size),
                "open_ts": str(ts),
                "trail_stop": float(row["close"] - stop_dist),
            }
            _log(f"➜ 开仓 long  @ ${row['close']:,.2f}  size={size:.4f}  stop=${row['close'] - stop_dist:,.2f}")
        elif p.direction in ("short", "both") and ema_dn_ok and row["close"] < row["dcl"]:
            state.position = {
                "side": "short",
                "entry": float(row["close"]),
                "size": float(size),
                "open_ts": str(ts),
                "trail_stop": float(row["close"] + stop_dist),
            }
            _log(f"➜ 开仓 short @ ${row['close']:,.2f}  size={size:.4f}  stop=${row['close'] + stop_dist:,.2f}")
        else:
            _log(f"  {ts} close=${row['close']:,.2f} dch=${row['dch']:,.2f} dcl=${row['dcl']:,.2f} "
                 f"ema={row['ema_long']:,.2f} — 无入场")


def cmd_status(args: argparse.Namespace) -> None:
    state = PaperState.load()
    print(f"Start:       {state.start_time}")
    print(f"Last update: {state.last_update}")
    print(f"Last bar:    {state.last_processed_ts}")
    print(f"Symbol:      {state.params['symbol']} {state.params['timeframe']}  "
          f"方向={state.params['direction']}")
    print()
    print(f"Initial:     ${state.initial_capital:,.2f}")
    print(f"Equity:      ${state.equity:,.2f}  ({(state.equity/state.initial_capital - 1)*100:+.2f}%)")
    print(f"持仓:        {state.position or '空仓'}")
    print(f"已平笔数:    {len(state.trades)}")

    if state.trades:
        wins = [t for t in state.trades if t["pnl"] > 0]
        losses = [t for t in state.trades if t["pnl"] <= 0]
        wr = len(wins) / len(state.trades) * 100
        pf = (sum(t["pnl"] for t in wins) / abs(sum(t["pnl"] for t in losses))) if losses else float('inf')
        avg_w = sum(t["pnl"] for t in wins) / len(wins) if wins else 0
        avg_l = sum(t["pnl"] for t in losses) / len(losses) if losses else 0
        print(f"胜率:        {wr:.1f}%   PF: {pf:.2f}")
        print(f"avg_W: ${avg_w:.2f}  avg_L: ${avg_l:.2f}")

    if args.full and state.trades:
        print("\n所有交易：")
        for i, t in enumerate(state.trades, 1):
            print(f"  #{i:>3}  {t['side']:>5}  ${t['entry']:>9,.2f} → ${t['exit']:>9,.2f}  "
                  f"pnl=${t['pnl']:>+8.2f}  开={t['open_ts']}  平={t['close_ts']}")


def cmd_reset(args: argparse.Namespace) -> None:
    if STATE_FILE.exists():
        STATE_FILE.unlink()
        _log("✓ 已重置状态")


def _next_4h_close(now: datetime) -> datetime:
    """返回下一个 4h K 收盘时刻（UTC 00:00, 04:00, 08:00, 12:00, 16:00, 20:00）。"""
    h = now.hour
    next_h = ((h // 4) + 1) * 4
    if next_h >= 24:
        base = (now + timedelta(days=1)).replace(hour=next_h - 24, minute=0, second=0, microsecond=0)
    else:
        base = now.replace(hour=next_h, minute=0, second=0, microsecond=0)
    return base


def cmd_loop(args: argparse.Namespace) -> None:
    """前台 loop 模式：tick 一次 → sleep 到下一个 4h 收盘 + delay → 再 tick。
    建议用 tmux/nohup 后台运行：
        tmux new -s prism
        .venv/bin/python prism_paper.py loop
        Ctrl+B D 分离；tmux attach -t prism 重连
    """
    _log(f"▶ Loop 启动 (delay={args.delay}s, Ctrl+C 退出)")
    while True:
        try:
            cmd_tick(args)
        except KeyboardInterrupt:
            _log("收到 Ctrl+C，退出 loop。")
            break
        except Exception as exc:  # noqa: BLE001
            _log(f"⚠ tick 异常：{exc!r}，60s 后重试")
            time.sleep(60)
            continue

        now = datetime.now(timezone.utc)
        next_close = _next_4h_close(now) + timedelta(seconds=args.delay)
        wait = (next_close - now).total_seconds()
        _log(f"⏰ 下次 tick @ {next_close.strftime('%Y-%m-%d %H:%M:%SZ')}（{wait:.0f}s 后）")

        try:
            time.sleep(wait)
        except KeyboardInterrupt:
            _log("收到 Ctrl+C，退出 loop。")
            break


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start", help="初始化纸上交易")
    p_start.add_argument("--capital", type=float, default=10000.0)
    p_start.add_argument("--symbol", default="BTCUSDT")
    p_start.add_argument("--timeframe", default="4h")
    p_start.add_argument("--direction", default="both", choices=["long", "short", "both"])
    p_start.add_argument("--reset", action="store_true")
    p_start.set_defaults(func=cmd_start)

    p_tick = sub.add_parser("tick", help="心跳：处理最新已收盘 K 线")
    p_tick.set_defaults(func=cmd_tick)

    p_status = sub.add_parser("status", help="查看当前状态")
    p_status.add_argument("--full", action="store_true", help="显示全部交易历史")
    p_status.set_defaults(func=cmd_status)

    p_reset = sub.add_parser("reset", help="重置（删除状态文件）")
    p_reset.set_defaults(func=cmd_reset)

    p_loop = sub.add_parser("loop", help="前台循环：每 4h 整点 +delay 跑一次 tick")
    p_loop.add_argument("--delay", type=int, default=30, help="收盘后等待秒数（默认 30s）")
    p_loop.set_defaults(func=cmd_loop)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
