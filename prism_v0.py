"""v0 动量 baseline：经典 Donchian breakout + ATR trailing stop。

目的：用最朴素的方法验证趋势跟随在 BTC 上是否真有 edge。
- 双向：突破 Donchian 上轨做多，突破下轨做空
- 出场：ATR × trail_mult trailing stop
- 仓位：固定 0.5% 风险
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data_loader import load_klines


@dataclass
class Params:
    donchian: int = 20
    atr_period: int = 14
    atr_trail_mult: float = 3.0
    risk_per_trade: float = 0.005
    taker_fee: float = 0.0004
    slippage: float = 0.0002
    initial_capital: float = 10000.0
    long_only: bool = False  # 是否仅做多


def compute_indicators(df: pd.DataFrame, p: Params) -> pd.DataFrame:
    out = df.copy()
    # Donchian 用前 N 根（shift(1) 排除当根，避免 lookahead）
    out["dch"] = out["high"].rolling(p.donchian).max().shift(1)
    out["dcl"] = out["low"].rolling(p.donchian).min().shift(1)
    # True Range
    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [out["high"] - out["low"], (out["high"] - prev_close).abs(), (out["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1 / p.atr_period, adjust=False).mean()
    return out


def run_backtest(df: pd.DataFrame, p: Params) -> dict:
    df = compute_indicators(df, p)
    equity = p.initial_capital
    pos = None  # {"side", "entry", "size", "bar"}
    trail_stop = None
    trades = []
    eq_curve = []

    cost_each_side = p.taker_fee + p.slippage

    for i in range(len(df)):
        row = df.iloc[i]
        # 1) 持仓中：更新 trailing stop 并检查出场
        if pos is not None:
            if pos["side"] == "long":
                new_stop = row["close"] - p.atr_trail_mult * row["atr"]
                if new_stop > trail_stop:
                    trail_stop = new_stop
                exit_triggered = row["low"] <= trail_stop
                exit_price = trail_stop if exit_triggered else None
            else:
                new_stop = row["close"] + p.atr_trail_mult * row["atr"]
                if new_stop < trail_stop:
                    trail_stop = new_stop
                exit_triggered = row["high"] >= trail_stop
                exit_price = trail_stop if exit_triggered else None

            if exit_price is not None:
                raw = (exit_price - pos["entry"]) * pos["size"] if pos["side"] == "long" else (pos["entry"] - exit_price) * pos["size"]
                cost = (pos["entry"] + exit_price) * pos["size"] * cost_each_side
                pnl = raw - cost
                equity += pnl
                trades.append({
                    "side": pos["side"],
                    "entry": pos["entry"],
                    "exit": exit_price,
                    "size": pos["size"],
                    "bars": i - pos["bar"],
                    "pnl": pnl,
                    "open_ts": df.index[pos["bar"]],
                    "close_ts": df.index[i],
                })
                pos = None
                trail_stop = None

        # 2) 无持仓：检查突破入场
        if pos is None and not pd.isna(row["dch"]) and not pd.isna(row["atr"]) and row["atr"] > 0:
            stop_dist = p.atr_trail_mult * row["atr"]
            size = (equity * p.risk_per_trade) / stop_dist

            # 多头突破
            if row["close"] > row["dch"]:
                pos = {"side": "long", "entry": row["close"], "size": size, "bar": i}
                trail_stop = row["close"] - stop_dist
            elif not p.long_only and row["close"] < row["dcl"]:
                pos = {"side": "short", "entry": row["close"], "size": size, "bar": i}
                trail_stop = row["close"] + stop_dist

        eq_curve.append((df.index[i], equity))

    eq_series = pd.Series([v for _, v in eq_curve], index=[t for t, _ in eq_curve])

    # 统计
    if not trades:
        return {"trades": 0, "pnl_pct": 0.0, "win_rate": 0.0, "pf": 0.0, "max_dd": 0.0, "by_month": {}}

    pnl_total = sum(t["pnl"] for t in trades)
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    pf = (sum(t["pnl"] for t in wins) / abs(sum(t["pnl"] for t in losses))) if losses else float("inf")
    roll_max = eq_series.cummax()
    dd = (eq_series - roll_max) / roll_max
    max_dd = float(dd.min())

    by_month: dict = {}
    for t in trades:
        key = pd.Timestamp(t["close_ts"]).strftime("%Y-%m")
        m = by_month.setdefault(key, {"n": 0, "win": 0, "pnl": 0.0})
        m["n"] += 1
        m["win"] += 1 if t["pnl"] > 0 else 0
        m["pnl"] += t["pnl"]

    return {
        "trades": len(trades),
        "pnl": pnl_total,
        "pnl_pct": pnl_total / p.initial_capital,
        "win_rate": len(wins) / len(trades),
        "avg_win": sum(t["pnl"] for t in wins) / len(wins) if wins else 0,
        "avg_loss": sum(t["pnl"] for t in losses) / len(losses) if losses else 0,
        "pf": pf,
        "max_dd": max_dd,
        "avg_bars": sum(t["bars"] for t in trades) / len(trades),
        "by_month": by_month,
        "final_equity": float(eq_series.iloc[-1]),
    }


def sweep():
    """参数扫描：周期 × Donchian 长度 × ATR 倍数 × 是否仅做多。"""
    print(f"\n{'TF':<6}{'Donch':<7}{'ATRm':<6}{'Long?':<8}{'笔数':>5}{'胜率':>8}{'PnL%':>9}{'PF':>7}{'avgBars':>9}{'MDD':>8}")
    print("-" * 80)
    for tf, days in [("1h", 365), ("4h", 365), ("1d", 365)]:
        df = load_klines("BTCUSDT", tf, days)
        for dn in [20, 40, 55]:
            for trail in [2.0, 3.0, 4.0]:
                for long_only in [True, False]:
                    p = Params(donchian=dn, atr_trail_mult=trail, long_only=long_only)
                    r = run_backtest(df, p)
                    if r["trades"] == 0:
                        continue
                    pf = f"{r['pf']:.2f}" if r['pf'] != float('inf') else "∞"
                    print(f"{tf:<6}{dn:<7}{trail:<6}{'long' if long_only else 'both':<8}"
                          f"{r['trades']:>5}{r['win_rate']*100:>7.1f}% {r['pnl_pct']*100:>+7.2f}% {pf:>7}"
                          f"{r['avg_bars']:>9.1f}{r['max_dd']*100:>7.2f}%")


if __name__ == "__main__":
    sweep()
