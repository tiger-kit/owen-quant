"""Prism v1.1：纯动量策略，4h Donchian breakout + ATR trailing + EMA200 趋势过滤。

弃用了 v1 的：
- 1d ADX regime（过滤滞后，砍掉最好的入场点）
- mean reversion 子策略（BTC 上 BB+RSI 双重过滤的胜率仍仅 30%）

保留 v1 的：
- 1d 趋势方向作为软过滤（仅做多 或 仅做空，不双向博）

新增：
- 4h EMA200 作为长期趋势过滤（替代 1d ADX）
- 多种入场方向开关用于消融
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from data_loader import load_klines


@dataclass
class Params:
    donchian: int = 40
    atr_period: int = 14
    atr_trail_mult: float = 3.0
    ema_filter: int = 200          # 4h EMA200 作为长期趋势过滤
    use_ema_filter: bool = True
    direction: str = "both"        # long / short / both
    risk_per_trade: float = 0.005
    taker_fee: float = 0.0004
    maker_fee: float = 0.0002
    slippage: float = 0.0002
    initial_capital: float = 10000.0


def _atr(df: pd.DataFrame, n: int) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def compute_indicators(df: pd.DataFrame, p: Params) -> pd.DataFrame:
    out = df.copy()
    out["dch"] = out["high"].rolling(p.donchian).max().shift(1)
    out["dcl"] = out["low"].rolling(p.donchian).min().shift(1)
    out["atr"] = _atr(out, p.atr_period)
    out["ema_long"] = out["close"].ewm(span=p.ema_filter, adjust=False).mean()
    return out


def run_backtest(df: pd.DataFrame, p: Params) -> dict:
    df = compute_indicators(df, p)
    equity = p.initial_capital
    pos: Optional[dict] = None
    trades: list[dict] = []
    eq_curve: list[tuple] = []

    for i in range(len(df)):
        row = df.iloc[i]

        # 1) 持仓中更新 trailing 并检查出场
        if pos is not None:
            if pos["side"] == "long":
                new_stop = row["close"] - p.atr_trail_mult * row["atr"]
                if new_stop > pos["trail"]:
                    pos["trail"] = new_stop
                triggered = row["low"] <= pos["trail"]
                exit_price = pos["trail"] if triggered else None
            else:
                new_stop = row["close"] + p.atr_trail_mult * row["atr"]
                if new_stop < pos["trail"]:
                    pos["trail"] = new_stop
                triggered = row["high"] >= pos["trail"]
                exit_price = pos["trail"] if triggered else None

            if exit_price is not None:
                raw = (exit_price - pos["entry"]) * pos["size"] if pos["side"] == "long" else (pos["entry"] - exit_price) * pos["size"]
                cost = (pos["entry"] + exit_price) * pos["size"] * (p.taker_fee + p.slippage)
                pnl = raw - cost
                equity += pnl
                trades.append({
                    "side": pos["side"], "entry": pos["entry"], "exit": exit_price,
                    "size": pos["size"], "bars": i - pos["bar"], "pnl": pnl,
                    "open_ts": df.index[pos["bar"]], "close_ts": df.index[i],
                })
                pos = None

        # 2) 无持仓时入场
        if pos is None and pd.notna(row["dch"]) and pd.notna(row["atr"]) and row["atr"] > 0:
            stop_dist = p.atr_trail_mult * row["atr"]
            size = (equity * p.risk_per_trade) / stop_dist

            ema_long_ok_up = (not p.use_ema_filter) or (row["close"] > row["ema_long"])
            ema_long_ok_dn = (not p.use_ema_filter) or (row["close"] < row["ema_long"])

            # 多头突破
            if p.direction in ("long", "both") and ema_long_ok_up and row["close"] > row["dch"]:
                pos = {"side": "long", "entry": row["close"], "size": size, "bar": i,
                       "trail": row["close"] - stop_dist}
            elif p.direction in ("short", "both") and ema_long_ok_dn and row["close"] < row["dcl"]:
                pos = {"side": "short", "entry": row["close"], "size": size, "bar": i,
                       "trail": row["close"] + stop_dist}

        eq_curve.append((df.index[i], equity))

    eq = pd.Series([v for _, v in eq_curve], index=[t for t, _ in eq_curve])
    if not trades:
        return {"trades": 0, "pnl_pct": 0.0, "win_rate": 0.0, "pf": 0.0, "max_dd": 0.0,
                "final_equity": equity, "by_month": {}, "by_side": {}}

    pnl_total = sum(t["pnl"] for t in trades)
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    pf = (sum(t["pnl"] for t in wins) / abs(sum(t["pnl"] for t in losses))) if losses else float("inf")
    roll_max = eq.cummax()
    dd = (eq - roll_max) / roll_max
    max_dd = float(dd.min())

    by_month: dict = {}
    for t in trades:
        key = pd.Timestamp(t["close_ts"]).strftime("%Y-%m")
        m = by_month.setdefault(key, {"n": 0, "win": 0, "pnl": 0.0})
        m["n"] += 1
        m["win"] += 1 if t["pnl"] > 0 else 0
        m["pnl"] += t["pnl"]
    by_side: dict = {}
    for t in trades:
        s = by_side.setdefault(t["side"], {"n": 0, "win": 0, "pnl": 0.0})
        s["n"] += 1
        s["win"] += 1 if t["pnl"] > 0 else 0
        s["pnl"] += t["pnl"]

    return {
        "trades": len(trades), "pnl": pnl_total, "pnl_pct": pnl_total / p.initial_capital,
        "win_rate": len(wins) / len(trades),
        "avg_win": sum(t["pnl"] for t in wins) / len(wins) if wins else 0,
        "avg_loss": sum(t["pnl"] for t in losses) / len(losses) if losses else 0,
        "pf": pf, "max_dd": max_dd, "avg_bars": sum(t["bars"] for t in trades) / len(trades),
        "final_equity": float(eq.iloc[-1]),
        "by_month": by_month, "by_side": by_side, "trades_list": trades,
    }


def print_report(r: dict, label: str = "") -> None:
    print(f"\n=== {label} ===")
    if r["trades"] == 0:
        print("  无交易")
        return
    print(f"笔数={r['trades']:>3}  胜率={r['win_rate']*100:>5.1f}%  PnL={r['pnl_pct']*100:>+6.2f}%  "
          f"PF={r['pf']:>4.2f}  MDD={r['max_dd']*100:>+6.2f}%  avgBars={r['avg_bars']:.1f}  "
          f"avgW=${r['avg_win']:.1f} avgL=${r['avg_loss']:.1f}")
    if r["by_side"]:
        for k, v in r["by_side"].items():
            wr = f"{v['win']/v['n']*100:.0f}%" if v["n"] else "-"
            print(f"  {k:>5}: n={v['n']:>3} wr={wr:>5} pnl={v['pnl']:>+8.1f}")


def sweep_v1_1():
    df = load_klines("BTCUSDT", "4h", 365)
    cfgs = [
        ("v0 baseline (no EMA filter, both)", Params(use_ema_filter=False, direction="both")),
        ("v0 baseline (no EMA filter, long)", Params(use_ema_filter=False, direction="long")),
        ("v1.1 EMA200 filter, both",          Params(use_ema_filter=True, direction="both")),
        ("v1.1 EMA200 filter, long only",     Params(use_ema_filter=True, direction="long")),
        ("v1.1 EMA200 filter, short only",    Params(use_ema_filter=True, direction="short")),
        ("v1.1 EMA100 filter, both",          Params(use_ema_filter=True, direction="both", ema_filter=100)),
        ("v1.1 EMA100 filter, long",          Params(use_ema_filter=True, direction="long", ema_filter=100)),
        ("v1.1 EMA50 filter, both",           Params(use_ema_filter=True, direction="both", ema_filter=50)),
        ("Donchian 20 + EMA200 both",         Params(use_ema_filter=True, direction="both", donchian=20)),
        ("Donchian 55 + EMA200 both",         Params(use_ema_filter=True, direction="both", donchian=55)),
    ]
    print(f"{'配置':<40}{'笔数':>5}{'胜率':>7}{'PnL%':>8}{'PF':>6}{'MDD':>7}")
    print("-" * 80)
    for label, p in cfgs:
        r = run_backtest(df, p)
        if r["trades"] == 0:
            print(f"{label:<40}{'0笔':>40}")
            continue
        pf = f"{r['pf']:.2f}" if r['pf'] != float('inf') else "∞"
        print(f"{label:<40}{r['trades']:>5}{r['win_rate']*100:>6.1f}%"
              f"{r['pnl_pct']*100:>+7.2f}%{pf:>6}{r['max_dd']*100:>+6.2f}%")


if __name__ == "__main__":
    sweep_v1_1()
