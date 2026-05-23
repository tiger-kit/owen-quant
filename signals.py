"""把 5 种入场方式翻译为可下单的信号。

约定：每根 K 线收盘后调用 `generate(bar_index, df, cfg)`，
返回 list[Signal]。同一根 K 可能产生多个候选信号，由策略层裁决。

Signal 字段：
  side       : "long" / "short"
  order_type : "stop"（突破单）/ "market" / "limit"
  entry      : 触发价
  stop       : 初始止损
  target     : 止盈
  source     : 信号来源标签，用于报告
  expire_bars: 限价/止损单的有效期（K 线根数）
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import pandas as pd

from config import StrategyConfig


@dataclass
class Signal:
    side: str
    order_type: str
    entry: float
    stop: float
    target: float
    source: str
    expire_bars: int = 5


def _rr_target(side: str, entry: float, stop: float, rr: float) -> float:
    risk = abs(entry - stop)
    return entry + rr * risk if side == "long" else entry - rr * risk


def _htf_aligned(row: pd.Series, side: str) -> bool:
    """HTF 是否与给定方向强烈一致：要求 htf_regime 是同向 trend，
    或退而求其次 htf_close 与 htf_ema_slow 都站在同侧。
    缺失（向后兼容）→ 不阻拦。
    """
    htf_regime = row.get("htf_regime", None)
    htf_close = row.get("htf_close", float("nan"))
    htf_ef = row.get("htf_ema_fast", float("nan"))
    htf_es = row.get("htf_ema_slow", float("nan"))
    # HTF 不可用（disabled 或数据起点）→ 不阻拦
    if htf_regime is None or htf_regime == "undefined" or pd.isna(htf_close):
        return True

    if side == "long":
        if htf_regime == "trend_up":
            return True
        # regime 非强趋势时，要求两条 EMA 都在 close 之下
        if pd.notna(htf_ef) and pd.notna(htf_es):
            return htf_close > htf_ef and htf_ef > htf_es
        return False
    # short
    if htf_regime == "trend_down":
        return True
    if pd.notna(htf_ef) and pd.notna(htf_es):
        return htf_close < htf_ef and htf_ef < htf_es
    return False


def _htf_ranging(row: pd.Series) -> bool:
    """HTF 是否真正在震荡（适合做反转）。要求 htf_regime 明确是 wide_range/narrow，
    且 HTF ADX < 22。HTF 不可用时不阻拦。"""
    htf_regime = row.get("htf_regime", None)
    if htf_regime is None or htf_regime == "undefined":
        return True
    if htf_regime not in ("wide_range", "narrow"):
        return False
    htf_adx = row.get("htf_adx", float("nan"))
    if pd.notna(htf_adx) and htf_adx > 22:
        return False
    return True


# ---------- ① 强趋势突破单 scalp ----------
def signal_trend_breakout(i: int, df: pd.DataFrame, cfg: StrategyConfig) -> List[Signal]:
    """v2: 止损用最近的 swing_low/high（PA 中的"波段起点"）；
    并要求 EMA 顺势确认，避免在弱趋势中频繁失败。
    """
    if not cfg.enable_trend_breakout:
        return []
    row = df.iloc[i]
    if row["regime"] not in ("trend_up", "trend_down"):
        return []

    atr_val = row["atr"]
    sigs: List[Signal] = []
    pad = cfg.stop_atr_padding * atr_val

    window = df.iloc[max(0, i - 30) : i + 1]

    # v3: 趋势K 之后 1-2 根必须有 signal_k 同向（pullback 完成的信号）才入场
    look3 = df.iloc[max(0, i - 2) : i + 1]
    has_trend_k_bull = look3["trend_k_bull"].any()
    has_trend_k_bear = look3["trend_k_bear"].any()
    has_signal_bull = row["signal_k_bull"]
    has_signal_bear = row["signal_k_bear"]

    # 多头：近 3 根有趋势K_bull + 当前根是 signal_k_bull → 突破当前 K 高入场
    if row["regime"] == "trend_up" and has_trend_k_bull and has_signal_bull:
        if row["close"] <= row["ema_fast"]:
            return sigs
        if not _htf_aligned(row, "long"):   # v4: HTF 必须同向
            return sigs
        entry = row["high"] + pad / 2
        # 止损：最近 swing low（波段起点）
        sl_rows = window[window["swing_low"]]
        if sl_rows.empty:
            return sigs
        swing_low = sl_rows.iloc[-1]["low"]
        # 但 swing low 距离不能太远（避免一笔风险过大）
        if entry - swing_low > 5 * atr_val:
            swing_low = entry - 3 * atr_val
        stop = swing_low - pad
        if entry > stop:
            target = _rr_target("long", entry, stop, cfg.trend_breakout_rr)
            sigs.append(Signal("long", "stop", entry, stop, target, "trend_breakout"))

    if row["regime"] == "trend_down" and has_trend_k_bear and has_signal_bear:
        if row["close"] >= row["ema_fast"]:
            return sigs
        if not _htf_aligned(row, "short"):
            return sigs
        entry = row["low"] - pad / 2
        sh_rows = window[window["swing_high"]]
        if sh_rows.empty:
            return sigs
        swing_high = sh_rows.iloc[-1]["high"]
        if swing_high - entry > 5 * atr_val:
            swing_high = entry + 3 * atr_val
        stop = swing_high + pad
        if entry < stop:
            target = _rr_target("short", entry, stop, cfg.trend_breakout_rr)
            sigs.append(Signal("short", "stop", entry, stop, target, "trend_breakout"))

    return sigs


# ---------- ② 宽幅震荡区间中突破单（反转结构 + 信号K） ----------
def signal_range_breakout(i: int, df: pd.DataFrame, cfg: StrategyConfig) -> List[Signal]:
    """v3: 加 ADX < 18 严格震荡过滤，并改用 R 倍数动态止盈而非区间中线。"""
    if not cfg.enable_range_breakout:
        return []
    row = df.iloc[i]
    if row["regime"] != "wide_range":
        return []
    # 严格震荡确认（v3）
    if row["adx"] >= 18:
        return []
    # v4: HTF 也必须真正在震荡中，否则反转单容易被 HTF 趋势打死
    if not _htf_ranging(row):
        return []

    atr_val = row["atr"]
    pad = cfg.stop_atr_padding * atr_val
    sigs: List[Signal] = []

    near_top = row["high"] >= row["dc_high_l"] - 0.5 * atr_val
    near_bot = row["low"] <= row["dc_low_l"] + 0.5 * atr_val

    if near_top and row["reversal_bear"] and row["signal_k_bear"]:
        entry = row["low"] - pad / 2
        stop = row["high"] + pad
        # v3: 直接 R 倍数 target，不再硬限到中线（中线常常比 1.5R 近，吃掉收益）
        target = _rr_target("short", entry, stop, cfg.range_breakout_rr)
        if entry < stop and target < entry:
            sigs.append(Signal("short", "stop", entry, stop, target, "range_breakout"))

    if near_bot and row["reversal_bull"] and row["signal_k_bull"]:
        entry = row["high"] + pad / 2
        stop = row["low"] - pad
        target = _rr_target("long", entry, stop, cfg.range_breakout_rr)
        if entry > stop and target > entry:
            sigs.append(Signal("long", "stop", entry, stop, target, "range_breakout"))

    return sigs


# ---------- ③ 市价单：大阳收盘做空 / 大阴收盘做多 ----------
def signal_range_market(i: int, df: pd.DataFrame, cfg: StrategyConfig) -> List[Signal]:
    """v2: 加动量过滤——只在确认无延续动能时反向。
    新增条件：
    - 当前 ATR ≤ 过去 50 根 ATR 中位数 × 1.0（市场不在扩张）
    - 趋势K 之前 5 根存在 ≥1 根反向趋势K（说明此区间已被反复测试）
    - 接近区间中点（dc_mid_l 的 1×ATR 内）
    """
    if not cfg.enable_range_market:
        return []
    row = df.iloc[i]
    if row["regime"] != "wide_range":
        return []

    atr_val = row["atr"]
    pad = cfg.stop_atr_padding * atr_val
    sigs: List[Signal] = []

    # 区间中段
    if not (row["dc_mid_l"] - atr_val < row["close"] < row["dc_mid_l"] + atr_val):
        return []

    # 动量收缩：最近 ATR 不超过 50 根 ATR 中位数
    atr_med = df["atr"].iloc[max(0, i - 50) : i + 1].median()
    if pd.isna(atr_med) or row["atr"] > atr_med:
        return []

    # 区间已被反复测试：过去 5 根有反向趋势K
    look5 = df.iloc[max(0, i - 5) : i]

    if row["trend_k_bull"]:
        if not look5["trend_k_bear"].any():
            return sigs
        entry = row["close"]
        stop = row["dc_high_l"] + pad
        target = _rr_target("short", entry, stop, cfg.range_market_rr)
        if entry < stop and target > row["dc_low_l"]:
            sigs.append(Signal("short", "market", entry, stop, target, "range_market"))

    if row["trend_k_bear"]:
        if not look5["trend_k_bull"].any():
            return sigs
        entry = row["close"]
        stop = row["dc_low_l"] - pad
        target = _rr_target("long", entry, stop, cfg.range_market_rr)
        if entry > stop and target < row["dc_high_l"]:
            sigs.append(Signal("long", "market", entry, stop, target, "range_market"))

    return sigs


# ---------- ④ 限价单①：前高/前低挂限价 ----------
def signal_limit_prev_extreme(i: int, df: pd.DataFrame, cfg: StrategyConfig) -> List[Signal]:
    """v2: 用 swing_high/swing_low（真正的关键位）替代滚动 max/min。
    且仅在 wide_range regime 触发。要求：
    - 最近的 swing high/low 距离当前价格至少 0.5×ATR（避免立即成交）
    - swing 位置必须在区间上沿/下沿附近（dc_high_l/dc_low_l 的 0.5×ATR 内）
    """
    if not cfg.enable_limit_prev_extreme:
        return []
    row = df.iloc[i]
    if row["regime"] != "wide_range":
        return []

    atr_val = row["atr"]
    pad = cfg.stop_atr_padding * atr_val
    close = row["close"]
    sigs: List[Signal] = []

    # 找最近 60 根内的最后一个 swing high / swing low
    window = df.iloc[max(0, i - 60) : i]
    sh_rows = window[window["swing_high"]]
    sl_rows = window[window["swing_low"]]

    if not sh_rows.empty:
        last_sh = sh_rows.iloc[-1]
        prev_high = last_sh["high"]
        # 必须在区间上沿附近 + 在当前价上方
        near_top = prev_high >= row["dc_high_l"] - 0.5 * atr_val
        far_enough = prev_high > close + 0.5 * atr_val
        if near_top and far_enough:
            entry = prev_high
            stop = prev_high + atr_val + pad
            target = _rr_target("short", entry, stop, cfg.limit_reversal_rr)
            if target > row["dc_low_l"]:
                sigs.append(Signal("short", "limit", entry, stop, target, "limit_prev_high", expire_bars=8))

    if not sl_rows.empty:
        last_sl = sl_rows.iloc[-1]
        prev_low = last_sl["low"]
        near_bot = prev_low <= row["dc_low_l"] + 0.5 * atr_val
        far_enough = prev_low < close - 0.5 * atr_val
        if near_bot and far_enough:
            entry = prev_low
            stop = prev_low - atr_val - pad
            target = _rr_target("long", entry, stop, cfg.limit_reversal_rr)
            if target < row["dc_high_l"]:
                sigs.append(Signal("long", "limit", entry, stop, target, "limit_prev_low", expire_bars=8))

    return sigs


# ---------- ⑤ 限价单②：第二根趋势K 极值做反转 ----------
def signal_limit_second_trend(i: int, df: pd.DataFrame, cfg: StrategyConfig) -> List[Signal]:
    if not cfg.enable_limit_second_trend:
        return []
    row = df.iloc[i]
    if row["regime"] != "narrow":
        return []

    atr_val = row["atr"]
    pad = cfg.stop_atr_padding * atr_val
    sigs: List[Signal] = []

    # 当前是第 2 根连续趋势K，在其极值挂反向限价
    if row["consec_trend_bull"] == 2:
        entry = row["high"]
        stop = row["high"] + atr_val + pad   # 真出第3根趋势K 即止损
        target = _rr_target("short", entry, stop, cfg.limit_reversal_rr)
        sigs.append(Signal("short", "limit", entry, stop, target, "limit_2nd_trend", expire_bars=3))

    if row["consec_trend_bear"] == 2:
        entry = row["low"]
        stop = row["low"] - atr_val - pad
        target = _rr_target("long", entry, stop, cfg.limit_reversal_rr)
        sigs.append(Signal("long", "limit", entry, stop, target, "limit_2nd_trend", expire_bars=3))

    return sigs


# ---------- ⑥ 限价单③：解套战法 ----------
def signal_limit_trap(i: int, df: pd.DataFrame, cfg: StrategyConfig) -> List[Signal]:
    if not cfg.enable_limit_trap:
        return []
    row = df.iloc[i]
    if row["regime"] not in ("wide_range", "narrow"):
        return []

    atr_val = row["atr"]
    pad = cfg.stop_atr_padding * atr_val
    sigs: List[Signal] = []

    # 找最近的、仍在有效期内的被套K
    lookback_start = max(0, i - 30)
    window = df.iloc[lookback_start : i + 1]
    trap_rows = window[window["is_trap"]]
    if trap_rows.empty:
        return []

    last_trap = trap_rows.iloc[-1]
    trap_age = i - df.index.get_loc(trap_rows.index[-1])
    if trap_age > 30:
        return []

    trap_price = last_trap["trap_price"]
    trap_dir = int(last_trap["trap_dir"])
    close = row["close"]

    # 多头被套（trap_dir=1）→ 价格从下方回到被套价应卖出（限价空必须在当前价之上）
    if trap_dir == 1 and trap_price > close + 0.2 * atr_val:
        entry = trap_price
        stop = trap_price + atr_val + pad
        target = _rr_target("short", entry, stop, cfg.limit_reversal_rr)
        sigs.append(Signal("short", "limit", entry, stop, target, "limit_trap", expire_bars=10))

    if trap_dir == -1 and trap_price < close - 0.2 * atr_val:
        entry = trap_price
        stop = trap_price - atr_val - pad
        target = _rr_target("long", entry, stop, cfg.limit_reversal_rr)
        sigs.append(Signal("long", "limit", entry, stop, target, "limit_trap", expire_bars=10))

    return sigs


# ---------- 汇总 ----------
ALL_GENERATORS = [
    signal_trend_breakout,
    signal_range_breakout,
    signal_range_market,
    signal_limit_prev_extreme,
    signal_limit_second_trend,
    signal_limit_trap,
]


def generate_all(i: int, df: pd.DataFrame, cfg: StrategyConfig) -> List[Signal]:
    out: List[Signal] = []
    for gen in ALL_GENERATORS:
        out.extend(gen(i, df, cfg))
    return out
