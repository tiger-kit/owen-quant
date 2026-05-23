"""市场状态判定。

输出每根 K 线的 regime 标签：
- "trend_up"     : 强上升趋势（窄通道顺势）
- "trend_down"   : 强下降趋势
- "narrow"       : 窄震荡（限价②适用）
- "wide_range"   : 宽幅震荡（市价单/限价①③/区间突破单适用）
- "undefined"    : 不下单
"""
from __future__ import annotations

import pandas as pd

from config import IndicatorConfig


def classify_regime(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    out = df.copy()
    regime = pd.Series("undefined", index=out.index, dtype="object")

    above_fast = out["close"] > out["ema_fast"]
    below_fast = out["close"] < out["ema_fast"]
    fast_above_slow = out["ema_fast"] > out["ema_slow"]
    fast_below_slow = out["ema_fast"] < out["ema_slow"]
    adx_strong = out["adx"] > cfg.adx_trend_threshold
    adx_weak = out["adx"] < cfg.adx_range_threshold

    narrow_width = out["dc_width_s"] < cfg.narrow_channel_atr_mult * out["atr"]
    wide_width = out["dc_width_l"] > cfg.wide_range_atr_mult * out["atr"]

    trend_up = adx_strong & above_fast & fast_above_slow
    trend_down = adx_strong & below_fast & fast_below_slow

    # narrow 优先级高于 wide：窄通道时即使整体在宽幅区间内也按 narrow 处理
    narrow_mask = adx_weak & narrow_width & ~trend_up & ~trend_down
    wide_mask = adx_weak & wide_width & ~narrow_mask

    regime[trend_up] = "trend_up"
    regime[trend_down] = "trend_down"
    regime[narrow_mask] = "narrow"
    regime[wide_mask] = "wide_range"

    out["regime"] = regime
    return out
