"""技术指标 + K 线形态分类。

所有函数输入 DataFrame，输出新增列的 DataFrame（不修改原对象）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import IndicatorConfig


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)

    tr = atr(df, period) * period  # 反推 TR 累积
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / tr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / tr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False).mean().fillna(0)


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def donchian(df: pd.DataFrame, period: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    high = df["high"].rolling(period).max()
    low = df["low"].rolling(period).min()
    mid = (high + low) / 2
    return high, low, mid


def compute_basics(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    out = df.copy()
    out["atr"] = atr(out, cfg.atr_period)
    out["adx"] = adx(out, cfg.adx_period)
    out["ema_fast"] = ema(out["close"], cfg.ema_fast)
    out["ema_slow"] = ema(out["close"], cfg.ema_slow)

    dc_high_s, dc_low_s, dc_mid_s = donchian(out, cfg.donchian_short)
    out["dc_high_s"] = dc_high_s
    out["dc_low_s"] = dc_low_s
    out["dc_mid_s"] = dc_mid_s
    out["dc_width_s"] = dc_high_s - dc_low_s

    dc_high_l, dc_low_l, dc_mid_l = donchian(out, cfg.donchian_long)
    out["dc_high_l"] = dc_high_l
    out["dc_low_l"] = dc_low_l
    out["dc_mid_l"] = dc_mid_l
    out["dc_width_l"] = dc_high_l - dc_low_l

    # K 线几何
    out["body"] = (out["close"] - out["open"]).abs()
    out["range"] = (out["high"] - out["low"]).replace(0, np.nan)
    out["upper_wick"] = out["high"] - out[["open", "close"]].max(axis=1)
    out["lower_wick"] = out[["open", "close"]].min(axis=1) - out["low"]
    out["is_bull"] = out["close"] > out["open"]
    out["is_bear"] = out["close"] < out["open"]

    return out


def classify_candles(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    """趋势K / 信号K 标记。"""
    out = df.copy()

    body_thresh = cfg.trend_body_atr_mult * out["atr"]
    body_range_ok = (out["body"] / out["range"]) > cfg.trend_body_range_ratio

    out["trend_k_bull"] = out["is_bull"] & (out["body"] > body_thresh) & body_range_ok
    out["trend_k_bear"] = out["is_bear"] & (out["body"] > body_thresh) & body_range_ok
    out["trend_k"] = out["trend_k_bull"] | out["trend_k_bear"]

    # 针形信号K
    body_safe = out["body"].replace(0, np.nan)
    long_lower = out["lower_wick"] > cfg.pinbar_wick_body_ratio * body_safe
    short_upper = out["upper_wick"] < cfg.pinbar_opp_wick_ratio * body_safe
    out["pin_bull"] = long_lower & short_upper

    long_upper = out["upper_wick"] > cfg.pinbar_wick_body_ratio * body_safe
    short_lower = out["lower_wick"] < cfg.pinbar_opp_wick_ratio * body_safe
    out["pin_bear"] = long_upper & short_lower

    # 吞没
    prev_open = out["open"].shift(1)
    prev_close = out["close"].shift(1)
    prev_bull = prev_close > prev_open
    prev_bear = prev_close < prev_open
    out["engulf_bull"] = (
        out["is_bull"]
        & prev_bear
        & (out["close"] >= prev_open)
        & (out["open"] <= prev_close)
    )
    out["engulf_bear"] = (
        out["is_bear"]
        & prev_bull
        & (out["close"] <= prev_open)
        & (out["open"] >= prev_close)
    )

    out["signal_k_bull"] = out["pin_bull"] | out["engulf_bull"]
    out["signal_k_bear"] = out["pin_bear"] | out["engulf_bear"]

    # 连续趋势K 计数（用于"第二根/第三根趋势K"判定）
    out["consec_trend_bull"] = _consecutive(out["trend_k_bull"])
    out["consec_trend_bear"] = _consecutive(out["trend_k_bear"])

    return out


def _consecutive(series: pd.Series) -> pd.Series:
    """返回连续 True 的计数（True 链中第 n 个则值为 n，False 为 0）。"""
    grp = (series != series.shift(1)).cumsum()
    return series.groupby(grp).cumsum().astype(int)
