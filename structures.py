"""反转结构 + 被套K 识别。

不追求覆盖所有 PA 结构，聚焦 PDF 提到的：
- 双顶/双底
- 楔形（用 swing 高低点回归斜率收敛近似）
- 被套K（趋势K 出现后短期内被反向击穿）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import IndicatorConfig


def swing_points(df: pd.DataFrame, lookback: int = 3) -> pd.DataFrame:
    """标注 swing high / swing low：左右各 lookback 根 K 中的极值。"""
    out = df.copy()
    n = len(out)
    sh = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    highs = out["high"].values
    lows = out["low"].values

    for i in range(lookback, n - lookback):
        window_h = highs[i - lookback : i + lookback + 1]
        window_l = lows[i - lookback : i + lookback + 1]
        if highs[i] == window_h.max() and (window_h == highs[i]).sum() == 1:
            sh[i] = True
        if lows[i] == window_l.min() and (window_l == lows[i]).sum() == 1:
            sl[i] = True

    out["swing_high"] = sh
    out["swing_low"] = sl
    return out


def detect_double_top_bottom(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    """检测双顶/双底：最近的两个 swing high (low) 在容差内。"""
    out = df.copy()
    out["double_top"] = False
    out["double_bottom"] = False

    sh_idx = np.where(out["swing_high"].values)[0]
    sl_idx = np.where(out["swing_low"].values)[0]
    highs = out["high"].values
    lows = out["low"].values
    atr_vals = out["atr"].values

    for j in range(1, len(sh_idx)):
        i1, i0 = sh_idx[j], sh_idx[j - 1]
        if i1 - i0 < cfg.double_top_min_gap:
            continue
        tol = cfg.double_top_tolerance_atr * atr_vals[i1]
        if abs(highs[i1] - highs[i0]) <= tol:
            # 中间需有有效回撤
            valley = lows[i0:i1].min()
            if highs[i1] - valley > atr_vals[i1]:
                out.iat[i1, out.columns.get_loc("double_top")] = True

    for j in range(1, len(sl_idx)):
        i1, i0 = sl_idx[j], sl_idx[j - 1]
        if i1 - i0 < cfg.double_top_min_gap:
            continue
        tol = cfg.double_top_tolerance_atr * atr_vals[i1]
        if abs(lows[i1] - lows[i0]) <= tol:
            peak = highs[i0:i1].max()
            if peak - lows[i1] > atr_vals[i1]:
                out.iat[i1, out.columns.get_loc("double_bottom")] = True

    return out


def detect_wedge(df: pd.DataFrame, window: int = 30) -> pd.DataFrame:
    """楔形：最近 window 根内 swing 高点回归斜率与 swing 低点回归斜率同号，
    且高点斜率绝对值小于低点斜率（收敛向上的下降楔形）或反之。
    """
    out = df.copy()
    out["wedge_bull"] = False   # 下降楔形（看涨反转）
    out["wedge_bear"] = False   # 上升楔形（看跌反转）

    n = len(out)
    sh = out["swing_high"].values
    sl = out["swing_low"].values
    highs = out["high"].values
    lows = out["low"].values

    for i in range(window, n):
        start = i - window
        hi_idx = np.where(sh[start:i])[0]
        lo_idx = np.where(sl[start:i])[0]
        if len(hi_idx) < 2 or len(lo_idx) < 2:
            continue
        slope_h, _ = np.polyfit(hi_idx, highs[start:i][hi_idx], 1)
        slope_l, _ = np.polyfit(lo_idx, lows[start:i][lo_idx], 1)

        # 下降楔形：两条线都向下，但低点下降更慢（收敛）→ 看涨
        if slope_h < 0 and slope_l < 0 and abs(slope_h) > abs(slope_l):
            out.iat[i, out.columns.get_loc("wedge_bull")] = True
        # 上升楔形：两条线都向上，但高点上升更慢 → 看跌
        elif slope_h > 0 and slope_l > 0 and slope_h < slope_l:
            out.iat[i, out.columns.get_loc("wedge_bear")] = True

    return out


def detect_traps(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    """被套K：趋势K 出现后 N 根内，价格反向击穿该 K 的开盘价。

    每根 K 保存它"是否成为被套K"和"被套K 的埋伏价（收盘价）"。
    """
    out = df.copy()
    n = len(out)
    is_trap = np.zeros(n, dtype=bool)
    trap_price = np.full(n, np.nan)
    trap_dir = np.zeros(n, dtype=int)  # +1 多头被套, -1 空头被套

    tb_bull = out["trend_k_bull"].values
    tb_bear = out["trend_k_bear"].values
    open_ = out["open"].values
    close = out["close"].values
    high = out["high"].values
    low = out["low"].values

    for i in range(n):
        if tb_bull[i]:
            # 多头趋势K 被套：后续 N 根内 low 击穿 open
            end = min(i + cfg.trap_lookback + 1, n)
            for k in range(i + 1, end):
                if low[k] < open_[i]:
                    is_trap[i] = True
                    trap_price[i] = close[i]
                    trap_dir[i] = 1
                    break
        elif tb_bear[i]:
            end = min(i + cfg.trap_lookback + 1, n)
            for k in range(i + 1, end):
                if high[k] > open_[i]:
                    is_trap[i] = True
                    trap_price[i] = close[i]
                    trap_dir[i] = -1
                    break

    out["is_trap"] = is_trap
    out["trap_price"] = trap_price
    out["trap_dir"] = trap_dir
    return out


def compute_structures(df: pd.DataFrame, cfg: IndicatorConfig) -> pd.DataFrame:
    out = swing_points(df, cfg.swing_lookback)
    out = detect_double_top_bottom(out, cfg)
    out = detect_wedge(out, window=max(20, cfg.donchian_short))
    out = detect_traps(out, cfg)

    # 反转结构汇总
    out["reversal_bull"] = out["double_bottom"] | out["wedge_bull"]
    out["reversal_bear"] = out["double_top"] | out["wedge_bear"]
    return out
