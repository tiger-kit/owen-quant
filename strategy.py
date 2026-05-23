"""策略主类：把 indicators/structures/regime/signals 串起来，可选叠加 HTF 共振过滤。

调用：
    strat = ScalpStrategy(cfg, htf_df=df_15m)  # 可选 htf
    df_signals = strat.prepare(df_5m)
"""
from __future__ import annotations

import pandas as pd

from config import Config
from indicators import classify_candles, compute_basics
from regime import classify_regime
from signals import Signal, generate_all
from structures import compute_structures


class ScalpStrategy:
    def __init__(self, cfg: Config, htf_df: pd.DataFrame | None = None):
        self.cfg = cfg
        self.htf_df = htf_df

    def _prepare_single(self, df: pd.DataFrame) -> pd.DataFrame:
        out = compute_basics(df, self.cfg.indicator)
        out = classify_candles(out, self.cfg.indicator)
        out = compute_structures(out, self.cfg.indicator)
        out = classify_regime(out, self.cfg.indicator)
        return out

    def prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        ltf = self._prepare_single(df)
        if self.htf_df is None:
            ltf["htf_regime"] = "undefined"
            ltf["htf_ema_fast"] = float("nan")
            ltf["htf_ema_slow"] = float("nan")
            ltf["htf_close"] = float("nan")
            return ltf

        htf = self._prepare_single(self.htf_df)
        # HTF 的"可用时刻" = 该 K 线收盘时间（开盘时间 + 周期长度）
        # 推断 HTF 周期长度
        if len(htf.index) >= 2:
            tf_delta = htf.index[1] - htf.index[0]
        else:
            tf_delta = pd.Timedelta(minutes=15)

        htf_aligned = htf[["regime", "ema_fast", "ema_slow", "close", "adx"]].copy()
        htf_aligned.index = htf_aligned.index + tf_delta  # 平移到收盘时刻
        htf_aligned = htf_aligned.rename(
            columns={
                "regime": "htf_regime",
                "ema_fast": "htf_ema_fast",
                "ema_slow": "htf_ema_slow",
                "close": "htf_close",
                "adx": "htf_adx",
            }
        )
        merged = pd.merge_asof(
            ltf.reset_index().rename(columns={ltf.index.name or "index": "ts"}),
            htf_aligned.reset_index().rename(columns={htf_aligned.index.name or "index": "ts"}),
            on="ts",
            direction="backward",
        ).set_index("ts")
        merged.index.name = ltf.index.name
        # 缺失值（数据起点附近）填默认
        merged["htf_regime"] = merged["htf_regime"].fillna("undefined")
        return merged

    def signals_at(self, i: int, df: pd.DataFrame) -> list[Signal]:
        return generate_all(i, df, self.cfg.strategy)
