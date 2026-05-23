"""集中管理策略参数。

所有阈值都基于 PA 概念量化映射（见 README §二）。
调参时优先动 STRATEGY 区块，INDICATOR 区块改动需要更全面回测。
"""
from dataclasses import dataclass, field


@dataclass
class IndicatorConfig:
    atr_period: int = 14
    adx_period: int = 14
    ema_fast: int = 20
    ema_slow: int = 50
    donchian_short: int = 20   # 窄通道判定
    donchian_long: int = 50    # 宽幅区间判定

    # 趋势K 阈值（v2: 提高门槛，过滤假趋势K）
    trend_body_atr_mult: float = 1.8   # body > 1.8 × ATR
    trend_body_range_ratio: float = 0.65  # body/range > 0.65

    # 信号K 阈值
    pinbar_wick_body_ratio: float = 2.0  # 长影 > 2 × 实体
    pinbar_opp_wick_ratio: float = 1.0   # 另一侧影线 < 实体

    # 反转结构
    double_top_tolerance_atr: float = 0.3   # 两个高点价差 ≤ 0.3 × ATR
    double_top_min_gap: int = 5             # 两个高点至少间隔 5 根K
    swing_lookback: int = 3                 # swing 高低点判定窗口

    # 被套K
    trap_lookback: int = 8       # 趋势K 出现后 N 根内反向击穿
    trap_active_bars: int = 30   # 埋伏位有效期

    # Regime
    adx_trend_threshold: float = 25.0
    adx_range_threshold: float = 20.0
    narrow_channel_atr_mult: float = 3.0  # 通道宽度 < 3 × ATR (v2: BTC 5m 永远比 2× 宽，放宽)
    wide_range_atr_mult: float = 4.0      # 通道宽度 > 4 × ATR (v2: 收紧避免与 narrow 重叠)


@dataclass
class StrategyConfig:
    # 风险管理
    risk_per_trade: float = 0.005      # 单笔风险 0.5%
    max_concurrent_positions: int = 1   # scalp 不叠仓
    max_holding_bars: int = 15          # 超时强平（v3: 5m × 15 = 75 min，scalp 不应持仓太久）
    daily_loss_limit: float = 0.03      # 日亏损 3% 停止
    daily_loss_count_limit: int = 3     # 连亏 3 笔停止

    # 入场开关（v3: 默认关闭 5m 上验证为低胜率的子策略）
    enable_trend_breakout: bool = True
    enable_range_breakout: bool = True
    enable_range_market: bool = False         # 5m 上动量延续性强，反向单失效
    enable_limit_prev_extreme: bool = False   # 5m 上即使用 swing point 仍 < 20% 胜率
    enable_limit_second_trend: bool = True
    enable_limit_trap: bool = False           # 5m 上解套战法胜率 ~25% 不够

    # 多时间框架共振（v4）
    enable_htf_filter: bool = True            # 开启 HTF 过滤
    htf_timeframe: str = "15m"                # 用于过滤的高时间框架

    # 止盈止损 R:R（v3: BTC 5m 上 2R+ 在 15 根内极少打到，降到现实区间）
    trend_breakout_rr: float = 1.2
    range_breakout_rr: float = 1.5
    range_market_rr: float = 2.0
    limit_reversal_rr: float = 1.5

    # 止损辅助
    stop_atr_padding: float = 0.2      # 止损在关键位外 0.2 × ATR


@dataclass
class ExecutionConfig:
    taker_fee: float = 0.0004    # Binance USDT 永续 taker
    maker_fee: float = 0.0002    # maker
    slippage: float = 0.0002     # 单边滑点假设


@dataclass
class Config:
    indicator: IndicatorConfig = field(default_factory=IndicatorConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)

    # 数据
    symbol: str = "BTC/USDT"
    timeframe: str = "5m"
    days: int = 30
    initial_capital: float = 10000.0


DEFAULT_CONFIG = Config()
