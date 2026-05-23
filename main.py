"""入口脚本：拉数据 → 回测 → 打印报告。

用法:
    python main.py                                  # BTC/USDT 5m 30 天
    python main.py --symbol BTC/USDT --timeframe 1m --days 7
    python main.py --no-trend --no-limit-trap       # 关闭部分子策略
"""
from __future__ import annotations

import argparse

from tabulate import tabulate

from backtest import run, summarize
from config import DEFAULT_CONFIG, Config
from data_loader import load_klines_or_synth


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--symbol", default=DEFAULT_CONFIG.symbol)
    p.add_argument("--timeframe", default=DEFAULT_CONFIG.timeframe)
    p.add_argument("--days", type=int, default=DEFAULT_CONFIG.days)
    p.add_argument("--capital", type=float, default=DEFAULT_CONFIG.initial_capital)
    p.add_argument("--risk", type=float, default=DEFAULT_CONFIG.strategy.risk_per_trade)
    p.add_argument("--no-trend", action="store_true", help="关闭强趋势突破单")
    p.add_argument("--no-range-breakout", action="store_true", help="关闭区间反转突破单")
    p.add_argument("--no-range-market", action="store_true", help="关闭区间市价单")
    p.add_argument("--no-limit-prev", action="store_true", help="关闭前高前低限价单")
    p.add_argument("--no-limit-2nd", action="store_true", help="关闭第二根趋势K限价单")
    p.add_argument("--no-limit-trap", action="store_true", help="关闭解套限价单")
    p.add_argument("--no-htf", action="store_true", help="关闭 HTF 共振过滤")
    p.add_argument("--htf", default=DEFAULT_CONFIG.strategy.htf_timeframe, help="HTF 周期，默认 15m")
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    cfg = DEFAULT_CONFIG
    cfg.symbol = args.symbol
    cfg.timeframe = args.timeframe
    cfg.days = args.days
    cfg.initial_capital = args.capital
    cfg.strategy.risk_per_trade = args.risk
    # 只在显式指定 --no-* 时关闭，否则保留 config 默认值
    if args.no_trend:
        cfg.strategy.enable_trend_breakout = False
    if args.no_range_breakout:
        cfg.strategy.enable_range_breakout = False
    if args.no_range_market:
        cfg.strategy.enable_range_market = False
    if args.no_limit_prev:
        cfg.strategy.enable_limit_prev_extreme = False
    if args.no_limit_2nd:
        cfg.strategy.enable_limit_second_trend = False
    if args.no_limit_trap:
        cfg.strategy.enable_limit_trap = False
    if args.no_htf:
        cfg.strategy.enable_htf_filter = False
    cfg.strategy.htf_timeframe = args.htf
    return cfg


def print_report(stats: dict, cfg: Config) -> None:
    overall = [
        ["品种", cfg.symbol],
        ["周期", cfg.timeframe],
        ["回测天数", cfg.days],
        ["初始资金", f"{cfg.initial_capital:,.2f}"],
        ["最终权益", f"{stats['final_equity']:,.2f}"],
        ["总盈亏", f"{stats['pnl']:,.2f} ({stats['pnl_pct']*100:.2f}%)"],
        ["交易笔数", stats["trades"]],
        ["胜率", f"{stats['win_rate']*100:.2f}%"],
        ["平均盈利", f"{stats['avg_win']:,.2f}"],
        ["平均亏损", f"{stats['avg_loss']:,.2f}"],
        ["盈亏比 PF", f"{stats['profit_factor']:.2f}"],
        ["最大回撤", f"{stats['max_dd']*100:.2f}%"],
    ]
    print("\n=== 回测总览 ===")
    print(tabulate(overall, tablefmt="github"))

    if stats["by_source"]:
        rows = []
        for src, s in sorted(stats["by_source"].items(), key=lambda x: -x[1]["pnl"]):
            rows.append([src, s["n"], f"{s['win']/s['n']*100:.1f}%", f"{s['pnl']:,.2f}"])
        print("\n=== 按子策略 ===")
        print(tabulate(rows, headers=["来源", "笔数", "胜率", "盈亏"], tablefmt="github"))

    if stats.get("by_month"):
        rows = []
        cum_pnl = 0.0
        for ym, m in sorted(stats["by_month"].items()):
            cum_pnl += m["pnl"]
            wr = f"{m['win']/m['n']*100:.0f}%" if m["n"] else "-"
            rows.append([ym, m["n"], wr, f"{m['pnl']:+.2f}", f"{cum_pnl:+.2f}"])
        print("\n=== 按月分布 ===")
        print(tabulate(rows, headers=["月份", "笔数", "胜率", "月盈亏", "累计"], tablefmt="github"))


def main() -> None:
    args = parse_args()
    cfg = build_config(args)

    print(f"加载数据 {cfg.symbol} {cfg.timeframe} {cfg.days} 天 ...")
    df = load_klines_or_synth(cfg.symbol, cfg.timeframe, cfg.days)
    print(f"K 线数量：{len(df)}，时间范围：{df.index.min()} ~ {df.index.max()}")

    htf_df = None
    if cfg.strategy.enable_htf_filter and cfg.strategy.htf_timeframe != cfg.timeframe:
        print(f"加载 HTF {cfg.strategy.htf_timeframe} ...")
        htf_df = load_klines_or_synth(cfg.symbol, cfg.strategy.htf_timeframe, cfg.days + 2)
        print(f"HTF K 线数量：{len(htf_df)}")

    print("\n开始回测 ...")
    result = run(df, cfg, htf_df=htf_df)
    stats = summarize(result, cfg)
    print_report(stats, cfg)


if __name__ == "__main__":
    main()
