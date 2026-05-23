"""数据拉取：通过 curl 子进程访问 Binance 公共行情。

为什么用 curl：本机 Python urllib/ccxt 的 SSL 读取阶段被中间网关截断，
但系统 curl 能正常通信。我们用 subprocess 把 curl 当作 HTTP 客户端。

主端点：data-api.binance.vision（Binance 的数据镜像，公开、无地域限制）
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd


CACHE_DIR = Path(__file__).parent / "data_cache"
BINANCE_HOSTS = [
    "https://data-api.binance.vision",
    "https://api.binance.com",
    "https://api1.binance.com",
]
TF_MINUTES = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}


def _cache_path(symbol: str, timeframe: str) -> Path:
    safe = symbol.replace("/", "")
    return CACHE_DIR / f"{safe}_{timeframe}.csv"


def _curl_json(url: str, timeout: int = 30) -> list | dict | None:
    """用系统 curl 拉 URL，返回解析后的 JSON。失败返回 None。"""
    if not shutil.which("curl"):
        raise RuntimeError("系统找不到 curl")
    try:
        out = subprocess.run(
            ["curl", "-fsSL", "--max-time", str(timeout), url],
            capture_output=True,
            text=True,
            timeout=timeout + 5,
        )
        if out.returncode != 0:
            return None
        return json.loads(out.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError):
        return None


def _fetch_klines_page(symbol: str, timeframe: str, start_ms: int, end_ms: int, limit: int = 1000) -> list:
    """拉一页 K 线。"""
    sym = symbol.replace("/", "")
    for host in BINANCE_HOSTS:
        url = (
            f"{host}/api/v3/klines"
            f"?symbol={sym}&interval={timeframe}&startTime={start_ms}&endTime={end_ms}&limit={limit}"
        )
        data = _curl_json(url)
        if isinstance(data, list):
            return data
    return []


def load_klines(symbol: str, timeframe: str, days: int, use_cache: bool = True, verbose: bool = True) -> pd.DataFrame:
    """拉取 K 线，返回 DataFrame：列 open/high/low/close/volume，索引为 UTC 时间。"""
    CACHE_DIR.mkdir(exist_ok=True)
    cache_file = _cache_path(symbol, timeframe)

    end_ms = int(time.time() * 1000)
    tf_min = TF_MINUTES[timeframe]
    start_ms = end_ms - days * 24 * 3600 * 1000

    # 缓存命中
    if use_cache and cache_file.exists():
        cached = pd.read_csv(cache_file, parse_dates=["timestamp"])
        if not cached.empty:
            cached_start_ms = int(cached["timestamp"].min().timestamp() * 1000)
            cached_end_ms = int(cached["timestamp"].max().timestamp() * 1000)
            # 缓存范围覆盖目标 → 直接使用
            if cached_start_ms <= start_ms and cached_end_ms >= end_ms - 2 * tf_min * 60 * 1000:
                df = cached.set_index("timestamp")
                target_start = pd.Timestamp(start_ms, unit="ms")
                df = df.loc[df.index >= target_start]
                if verbose:
                    print(f"[cache] 命中：{cache_file.name} {len(df)} 根")
                return df.astype(float)

    if verbose:
        print(f"[fetch] {symbol} {timeframe} 共需 ~{days * 24 * 60 // tf_min} 根 K 线，开始下载 ...")

    all_rows: list = []
    cur = start_ms
    while cur < end_ms:
        batch = _fetch_klines_page(symbol, timeframe, cur, end_ms, limit=1000)
        if not batch:
            break
        all_rows.extend(batch)
        last_open = batch[-1][0]
        next_start = last_open + tf_min * 60 * 1000
        if next_start <= cur:
            break
        cur = next_start
        if verbose and len(all_rows) % 5000 < 1000:
            print(f"[fetch] 已下载 {len(all_rows)} 根 ...")
        time.sleep(0.15)  # 礼貌限速

    if not all_rows:
        raise RuntimeError(f"无法获取 {symbol} {timeframe} 的 K 线（curl 通讯失败或返回为空）")

    df = pd.DataFrame(
        all_rows,
        columns=[
            "timestamp", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
        ],
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    df = df.drop_duplicates("timestamp").sort_values("timestamp")
    df[["open", "high", "low", "close", "volume"]] = df[["open", "high", "low", "close", "volume"]].astype(float)
    df.to_csv(cache_file, index=False)
    if verbose:
        print(f"[fetch] 完成：{len(df)} 根，已缓存到 {cache_file.name}")
    return df.set_index("timestamp")


def load_klines_or_synth(symbol: str, timeframe: str, days: int) -> pd.DataFrame:
    """实盘失败时回退到合成数据。"""
    try:
        return load_klines(symbol, timeframe, days)
    except Exception as exc:  # noqa: BLE001
        print(f"[data_loader] 实盘拉取失败：{exc}，使用合成数据")
        return _synthetic_btc(days, timeframe)


def _synthetic_btc(days: int, timeframe: str) -> pd.DataFrame:
    import numpy as np
    tf_min = TF_MINUTES[timeframe]
    n = days * 24 * 60 // tf_min
    rng = np.random.default_rng(42)
    sigma = 0.0015 * (tf_min ** 0.5)
    returns = rng.normal(0, sigma, n)
    jumps = rng.choice([0, 0, 0, 0, 1, -1], n) * rng.uniform(0.005, 0.02, n)
    returns += jumps
    price = 60000 * (1 + pd.Series(returns)).cumprod()
    high = price * (1 + np.abs(rng.normal(0, sigma / 2, n)))
    low = price * (1 - np.abs(rng.normal(0, sigma / 2, n)))
    open_ = price.shift(1).fillna(60000)
    volume = rng.uniform(50, 500, n)
    idx = pd.date_range(end=pd.Timestamp.utcnow().tz_localize(None), periods=n, freq=f"{tf_min}min")
    return pd.DataFrame(
        {"open": open_.values, "high": high, "low": low, "close": price.values, "volume": volume},
        index=idx,
    )
