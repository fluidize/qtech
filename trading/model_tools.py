from math import ceil
import io
import zipfile
import numpy as np
from datetime import datetime, timedelta, timezone
import yfinance as yf
from tqdm import tqdm
import pandas as pd
import os
from pathlib import Path
import asyncio
import aiohttp

from rich import print
from sklearn.preprocessing import MinMaxScaler

import trading.technical_analysis as ta


def ta_transform(data: pd.DataFrame, add_ticker: str):
    data = ta.heikin_ashi_transform(data)
    close = data["Close"]
    high = data["High"]
    low = data["Low"]
    volume = data["Volume"]

    aroon_up, aroon_down = ta.aroon(high, low, timeperiod=14)
    stoch_k, stoch_d = ta.stoch(high, low, close)

    # Check if add_data columns exist and are not blank
    add_data_cols = [f"add_{add_ticker}_Open", f"add_{add_ticker}_High", f"add_{add_ticker}_Low", f"add_{add_ticker}_Close", f"add_{add_ticker}_Volume"]
    has_add_data = all(col in data.columns for col in add_data_cols) and not data[add_data_cols].isna().all().all()

    if has_add_data:
        add_data = data[add_data_cols].copy()
        add_data.columns = ["Open", "High", "Low", "Close", "Volume"]
        add_data = ta.heikin_ashi_transform(add_data)
        
        add_close = add_data["Close"]
        add_high = add_data["High"]
        add_low = add_data["Low"]
        add_volume = add_data["Volume"]

        add_aroon_up, add_aroon_down = ta.aroon(add_high, add_low, timeperiod=14)
        add_stoch_k, add_stoch_d = ta.stoch(add_high, add_low, add_close)

        result_dict = {
            "ret_5": close.pct_change(5),
            "ret_20": close.pct_change(20),
            "log_ret": ta.log_return(close),
            "stoch_k": stoch_k,
            "stoch_d": stoch_d,
            "macd_hist": ta.macd_hist(close),
            "aroon_osc": aroon_up - aroon_down,
            "rsi": ta.rsi(close, timeperiod=14),
            "vol_ratio": ta.vol_ratio(volume),
            "atr": ta.atr(high, low, close, timeperiod=14),

            "add_ret_5": add_close.pct_change(5),
            "add_ret_20": add_close.pct_change(20),
            "add_log_ret": ta.log_return(add_close),
            "add_stoch_k": add_stoch_k,
            "add_stoch_d": add_stoch_d,
            "add_macd_hist": ta.macd_hist(add_close),
            "add_aroon_osc": add_aroon_up - add_aroon_down,
            "add_rsi": ta.rsi(add_close, timeperiod=14),
            "add_vol_ratio": ta.vol_ratio(add_volume),
            "add_atr": ta.atr(add_high, add_low, add_close, timeperiod=14),
        }
    else:
        result_dict = {
            "ret_5": close.pct_change(5),
            "ret_20": close.pct_change(20),
            "log_ret": ta.log_return(close),
            "stoch_k": stoch_k,
            "stoch_d": stoch_d,
            "macd_hist": ta.macd_hist(close),
            "aroon_osc": aroon_up - aroon_down,
            "rsi": ta.rsi(close, timeperiod=14),
            "vol_ratio": ta.vol_ratio(volume),
            "atr": ta.atr(high, low, close, timeperiod=14),
        }

    result = pd.DataFrame(result_dict).dropna(axis=0)

    scaler = MinMaxScaler()
    scaled_values = scaler.fit_transform(result)
    result = pd.DataFrame(
        scaled_values,
        columns=result.columns,
        index=result.index,
    )

    # def shannon_entropy(series: pd.Series, bins: int = 50) -> float:
    #     values = series.dropna().to_numpy()
    #     counts, _ = np.histogram(values, bins=bins)
    #     probs = counts[counts > 0] / counts.sum()
    #     return -np.sum(probs * np.log2(probs))

    # def difference_transform(x: pd.Series, y: pd.Series) -> np.ndarray:
    #     return x.sub(y).to_numpy()

    # def acceleration_transform(x: pd.Series) -> np.ndarray:
    #     return x.diff(1).to_numpy()

    # def log_transform(x: pd.Series) -> np.ndarray:
    #     return np.log(x.to_numpy())

    # transforms = [difference_transform, acceleration_transform, log_transform]

    # columns = result.columns

    # for col in columns:
    #     max_entropy = 0
    #     max_entropy_series = None
    #     for transform in transforms:
    #         if transform == difference_transform:
    #             for col2 in columns:
    #                 if col2 != col:
    #                     result[col] = transform(result[col], result[col2])
    #                     if shannon_entropy(result[col]) > max_entropy:
    #                         max_entropy = shannon_entropy(result[col])
    #                         max_entropy_series = result[col]
    #         else:
    #             result[col] = transform(result[col])
    #             if shannon_entropy(result[col]) > max_entropy:
    #                 max_entropy = shannon_entropy(result[col])
    #                 max_entropy_series = result[col]
    #     result[col] = max_entropy_series

    return result


OUTPUT_COLUMNS = ["Datetime", "Open", "High", "Low", "Close", "Volume"]

_INTERVAL_SECONDS = {
    "1s": 1,
    "1m": 60,
    "3m": 180,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "6h": 21600,
    "8h": 28800,
    "12h": 43200,
    "1d": 86400,
    "3d": 259200,
    "1w": 604800,
    "1M": 2592000,
}


def _normalize_interval_string(interval):
    value = str(interval).strip()
    if "minute" in value:
        value = value.replace("minute", "m")
    elif "min" in value:
        value = value.replace("min", "m")
    elif "hour" in value:
        value = value.replace("hour", "h")
    elif "day" in value:
        value = value.replace("day", "d")
    elif "week" in value:
        value = value.replace("week", "w")
    elif "month" in value:
        value = value.replace("month", "M")
    return value


def _interval_seconds(interval):
    return _INTERVAL_SECONDS.get(_normalize_interval_string(interval))


def _parse_utc_naive(value):
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def _normalize_ohlcv(data, source="unknown", keep_extra=False):
    """Normalize any source frame to the standard OHLCV schema (UTC-naive)."""
    if data is None:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    df = pd.DataFrame(data).copy()
    if df.empty:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)

    rename = {}
    for col in df.columns:
        low = str(col).strip().lower()
        if low in ("datetime", "date", "index", "timestamp") and "Datetime" not in rename.values():
            rename[col] = "Datetime"
        elif low == "open":
            rename[col] = "Open"
        elif low == "high":
            rename[col] = "High"
        elif low == "low":
            rename[col] = "Low"
        elif low == "close":
            rename[col] = "Close"
        elif low == "volume":
            rename[col] = "Volume"
    df = df.rename(columns=rename)
    if "Datetime" not in df.columns:
        raise ValueError(f"Missing Datetime column in {source} payload: {list(df.columns)}")
    missing = [c for c in OUTPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns for {source}: {missing}")

    df["Datetime"] = pd.to_datetime(df["Datetime"], utc=True, errors="coerce")
    df["Datetime"] = df["Datetime"].dt.tz_convert("UTC").dt.tz_localize(None)
    df = df.loc[df["Datetime"].notna()].copy()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.sort_values("Datetime").reset_index(drop=True)
    if keep_extra:
        extra_cols = [c for c in df.columns if c not in OUTPUT_COLUMNS]
        return df[OUTPUT_COLUMNS + extra_cols]
    return df[OUTPUT_COLUMNS]


def _run_async(factory):
    """Run an async callable, falling back to a worker thread in running loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(factory())

    import concurrent.futures

    def run_in_thread():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(factory())
        finally:
            loop.close()

    with concurrent.futures.ThreadPoolExecutor() as executor:
        return executor.submit(run_in_thread).result()


def _fetch_yfinance(symbol, days, interval, age_days, retry_limit=None, end_time=None, fail_fast=False):
    if end_time is not None:
        end_ts = _parse_utc_naive(end_time)
        end_date = end_ts.to_pydatetime()
    else:
        end_date = datetime.now() - timedelta(days=age_days)
    start_date = end_date - timedelta(days=days)

    data = yf.download(
        symbol,
        start=start_date.strftime("%Y-%m-%d"),
        end=end_date.strftime("%Y-%m-%d"),
        interval=interval,
        progress=False,
        auto_adjust=True,
        threads=False,
    )

    data.sort_index(inplace=True)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.droplevel(1)
    data.reset_index(inplace=True)
    data.rename(columns={"index": "Datetime", "Date": "Datetime"}, inplace=True)
    return pd.DataFrame(data)


def _fetch_binance(symbol, days, interval, age_days, retry_limit, end_time, fail_fast=False):
    interval = _normalize_interval_string(interval)
    binance_symbol = symbol.replace("-", "").upper()
    interval_sec = _interval_seconds(interval)
    if interval_sec is None:
        raise ValueError(f"Unsupported Binance interval: {interval}")
    chunk_seconds = 1000 * interval_sec
    chunks = max(1, ceil(float(days) * 86400.0 / chunk_seconds))

    if end_time is None:
        end_time = datetime.now(timezone.utc) - timedelta(days=age_days)
    else:
        end_time = _parse_utc_naive(end_time).to_pydatetime().replace(tzinfo=timezone.utc)

    async def download_chunk(session, chunk_index, semaphore):
        async with semaphore:
            chunk_end_time = end_time - timedelta(seconds=chunk_seconds * chunk_index)
            chunk_start_time = chunk_end_time - timedelta(seconds=chunk_seconds)
            params = {
                "symbol": binance_symbol,
                "interval": interval,
                "startTime": int(chunk_start_time.timestamp() * 1000),
                "endTime": int(chunk_end_time.timestamp() * 1000),
                "limit": 1000,
            }
            url = "https://api.binance.com/api/v3/klines"
            attempt = 0
            while True:
                try:
                    async with session.get(url, params=params) as response:
                        if response.status in (429, 418):
                            if attempt >= retry_limit:
                                raise RuntimeError(
                                    f"Binance chunk {chunk_index} rate-limited HTTP {response.status}"
                                )
                            retry_after = response.headers.get("Retry-After") if response.headers else None
                            if retry_after is not None:
                                try:
                                    delay = float(retry_after)
                                except (TypeError, ValueError):
                                    delay = min(60.0, 1.0 * (2 ** attempt))
                            else:
                                delay = min(60.0, 1.0 * (2 ** attempt))
                            attempt += 1
                            await asyncio.sleep(max(0.0, delay))
                            continue
                        response.raise_for_status()
                        request_data = await response.json()
                        return chunk_index, request_data
                except RuntimeError:
                    raise
                except Exception as e:
                    if attempt >= retry_limit:
                        raise RuntimeError(
                            f"Binance chunk {chunk_index} failed after {retry_limit + 1} attempts: {e}"
                        ) from e
                    attempt += 1
                    await asyncio.sleep(min(60.0, 1.0 * (2 ** (attempt - 1))))

    async def download_all_chunks():
        max_concurrent = min(6, chunks)
        connector = aiohttp.TCPConnector(limit=max_concurrent)
        timeout = aiohttp.ClientTimeout(total=30)
        semaphore = asyncio.Semaphore(max_concurrent)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            results = await asyncio.gather(
                *[download_chunk(session, x, semaphore) for x in range(chunks)],
                return_exceptions=True,
            )
        errors = [r for r in results if isinstance(r, Exception)]
        if errors:
            raise RuntimeError(
                f"Binance data incomplete: {len(errors)}/{chunks} chunks failed; first error: {errors[0]}"
            ) from errors[0]
        return results

    chunk_results = _run_async(download_all_chunks)

    records = []
    for chunk_index, request_data in sorted(chunk_results, key=lambda x: x[0]):
        for kline in request_data:
            records.append({
                "Datetime": int(kline[0]) / 1000,
                "Open": float(kline[1]),
                "High": float(kline[2]),
                "Low": float(kline[3]),
                "Close": float(kline[4]),
                "Volume": float(kline[5]),
            })
    data = pd.DataFrame(records, columns=OUTPUT_COLUMNS)
    if not data.empty:
        data["Datetime"] = pd.to_datetime(data["Datetime"], unit="s")
        data.drop_duplicates(subset="Datetime", inplace=True)
        data.sort_values("Datetime", inplace=True)
        data.reset_index(drop=True, inplace=True)
    else:
        print(f"[red]No data retrieved for {binance_symbol}[/red]")
    return data


def _fetch_binance_vision(symbol, days, interval, age_days, retry_limit, end_time, fail_fast=False):
    interval = _normalize_interval_string(interval)

    binance_symbol = symbol.replace("-", "").upper()
    base_url = "https://data.binance.vision/"
    end_ts = pd.Timestamp(end_time)
    if end_ts.tzinfo is not None:
        end_ts = end_ts.tz_convert("UTC").tz_localize(None)
    start_ts = end_ts - pd.Timedelta(days=days)
    start_date = start_ts.date()
    end_date = end_ts.date()

    def monthly_url(period):
        return (
            f"{base_url}data/spot/monthly/klines/{binance_symbol}/{interval}/"
            f"{binance_symbol}-{interval}-{period}.zip"
        )

    def daily_url(date_str):
        return (
            f"{base_url}data/spot/daily/klines/{binance_symbol}/{interval}/"
            f"{binance_symbol}-{interval}-{date_str}.zip"
        )

    tasks = []
    for period in pd.period_range(start=start_date, end=end_date, freq="M"):
        m_start = period.start_time.date()
        m_end = period.end_time.date()
        if m_start >= start_date and m_end <= end_date:
            tasks.append(("monthly", monthly_url(period), str(period)))
        else:
            for day in pd.date_range(max(m_start, start_date), min(m_end, end_date), freq="D"):
                ds = day.strftime("%Y-%m-%d")
                tasks.append(("daily", daily_url(ds), ds))

    async def download_all(download_tasks):
        semaphore = asyncio.Semaphore(6)
        connector = aiohttp.TCPConnector(limit=6)
        timeout = aiohttp.ClientTimeout(total=120)

        async def download_one(session, task):
            kind, url, key = task
            async with semaphore:
                for attempt in range(retry_limit + 1):
                    try:
                        async with session.get(url) as response:
                            if response.status == 404:
                                return task, None
                            if response.status in (429, 418):
                                retry_after = response.headers.get("Retry-After") if response.headers else None
                                try:
                                    delay = float(retry_after) if retry_after is not None else min(60.0, 1.0 * (2 ** attempt))
                                except (TypeError, ValueError):
                                    delay = min(60.0, 1.0 * (2 ** attempt))
                                if attempt < retry_limit:
                                    await asyncio.sleep(max(0.0, delay))
                                    continue
                                raise RuntimeError(f"Data Vision HTTP {response.status}")
                            response.raise_for_status()
                            return task, await response.read()
                    except Exception as e:
                        if attempt < retry_limit:
                            await asyncio.sleep(min(60.0, 1.0 * (2 ** attempt)))
                        elif fail_fast:
                            raise
                        else:
                            print(f"[yellow]Data Vision error {key}: {e}[/yellow]")
                            return task, None
            return task, None

        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            return await asyncio.gather(
                *[download_one(session, task) for task in download_tasks]
            )

    def run_download(download_tasks):
        if not download_tasks:
            return []
        return _run_async(lambda: download_all(download_tasks))

    def parse_zip(content):
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            csv_names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                return pd.DataFrame()
            raw = pd.read_csv(archive.open(csv_names[0]), header=None, low_memory=False)
        if raw.empty:
            return pd.DataFrame()
        first = str(raw.iloc[0, 0]).strip()
        if not first.replace(".", "", 1).isdigit():
            raw = raw.iloc[1:].reset_index(drop=True)
        if raw.shape[1] < 6:
            return pd.DataFrame()
        raw = raw.iloc[:, :6].copy()
        raw.columns = ["Datetime", "Open", "High", "Low", "Close", "Volume"]
        raw["Datetime"] = pd.to_numeric(raw["Datetime"], errors="coerce")
        raw = raw.dropna(subset=["Datetime"])
        if raw.empty:
            return pd.DataFrame()
        ts = raw["Datetime"].to_numpy(dtype=np.int64)
        max_ts = int(np.max(ts))
        if max_ts > 10**17:
            unit = "ns"
        elif max_ts > 10**14:
            unit = "us"
        elif max_ts > 10**11:
            unit = "ms"
        else:
            unit = "s"
        raw["Datetime"] = pd.to_datetime(raw["Datetime"], unit=unit)
        for col in ("Open", "High", "Low", "Close", "Volume"):
            raw[col] = pd.to_numeric(raw[col], errors="coerce")
        return raw.dropna(subset=["Open", "High", "Low", "Close"])

    frames = []
    results = run_download(tasks)
    missing_months = []
    for (kind, url, key), content in results:
        if content is None:
            if kind == "monthly":
                missing_months.append(key)
            continue
        frame = parse_zip(content)
        if not frame.empty:
            frames.append(frame)

    if missing_months:
        fallback_tasks = []
        for period_str in missing_months:
            period = pd.Period(period_str, freq="M")
            for day in pd.date_range(max(period.start_time.date(), start_date),
                                     min(period.end_time.date(), end_date), freq="D"):
                ds = day.strftime("%Y-%m-%d")
                fallback_tasks.append(("daily", daily_url(ds), ds))
        for _, content in run_download(fallback_tasks):
            if content is None:
                continue
            frame = parse_zip(content)
            if not frame.empty:
                frames.append(frame)

    if not frames:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    data = pd.concat(frames, ignore_index=True)
    data.drop_duplicates(subset="Datetime", inplace=True)
    data.sort_values("Datetime", inplace=True)
    data = data.loc[(data["Datetime"] >= start_ts) & (data["Datetime"] <= end_ts)]
    data.reset_index(inplace=True, drop=True)
    if data.empty:
        print(f"[red]No data retrieved for {binance_symbol}[/red]")
    return data


def _fetch_jupiter(symbol, days, interval, age_days, retry_limit, end_time, fail_fast=False):
    interval = _normalize_interval_string(interval)

    jupiter_intervals = {
        "1m": ("1_MINUTE", 60),
        "5m": ("5_MINUTE", 300),
        "15m": ("15_MINUTE", 900),
        "30m": ("30_MINUTE", 1800),
        "1h": ("1_HOUR", 3600),
        "4h": ("4_HOUR", 14400),
        "1d": ("1_DAY", 86400),
        "1w": ("1_WEEK", 604800),
        "1wk": ("1_WEEK", 604800),
        "1M": ("1_MONTH", 2592000),
        "1mo": ("1_MONTH", 2592000),
    }

    if interval not in jupiter_intervals:
        raise ValueError(
            f"Unknown interval for jupiter: {interval}. Choose from {list(jupiter_intervals)}."
        )

    jupiter_interval, candle_seconds = jupiter_intervals[interval]
    candles_per_chunk = 5000
    target_candles = ceil(days * 86400 / candle_seconds)
    chunks = max(1, ceil(target_candles / candles_per_chunk))
    url = f"https://datapi.jup.ag/v2/charts/{symbol}"

    async def download_chunk(session, chunk_index, semaphore):
        async with semaphore:
            retries = 0
            chunk_end_time = end_time - timedelta(
                seconds=candle_seconds * candles_per_chunk * chunk_index
            )
            chunk_candles = min(
                candles_per_chunk, target_candles - chunk_index * candles_per_chunk
            )
            params = {
                "interval": jupiter_interval,
                "to": chunk_end_time.strftime("%Y-%m-%dT%H:%M:%S.000Z"),
                "candles": chunk_candles,
                "type": "price",
                "quote": "usd",
            }

            while retries <= retry_limit:
                try:
                    async with session.get(url, params=params) as response:
                        response.raise_for_status()
                        request_data = (await response.json()).get("candles", [])
                        break
                except Exception as e:
                    if fail_fast:
                        raise Exception(
                            f"Error fetching {symbol} chunk {chunk_index}: {e}"
                        )
                    if retries < retry_limit:
                        retries += 1
                        await asyncio.sleep(0.5)
                    else:
                        raise Exception(
                            f"Error fetching {symbol} chunk {chunk_index} after {retry_limit} retries: {e}"
                        )

            records = [
                {
                    "Datetime": int(candle["time"]),
                    "Open": float(candle["open"]),
                    "High": float(candle["high"]),
                    "Low": float(candle["low"]),
                    "Close": float(candle["close"]),
                    "Volume": float(candle["volume"]),
                }
                for candle in request_data
            ]

            return chunk_index, pd.DataFrame(records)

    async def download_all_chunks():
        chunk_results = []
        max_concurrent = min(5, chunks)
        semaphore = asyncio.Semaphore(max_concurrent)

        connector = aiohttp.TCPConnector(limit=max_concurrent)
        timeout = aiohttp.ClientTimeout(total=30)

        progress_bar = tqdm(total=chunks, desc="JUPITER PROGRESS")
        async with aiohttp.ClientSession(
            connector=connector, timeout=timeout
        ) as session:
            tasks = [download_chunk(session, x, semaphore) for x in range(chunks)]
            for coro in asyncio.as_completed(tasks):
                try:
                    chunk_index, temp_data = await coro
                    chunk_results.append((chunk_index, temp_data))
                    progress_bar.update(1)
                except Exception as e:
                    if fail_fast:
                        progress_bar.close()
                        raise
                    print(f"[red]Error downloading chunk: {e}[/red]")
                    progress_bar.update(1)

        progress_bar.close()
        return chunk_results

    chunk_results = _run_async(download_all_chunks)
    data = (
        pd.concat(
            [df for _, df in sorted(chunk_results, key=lambda x: x[0])],
            ignore_index=True,
        )
        if chunk_results
        else pd.DataFrame(columns=OUTPUT_COLUMNS)
    )
    if not data.empty:
        data["Datetime"] = pd.to_datetime(data["Datetime"], unit="s")
        data.drop_duplicates(subset="Datetime", inplace=True)
        data.sort_values("Datetime", inplace=True)
        data.reset_index(drop=True, inplace=True)
    else:
        print(f"[red]No data retrieved for {symbol}[/red]")

    return data


SOURCE_REGISTRY = {
    "yfinance": _fetch_yfinance,
    "binance": _fetch_binance,
    "binance_vision": _fetch_binance_vision,
    "jupiter": _fetch_jupiter,
}


def fetch_data(
    symbol: str,  # main symbol
    days: int,
    interval: str,
    age_days: int,
    data_source: str,
    add_symbols: list[str] | None = None,
    cache_expiry_hours: int = 24,
    retry_limit: int = 3,
    verbose: bool = True,
    fail_fast: bool = False,
    start=None,
    end=None,
) -> pd.DataFrame:
    """Fetch OHLCV data with gzip cache, source normalization and validation."""
    if isinstance(symbol, (list, tuple, set)):
        raise TypeError(
            "fetch_data() takes a single symbol; pass additional series with add_symbols=[...]"
        )
    if data_source not in SOURCE_REGISTRY:
        raise ValueError(
            f"Unknown data_source: {data_source}. Choose from {sorted(SOURCE_REGISTRY)}."
        )
    add_symbols = list(add_symbols) if add_symbols else []
    all_symbols = [symbol] + add_symbols
    fetch_fn = SOURCE_REGISTRY[data_source]

    if verbose:
        print(f"[yellow]FETCHING DATASET(S) {', '.join(all_symbols)}; {days}d of {interval}[/yellow]")

    appdata = os.getenv("APPDATA")
    if appdata:
        temp_dir = Path(appdata) / "market_data"
    else:
        temp_dir = Path.home() / ".local" / "share" / "market_data"
    temp_dir.mkdir(parents=True, exist_ok=True)

    if start is None and end is None:
        effective_days = days
        start_ts = end_ts = None
        end_time = datetime.now(timezone.utc) - timedelta(days=age_days)
        cache_key = f"{'_'.join(all_symbols)}_{days}_{interval}_{age_days}_{data_source}"
    else:
        now_naive = _parse_utc_naive(datetime.now(timezone.utc))
        end_ts = _parse_utc_naive(end) if end is not None else now_naive - pd.Timedelta(days=age_days)
        start_ts = _parse_utc_naive(start) if start is not None else end_ts - pd.Timedelta(days=days)
        if start_ts >= end_ts:
            raise ValueError(f"start ({start_ts}) must be before end ({end_ts})")
        effective_days = max((end_ts - start_ts).total_seconds() / 86400.0, 1e-6)
        end_time = end_ts.tz_localize("UTC").to_pydatetime()
        cache_key = (
            f"{'_'.join(all_symbols)}_{start_ts.strftime('%Y%m%d%H%M')}_"
            f"{end_ts.strftime('%Y%m%d%H%M')}_{interval}_{data_source}"
        )

    cache_file = temp_dir / f"{cache_key}.csv.gz"
    if os.path.exists(cache_file):
        file_modified_time = datetime.fromtimestamp(os.path.getmtime(cache_file))
        file_age_hours = (datetime.now() - file_modified_time).total_seconds() / 3600
        if (file_age_hours < cache_expiry_hours) or (cache_expiry_hours == -1):
            try:
                cached = pd.read_csv(cache_file, compression="gzip")
                cached = _normalize_ohlcv(cached, data_source, keep_extra=bool(add_symbols))
                if verbose:
                    print(
                        f"[blue]USING CACHE {cache_file}[/blue] "
                        f"({os.path.getsize(cache_file)/(1024**2):.2f} MB {len(cached)} bars)"
                    )
                return cached
            except Exception as e:
                print(f"[yellow]Cache read error: {e}. Fetching fresh data...[/yellow]")
        elif verbose:
            print(
                f"[yellow]Cache expired ({file_age_hours:.1f} hours old). Fetching fresh data...[/yellow]"
            )

    print("[green]DOWNLOADING DATA[/green]")

    def fetch_one(name):
        raw = fetch_fn(name, effective_days, interval, age_days, retry_limit, end_time, fail_fast)
        df = _normalize_ohlcv(raw, data_source)
        if start_ts is not None:
            df = df.loc[(df["Datetime"] >= start_ts) & (df["Datetime"] <= end_ts)].reset_index(drop=True)
        return df

    data = fetch_one(symbol)
    for add_symbol in add_symbols:
        temp_df = fetch_one(add_symbol)
        if "Datetime" in temp_df.columns:
            temp_df = temp_df.drop(columns=["Datetime"])
        temp_df.rename(
            columns={col: f"add_{add_symbol}_{col}" for col in temp_df.columns},
            inplace=True,
        )
        data = pd.concat([data, temp_df], axis=1)

    if not data.empty:
        try:
            data.to_csv(cache_file, index=False, compression="gzip")
            print(
                f"[blue]Data cached to {cache_file}[/blue] "
                f"({os.path.getsize(cache_file)/(1024**2):.2f} MB {len(data)} bars)"
            )
        except Exception as e:
            print(f"[yellow]Failed to cache data: {e}[/yellow]")
    else:
        print("[yellow]Skipping cache - data is empty[/yellow]")
    return data
