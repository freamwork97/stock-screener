#!/usr/bin/env python3
"""Phase 0 backtest data layer.
Naver fchart 일봉 (count=1250) 다운로드 + 종목별 CSV 캐시 (backtest/data_cache/{code}.csv).
라이브 swing_daily.fetch_daily 의 파싱 규칙을 그대로 따르되 count 만 1250 으로 늘린 backtest 전용 fetch.
Usage: python3 data.py [--refresh]"""
import os, re, sys, time, urllib.request
import pandas as pd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import screen_5m as S  # UNIVERSE 재사용 (읽기 전용)

CACHE_DIR = os.path.join(HERE, "data_cache")
COUNT = 1250
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
UNIVERSE = list(S.UNIVERSE)
INDEX_CANDIDATES = ["KOSPI", "KS11", "KPI200"]  # SPEC: KOSPI 우선, 실패 시 대안


def fetch_daily_raw(symbol, count=COUNT, retries=3):
    """fchart 일봉 → (name, DataFrame[dt index; o,h,l,c,v]). 실패 시 예외."""
    url = (f"https://fchart.stock.naver.com/sise.nhn?symbol={symbol}"
           f"&timeframe=day&count={count}&requestType=0")
    req = urllib.request.Request(url, headers=UA)
    last = None
    for k in range(retries):
        try:
            raw = urllib.request.urlopen(req, timeout=25).read().decode("euc-kr", errors="replace")
            break
        except Exception as e:
            last = e
            time.sleep(1.0 + k)
    else:
        raise RuntimeError(f"fetch {symbol} failed: {last}")
    m = re.search(r'<chartdata[^>]*name="([^"]*)"', raw)
    name = m.group(1) if m else symbol
    rows = []
    for dm in re.finditer(r'<item data="([^"]+)"', raw):
        p = dm.group(1).split("|")
        if len(p) < 6: continue
        dt = pd.to_datetime(p[0], format="%Y%m%d", errors="coerce")
        if pd.isna(dt): continue
        def f(x): return float(x) if x and x != "null" else np.nan
        rows.append((dt, f(p[1]), f(p[2]), f(p[3]), f(p[4]), f(p[5])))
    df = pd.DataFrame(rows, columns=["dt", "o", "h", "l", "c", "v"]).set_index("dt").sort_index()
    return name, df


def _path(symbol):
    return os.path.join(CACHE_DIR, f"{symbol}.csv")


def load_symbol(symbol, refresh=False, count=COUNT):
    """캐시가 있으면 재사용, refresh=True 일 때만 재다운로드. count 는 신규 다운로드 시에만 사용."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    p = _path(symbol)
    if os.path.exists(p) and not refresh:
        df = pd.read_csv(p, parse_dates=["dt"]).set_index("dt").sort_index()
        return df
    _, df = fetch_daily_raw(symbol, count)
    if df.empty:
        raise RuntimeError(f"{symbol}: empty response")
    df.reset_index().to_csv(p, index=False, date_format="%Y-%m-%d")
    time.sleep(0.15)
    return df


def load_universe(refresh=False, log=print):
    """{code: (name, df)} — 실패 종목은 건너뛰고 로그."""
    out, failed = {}, []
    for code, name in UNIVERSE:
        try:
            df = load_symbol(code, refresh)
            out[code] = (name, df)
        except Exception as e:
            failed.append((code, str(e)))
            log(f"SKIP {code} {name}: {e}")
    return out, failed


def check_coverage(df, start=None, end=None, min_bars=100):
    """지수 커버리지 검사: 봉 수 부족 / 첫 날짜 > start / 마지막 날짜 < end 이면 예외."""
    if len(df) < min_bars:
        raise RuntimeError(f"too few bars ({len(df)})")
    if start is not None and df.index[0] > pd.Timestamp(start):
        raise RuntimeError(f"coverage: first {df.index[0].date()} > sim start {pd.Timestamp(start).date()}")
    if end is not None and df.index[-1] < pd.Timestamp(end):
        raise RuntimeError(f"coverage: last {df.index[-1].date()} < sim end {pd.Timestamp(end).date()}")


def load_index(symbol, refresh=False, start=None, end=None, count=COUNT):
    """단일 지수(예: KOSDAQ) 로드 + 벤치마크와 같은 커버리지 검사. 실패 시 예외 (작은 깨진 캐시는 삭제).
    반환 (df, info dict)."""
    try:
        df = load_symbol(symbol, refresh, count)
        check_coverage(df, start, end)
    except Exception:
        p = _path(symbol)
        if os.path.exists(p) and os.path.getsize(p) < 100:
            os.remove(p)
        raise
    return df, {"symbol": symbol, "bars": len(df), "first": str(df.index[0].date()), "last": str(df.index[-1].date())}


def load_benchmark(refresh=False, log=print, start=None, end=None):
    """KOSPI 지수 시도 → 대안 심볼. 반환 (symbol|None, df|None, attempts[list]).
    start 가 주어지면 첫 날짜가 start 보다 늦은 심볼(초반 커버리지 부족),
    end 가 주어지면 마지막 날짜가 end 보다 이른 심볼(종료 커버리지 부족)은 실패로 기록하고 다음 대안으로."""
    attempts = []
    for sym in INDEX_CANDIDATES:
        try:
            df = load_symbol(sym, refresh)
            check_coverage(df, start, end)
            attempts.append({"symbol": sym, "ok": True, "bars": len(df),
                             "first": str(df.index[0].date()), "last": str(df.index[-1].date())})
            return sym, df, attempts
        except Exception as e:
            attempts.append({"symbol": sym, "ok": False, "error": str(e)})
            p = _path(sym)
            if os.path.exists(p) and os.path.getsize(p) < 100:
                os.remove(p)
            log(f"benchmark {sym} failed: {e}")
    return None, None, attempts


if __name__ == "__main__":
    refresh = "--refresh" in sys.argv
    data, failed = load_universe(refresh)
    sym, bdf, att = load_benchmark(refresh)
    print(f"universe {len(data)}/{len(UNIVERSE)} loaded, failed={failed}")
    print("benchmark:", att)
