"""테스트 공용: backtest/ 와 루트를 path 에 올리고, 캐시 데이터(없으면 합성 데이터)를 제공."""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BT = os.path.dirname(HERE)
ROOT = os.path.dirname(BT)
for p in (BT, ROOT):
    if p not in sys.path: sys.path.insert(0, p)


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    c = 10000 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, n)))
    o = c * (1 + rng.normal(0, 0.005, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.01, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.01, n)))
    v = rng.integers(100_000, 3_000_000, n).astype(float)
    idx = pd.bdate_range("2021-09-28", periods=n, name="dt")
    return pd.DataFrame({"o": o.round(), "h": h.round(), "l": l.round(), "c": c.round(), "v": v}, index=idx)


def universe(max_n=None):
    """{code: (name, df)} — 캐시가 있으면 실데이터, 없으면 합성."""
    import data as D
    out = {}
    for k, (code, name) in enumerate(D.UNIVERSE):
        p = os.path.join(D.CACHE_DIR, f"{code}.csv")
        if os.path.exists(p):
            out[code] = (name, D.load_symbol(code))
        else:
            out[code] = (name, synthetic(seed=k))
        if max_n and len(out) >= max_n: break
    return out


def same_result(a, b, keys=None):
    """analyze 결과 dict 비교 (float 은 NaN 동일 취급). keys 를 주면 그 필드만 비교."""
    if a is None or b is None: return a is b
    keys = set(keys) if keys is not None else set(a) | set(b)
    keys.discard("asof")
    for k in keys:
        x, y = a.get(k), b.get(k)
        if isinstance(x, float) or isinstance(y, float):
            if not (x == y or (np.isnan(x) and np.isnan(y))): return False
        elif x != y:
            return False
    return True
