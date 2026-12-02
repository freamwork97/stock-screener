#!/usr/bin/env python3
"""Phase 2 W1 시장 레짐 게이트 (라이브).
backtest/rules.py 의 regime()/index_state() 와 동일한 판정:
  CAUTION: 하나라도 종가 < MA60 (또는 60봉 미만으로 MA60 산출 불가)
  ON:      KOSPI·KOSDAQ 모두 종가 > MA20 and 종가 > MA60
  REDUCED: 그 외
신규 상한: ON=None(빈 슬롯 전부), REDUCED=3, CAUTION=2.
데이터는 fchart 일봉(count=200)을 매번 새로 받는다 (캐시 미사용).
장 마감(15:40 KST) 전에 받은 당일 봉은 미완성이라 제외하고 직전 거래일 종가로 판정한다.
Usage: python3 regime.py"""
import re, sys, urllib.request
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
KST = timezone(timedelta(hours=9))
INDICES = ("KOSPI", "KOSDAQ")
REGIME_CAP = {"ON": None, "REDUCED": 3, "CAUTION": 2}   # = rules.REGIME_CAP
CLOSE_TIME = "15:40"


def fetch_index_closes(symbol, now=None):
    """fchart 지수 일봉 종가 Series (완성된 봉만). 실패 시 (None, 사유)."""
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={symbol}&timeframe=day&count=200&requestType=0"
    req = urllib.request.Request(url, headers=UA)
    try:
        raw = urllib.request.urlopen(req, timeout=25).read().decode("euc-kr", errors="replace")
    except Exception as e:
        return None, str(e)
    rows = []
    for dm in re.finditer(r'<item data="([^"]+)"', raw):
        p = dm.group(1).split("|")
        if len(p) < 6: continue
        dt = pd.to_datetime(p[0], format="%Y%m%d", errors="coerce")
        if pd.isna(dt): continue
        c = float(p[4]) if p[4] and p[4] != "null" else np.nan
        rows.append((dt, c))
    if not rows:
        return None, "no bars"
    s = pd.Series([c for _, c in rows], index=[d for d, _ in rows]).sort_index()
    now = now or datetime.now(KST)
    if (s.index[-1].date() == now.date()
            and now.time() < datetime.strptime(CLOSE_TIME, "%H:%M").time()):
        s = s.iloc[:-1]   # 장중 미완성 당일봉 제외
    return s, None


def index_state(closes):
    """rules.index_state 와 동일: 종가·MA20·MA60. 60봉 미만이면 None."""
    c = closes.dropna()
    if len(c) < 60:
        return None
    return {"close": float(c.iloc[-1]), "ma20": float(c.iloc[-20:].mean()),
            "ma60": float(c.iloc[-60:].mean()), "asof": str(c.index[-1].date())}


def classify(states):
    """rules.regime 와 동일한 분기. states = {지수: index_state 결과 or None}."""
    if any(v is None for v in states.values()):
        return "CAUTION"
    if any(v["close"] < v["ma60"] for v in states.values()):
        return "CAUTION"
    if all(v["close"] > v["ma20"] and v["close"] > v["ma60"] for v in states.values()):
        return "ON"
    return "REDUCED"


def evaluate(closes_by_index):
    """closes_by_index = {지수: 종가 Series or None} → get_regime() 형식 dict."""
    states, ok = {}, True
    for k in INDICES:
        s = closes_by_index.get(k)
        st = index_state(s) if s is not None else None
        if st is None:
            ok = False
        states[k] = st
    reg = classify(states) if ok else "CAUTION"
    asofs = [v["asof"] for v in states.values() if v]
    return {"regime": reg, "cap": REGIME_CAP[reg],
            "asof": min(asofs) if asofs else None,
            "indices": {k: ({kk: round(v[kk], 2) for kk in ("close", "ma20", "ma60")} if v else None)
                        for k, v in states.items()},
            "data_ok": ok}


def get_regime():
    closes, errs = {}, {}
    for k in INDICES:
        try:
            s, err = fetch_index_closes(k)
        except Exception as e:
            s, err = None, str(e)
        closes[k] = s
        if err: errs[k] = err
    out = evaluate(closes)
    if errs: out["errors"] = errs
    return out


def regime_line(r):
    def fmt(k):
        v = r["indices"].get(k)
        if not v: return f"{k} n/a"
        return f"{k} {v['close']:.2f}(MA20 {v['ma20']:.2f}/MA60 {v['ma60']:.2f})"
    line = (f"REGIME {r['regime']} cap={r['cap'] or 'none'} asof={r['asof']} "
            f"{fmt('KOSPI')} {fmt('KOSDAQ')}")
    return line if r["data_ok"] else "REGIME_DATA_FAIL " + line


if __name__ == "__main__":
    r = get_regime()
    print(regime_line(r))
    print(f"판정: {r['regime']}  신규 상한: {r['cap'] if r['cap'] is not None else '제한 없음(빈 슬롯 전부)'}"
          f"  기준일: {r['asof']}  데이터: {'정상' if r['data_ok'] else '실패 → 보수적 CAUTION 폴백'}")
    for k in INDICES:
        v = r["indices"].get(k)
        if not v:
            print(f"  {k}: 데이터 없음 ({r.get('errors', {}).get(k, '60봉 미만')})"); continue
        print(f"  {k}: 종가 {v['close']:,.2f}  MA20 {v['ma20']:,.2f} ({'위' if v['close'] > v['ma20'] else '아래'})"
              f"  MA60 {v['ma60']:,.2f} ({'위' if v['close'] > v['ma60'] else '아래'})")
    sys.exit(0)
