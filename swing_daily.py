#!/usr/bin/env python3
"""Daily swing-trade screener (스윙 종목 발굴).
Fetches ~200 daily bars per ticker from Naver fchart API and scores
swing setups: pullback-in-uptrend, breakout, reversal.
Indicators: MA20/60, MACD, Bollinger, Supertrend, RSI, Ichimoku, Fibonacci."""
import re, json, time, urllib.request
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import sys, os

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import screen_5m as S

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

def fetch_daily(code):
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={code}&timeframe=day&count=200&requestType=0"
    req = urllib.request.Request(url, headers=UA)
    try:
        raw = urllib.request.urlopen(req, timeout=25).read().decode("euc-kr", errors="replace")
    except Exception as e:
        return code, None, str(e)
    m = re.search(r'<chartdata[^>]*name="([^"]*)"', raw)
    name = m.group(1) if m else code
    rows = []
    for dm in re.finditer(r'<item data="([^"]+)"', raw):
        p = dm.group(1).split("|")
        if len(p) < 6: continue
        dt = pd.to_datetime(p[0], format="%Y%m%d", errors="coerce")
        if pd.isna(dt): continue
        def f(x): return float(x) if x and x != "null" else np.nan
        rows.append((dt, f(p[1]), f(p[2]), f(p[3]), f(p[4]), f(p[5])))
    if len(rows) < 70: return code, None, "too few bars"
    df = pd.DataFrame(rows, columns=["dt","o","h","l","c","v"]).set_index("dt").sort_index()
    return code, (name, df), None

def analyze(code, name, d):
    c, h, l, v = d["c"], d["h"], d["l"], d["v"]
    ma20 = c.rolling(20).mean(); ma60 = c.rolling(60).mean()
    macd = S.ema(c,12)-S.ema(c,26); sig = S.ema(macd,9); hist = macd-sig
    sd = c.rolling(20).std(); up, lo = ma20+2*sd, ma20-2*sd
    pctb = (c-lo)/(up-lo).replace(0,np.nan)
    bw = (up-lo)/ma20
    st, dirc = S.supertrend(d)
    r = S.rsi(c)
    ten, kij, sa, sb, chik = S.ichimoku(d)
    vol_ratio = v.iloc[-1] / v.iloc[-21:-1].mean()
    i = -1
    score, tags, setup = 0, [], []
    # --- 추세 ---
    if c.iloc[i] > ma60.iloc[i]:
        score += 2; tags.append("60일선 위")
        if ma20.iloc[i] > ma60.iloc[i]: score += 1; tags.append("20일선>60일선 정배열")
    else:
        score -= 1; tags.append("60일선 아래")
    if dirc.iloc[i] == 1:
        score += 2; tags.append("슈퍼트렌드 상승")
    else:
        score -= 1
    # --- MACD ---
    if macd.iloc[i] > sig.iloc[i]:
        score += 1; tags.append("MACD>시그널")
        if ((macd.shift(1) <= sig.shift(1)) & (macd > sig)).iloc[-6:].any():
            score += 2; tags.append("MACD 골든크로스(최근)")
            setup.append("반전/추세전환")
    if hist.iloc[i] > hist.iloc[i-1] > hist.iloc[i-2]:
        score += 1; tags.append("히스토그램 확대")
    # --- 볼린저 ---
    pb = pctb.iloc[i]
    if 0.3 <= pb <= 0.7:
        score += 1; tags.append("볼린저 눌림목 구간")
        setup.append("눌림목")
    if bw.iloc[i] < bw.quantile(0.2):
        score += 1; tags.append("밴드 스퀴즈")
    if c.iloc[i] > up.iloc[i] and vol_ratio > 1.5:
        score += 2; tags.append("밴드 상단 돌파+거래량")
        setup.append("돌파")
    # --- RSI ---
    rv = r.iloc[i]
    if 40 <= rv <= 60:
        score += 1; tags.append(f"RSI {rv:.0f} 중립")
    if ((r.shift(1) < 30) & (r >= 30)).iloc[-6:].any():
        score += 2; tags.append("RSI 과매도 반등")
        setup.append("반전")
    if rv > 75:
        score -= 2; tags.append(f"RSI {rv:.0f} 과열")
    # --- 일목 ---
    cloud_top = max(sa.iloc[i], sb.iloc[i])
    if c.iloc[i] > cloud_top:
        score += 2; tags.append("일목 구름 위")
        if ((ten.shift(1) <= kij.shift(1)) & (ten > kij)).iloc[-11:].any():
            score += 1; tags.append("전환선>기준선")
    else:
        score -= 2; tags.append("일목 구름 아래")
    # --- 신고가 돌파 ---
    if c.iloc[i] >= c.iloc[-21:-1].max():
        score += 2; tags.append("20일 신고가")
        setup.append("돌파")
    # --- 피보나치 눌림목 (60일 스윙) ---
    w = d.iloc[-61:-1]
    sw_h, sw_l, rng = w["h"].max(), w["l"].min(), 0
    rng = sw_h - sw_l
    if rng > 0 and dirc.iloc[i] == 1:
        for k in [0.382, 0.5, 0.618]:
            lvl = sw_h - k*rng
            if abs(c.iloc[i]-lvl)/c.iloc[i] < 0.02:
                score += 2; tags.append(f"피보 {k} 지지대 근접")
                setup.append("눌림목"); break
    # --- 거래량 ---
    if vol_ratio > 1.5:
        score += 1; tags.append(f"거래량 {vol_ratio:.1f}배")
    # --- 손절/목표 ---
    stop = float(min(st.iloc[i], d["l"].iloc[-21:-1].min()))
    tgt1 = float(sw_h if rng > 0 else c.iloc[i]*1.05)
    tgt2 = float(sw_l + 1.618*rng if rng > 0 else c.iloc[i]*1.1)
    chg20 = (c.iloc[i]/c.iloc[-21]-1)*100
    return {"code":code,"name":name,"price":float(c.iloc[i]),"score":score,
            "tags":tags,"setup":sorted(set(setup)) or ["추세추종"],
            "rsi":float(rv),"pctb":float(pb),"vol_ratio":float(vol_ratio),
            "stop":stop,"tgt1":tgt1,"tgt2":tgt2,"chg20":float(chg20),
            "ma20":float(ma20.iloc[i]),"ma60":float(ma60.iloc[i])}

def run_all():
    results = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_daily, c): c for c, _ in S.UNIVERSE}
        for f in futs:
            code = futs[f]
            try:
                c2, data, err = f.result()
                if data is None:
                    continue
                nm, df = data
                r = analyze(c2, nm, df)
                if r: results.append(r)
            except Exception:
                pass
            time.sleep(0.1)
    results.sort(key=lambda x: -x["score"])
    return results

def main():
    results = run_all()
    json.dump(results, open(os.path.join(BASE,"results_swing.json"),"w"),
              ensure_ascii=False, indent=1, default=float)
    print(f"SWING {len(results)} tickers")
    for r in results[:12]:
        print(f"[{r['score']}] {r['name']}({r['code']}) {r['price']:,.0f}원 "
              f"(20일 {r['chg20']:+.1f}%, RSI {r['rsi']:.0f}) | {','.join(r['setup'])} | "
              + ", ".join(r["tags"][:6]))

if __name__ == "__main__":
    main()
