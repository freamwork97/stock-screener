#!/usr/bin/env python3
"""KR 5-minute multi-indicator screener. Fetches ~10 days of 1-min bars from
Naver fchart API, resamples to 5-min, computes MACD/Bollinger/Supertrend/RSI/
Ichimoku/Fibonacci and ranks long setups by confluence score."""
import re, math, json, time, urllib.request, urllib.error
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

UNIVERSE = [
    # KOSPI large/mid caps (liquid)
    ("005930","삼성전자"),("000660","SK하이닉스"),("005380","현대차"),("000270","기아"),
    ("207940","삼성바이오로직스"),("068270","셀트리온"),("035420","NAVER"),("035720","카카오"),
    ("105560","KB금융"),("055550","신한지주"),("086790","하나금융"),("005490","POSCO홀딩스"),
    ("051910","LG화학"),("006400","삼성SDI"),("373220","LG에너지솔루션"),("096770","SK이노베이션"),
    ("012330","현대모비스"),("028260","삼성물산"),("017670","SK텔레콤"),("030200","KT"),
    ("015760","한국전력"),("000880","한화"),("009540","HD한국조선해양"),("042670","두산에너빌리티"),
    ("012450","한화에어로스페이스"),("064350","현대로템"),("079550","LIG넥스원"),("323410","카카오뱅크"),
    ("259960","크래프톤"),("036570","엔씨소프트"),("251270","넷마블"),("353200","펄어비스"),
    ("035900","JYP Ent."),("041510","SM"),("352820","하이브"),("097950","CJ제일제당"),
    ("271560","오리온"),("090430","아모레퍼시픽"),("051900","LG생활건강"),("032830","삼성생명"),
    ("000810","삼성화재"),("138040","메리츠금융지주"),("016360","삼성증권"),("039490","키움증권"),
    ("402340","SK스퀘어"),("011200","HMM"),("010130","고려아연"),("009150","삼성전기"),
    ("066570","LG전자"),("003550","LG"),("018260","삼성에스디에스"),("011070","LG이노텍"),
    ("042660","한화오션"),("006800","미래에셋증권"),("071050","한국금융지주"),
    # KOSDAQ leaders
    ("247540","에코프로비엠"),("086520","에코프로"),("066970","엘앤에프"),("028300","HLB"),
    ("196170","알테오젠"),("141080","리가켐바이오"),("000250","삼천당제약"),("145020","휴젤"),
    ("214450","파마리서치"),("214150","클래시스"),("257720","실리콘투"),("058470","리노공업"),
    ("039030","이오테크닉스"),("036830","주성엔지니어"),("240810","원익IPS"),("042700","한미반도체"),
]

def fetch(code):
    url = f"https://fchart.stock.naver.com/sise.nhn?symbol={code}&timeframe=minute&count=10&requestType=0"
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
        dt = pd.to_datetime(p[0], format="%Y%m%d%H%M", errors="coerce")
        if pd.isna(dt): continue
        def f(x): return float(x) if x and x != "null" else np.nan
        rows.append((dt, f(p[1]), f(p[2]), f(p[3]), f(p[4]), f(p[5])))
    if not rows: return code, None, "no data"
    df = pd.DataFrame(rows, columns=["dt","o","h","l","c","v"]).set_index("dt").sort_index()
    df["c"] = df["c"].ffill()
    for col in ["o","h","l"]: df[col] = df[col].fillna(df["c"])
    # fchart 분봉 거래량은 당일 누적값이므로 봉별 거래량으로 변환
    v_acc = df["v"].ffill()
    df["v"] = v_acc.groupby(df.index.date).diff().fillna(v_acc).clip(lower=0)
    return code, (name, df), None

def to5m(df, end="15:30"):
    d = df.between_time("09:00", end)
    g = d.resample("5min").agg({"o":"first","h":"max","l":"min","c":"last","v":"sum"}).dropna()
    return g

def ema(s, n): return s.ewm(span=n, adjust=False).mean()

def rsi(close, n=14):
    d = close.diff()
    g = d.clip(lower=0); l = -d.clip(upper=0)
    ag = g.ewm(alpha=1/n, adjust=False).mean(); al = l.ewm(alpha=1/n, adjust=False).mean()
    rs = ag / al.replace(0, np.nan)
    return 100 - 100/(1+rs)

def supertrend(df, n=10, mult=3.0):
    hl2 = (df["h"]+df["l"])/2
    atr = (df["h"]-df["l"]).rolling(n).mean()  # simple ATR ok for screen
    # wilder ATR
    tr = pd.concat([df["h"]-df["l"], (df["h"]-df["c"].shift()).abs(), (df["l"]-df["c"].shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/n, adjust=False).mean()
    up = hl2 - mult*atr; dn = hl2 + mult*atr
    st = pd.Series(index=df.index, dtype=float); dirc = pd.Series(index=df.index, dtype=int)
    for i in range(len(df)):
        if i == 0:
            st.iloc[i] = dn.iloc[i]; dirc.iloc[i] = -1; continue
        up_i = max(up.iloc[i], up.iloc[i-1]) if df["c"].iloc[i-1] > st.iloc[i-1] else up.iloc[i]
        dn_i = min(dn.iloc[i], dn.iloc[i-1]) if df["c"].iloc[i-1] < st.iloc[i-1] else dn.iloc[i]
        if df["c"].iloc[i] > st.iloc[i-1]: dirc.iloc[i] = 1; st.iloc[i] = up_i
        elif df["c"].iloc[i] < st.iloc[i-1]: dirc.iloc[i] = -1; st.iloc[i] = dn_i
        else: dirc.iloc[i] = dirc.iloc[i-1]; st.iloc[i] = st.iloc[i-1]
    return st, dirc

def ichimoku(df, p1=9, p2=26, p3=52):
    ten = (df["h"].rolling(p1).max()+df["l"].rolling(p1).min())/2
    kij = (df["h"].rolling(p2).max()+df["l"].rolling(p2).min())/2
    sa = ((ten+kij)/2).shift(p2)
    sb = ((df["h"].rolling(p3).max()+df["l"].rolling(p3).min())/2).shift(p2)
    chikou = df["c"].shift(-p2)
    return ten, kij, sa, sb, chikou

def analyze(code, name, df1):
    d = to5m(df1)
    if len(d) < 120: return None
    c, h, l, v = d["c"], d["h"], d["l"], d["v"]
    macd = ema(c,12)-ema(c,26); sig = ema(macd,9); hist = macd-sig
    ma20 = c.rolling(20).mean(); sd = c.rolling(20).std()
    up, lo = ma20+2*sd, ma20-2*sd
    pctb = (c-lo)/(up-lo).replace(0,np.nan)
    bw = (up-lo)/ma20
    st, dirc = supertrend(d)
    r = rsi(c)
    ten, kij, sa, sb, chik = ichimoku(d)
    # swing for fibonacci (last 60 bars ~ 2.5 sessions)
    w = d.iloc[-60:]
    sw_h, sw_l = w["h"].max(), w["l"].min()
    rng = sw_h - sw_l
    lv = {k: sw_h - k*rng for k in [0.382, 0.5, 0.618]}
    i = -1
    score, tags = 0, []
    # supertrend
    if dirc.iloc[i] == 1:
        score += 2; tags.append("슈퍼트렌드 상승")
        flip = (dirc.diff() == 2).iloc[-6:].any()
        if flip: score += 2; tags.append("슈퍼트렌드 상향전환(최근)")
    # macd
    if macd.iloc[i] > sig.iloc[i]:
        score += 1; tags.append("MACD>시그널")
        if ((macd.shift(1) <= sig.shift(1)) & (macd > sig)).iloc[-9:].any():
            score += 2; tags.append("MACD 골든크로스(최근)")
    if hist.iloc[i] > hist.iloc[i-1] > hist.iloc[i-2]: score += 1; tags.append("MACD 히스토그램 확대")
    # bollinger
    pb = pctb.iloc[i]
    if 0.5 <= pb <= 1.0 and c.iloc[i] > c.iloc[i-3]: score += 1; tags.append("볼린저 상단주행")
    if (d["l"].iloc[-6:] <= lo.iloc[-6:]).any() and c.iloc[i] > lo.iloc[i]:
        score += 2; tags.append("볼린저 하단반등")
    if bw.iloc[i] < bw.quantile(0.2) and pb > 0.8: score += 2; tags.append("볼린저 스퀴즈돌파")
    # rsi
    rv = r.iloc[i]
    if 50 <= rv <= 70 and rv > r.iloc[i-3]: score += 1; tags.append(f"RSI {rv:.0f} 상승")
    if ((r.shift(1) < 50) & (r >= 50)).iloc[-6:].any(): score += 1; tags.append("RSI 50 상향돌파")
    if rv > 75: score -= 2; tags.append("RSI 과열주의")
    # ichimoku
    cloud_top = max(sa.iloc[i], sb.iloc[i]); cloud_bot = min(sa.iloc[i], sb.iloc[i])
    if c.iloc[i] > cloud_top:
        score += 1; tags.append("일목 구름위")
        if ((ten.shift(1) <= kij.shift(1)) & (ten > kij)).iloc[-9:].any():
            score += 2; tags.append("일목 전환선>기준선(최근)")
    else:
        score -= 2; tags.append("일목 구름아래")
    if chik.iloc[i-26] if False else True:
        pass
    # chikou: current chikou value corresponds to price 26 bars ago
    try:
        if chik.iloc[-27] > h.iloc[-53:-27].max() if len(d) > 60 else False:
            score += 1; tags.append("후행스팬 저항돌파")
    except Exception: pass
    # fibonacci
    for k, lvl in lv.items():
        if abs(c.iloc[i]-lvl)/c.iloc[i] < 0.003 and dirc.iloc[i] == 1:
            score += 1; tags.append(f"피보나치 {k} 지지근접"); break
    if c.iloc[i] > sw_h and dirc.iloc[i] == 1:
        score += 1; tags.append("피보나치 스윙고점 돌파")
    # volume
    if v.iloc[i] > 1.5*v.iloc[-21:-1].mean(): score += 1; tags.append("거래량 급증")
    # change rate vs prev session close
    prev_close = df1.between_time("09:00","15:30").resample("D")["c"].last().dropna()
    chg = (c.iloc[i]/prev_close.iloc[-2]-1)*100 if len(prev_close) >= 2 else np.nan
    # stop/target
    stop = min(st.iloc[i], w["l"].min())
    tgt1 = sw_h; tgt2 = sw_l + 1.618*rng if rng > 0 else sw_h
    return {"code":code,"name":name,"price":c.iloc[i],"chg":chg,"score":score,
            "tags":tags,"rsi":rv,"pctb":pb,"stop":stop,"tgt1":tgt1,"tgt2":tgt2,
            "supertrend":st.iloc[i],"dirc":int(dirc.iloc[i])}

def main():
    results = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch, c): (c, n) for c, n in UNIVERSE}
        for f in futs:
            c, n = futs[f]
            try:
                code2, data, err = f.result()
                if data is None:
                    print(f"SKIP {code2}: {err}"); continue
                nm, df1 = data
                r = analyze(code2, nm or n, df1)
                if r: results.append(r)
                print(f"OK {code2} {nm} score={r['score'] if r else 'n/a'}")
            except Exception as e:
                print(f"ERR {c}: {e}")
            time.sleep(0.15)
    results.sort(key=lambda x: -x["score"])
    with open("/home/hatch/workspace/stock-screener/results_5m.json","w") as f:
        json.dump(results, f, ensure_ascii=False, indent=1, default=float)
    print("saved", len(results))
    for r in results[:12]:
        print(r["score"], r["code"], r["name"], f"{r['price']:,.0f}", f"{r['chg']:+.1f}%", "|", ", ".join(r["tags"]))

if __name__ == "__main__":
    main()
