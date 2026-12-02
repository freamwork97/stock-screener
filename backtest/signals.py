#!/usr/bin/env python3
"""As-of 스윙 신호 — swing_daily.analyze() 로직의 충실한 복제 (룰 변경 없음).

analyze_asof(df_up_to_t) 는 t일까지의 데이터만 받는다. 라이브는 fchart count=200 으로
최근 200봉만 보고 analyze 하므로, 여기서도 입력의 마지막 LIVE_WINDOW(200)봉만 잘라
동일한 계산을 수행한다 (EMA/슈퍼트렌드/밴드폭 분위수가 창 길이에 의존하므로 필수).
지표 헬퍼(ema/rsi/supertrend/ichimoku)는 라이브와 동일한 screen_5m 함수를 그대로 사용한다."""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import screen_5m as S

USE_FAST_SUPERTREND = True  # numpy 포트 (screen_5m.supertrend 와 비트 동일 — tests 에서 검증)
LIVE_WINDOW = 200   # swing_daily.fetch_daily count=200
MIN_BARS = 70       # swing_daily.fetch_daily: len(rows) < 70 -> None
ATR_N = 14          # Phase 1: atr14 (원본 analyze 에는 없는 신규 필드)


def atr_wilder(d, n=ATR_N):
    """screen_5m.supertrend 내부 ATR 과 동일한 정의: TR 의 ewm(alpha=1/n, adjust=False) 평균."""
    tr = pd.concat([d["h"]-d["l"], (d["h"]-d["c"].shift()).abs(), (d["l"]-d["c"].shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()


def supertrend_fast(df, n=10, mult=3.0):
    """screen_5m.supertrend 의 numpy 포트. 동일한 연산을 동일한 순서로 수행 (속도 목적)."""
    hl2 = (df["h"]+df["l"])/2
    tr = pd.concat([df["h"]-df["l"], (df["h"]-df["c"].shift()).abs(), (df["l"]-df["c"].shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/n, adjust=False).mean()
    up = (hl2 - mult*atr).to_numpy(); dn = (hl2 + mult*atr).to_numpy()
    c = df["c"].to_numpy(dtype=float)
    N = len(df)
    st = np.full(N, np.nan); dirc = np.zeros(N, dtype=np.int64)
    for i in range(N):
        if i == 0:
            st[i] = dn[i]; dirc[i] = -1; continue
        up_i = max(up[i], up[i-1]) if c[i-1] > st[i-1] else up[i]
        dn_i = min(dn[i], dn[i-1]) if c[i-1] < st[i-1] else dn[i]
        if c[i] > st[i-1]: dirc[i] = 1; st[i] = up_i
        elif c[i] < st[i-1]: dirc[i] = -1; st[i] = dn_i
        else: dirc[i] = dirc[i-1]; st[i] = st[i-1]
    return pd.Series(st, index=df.index, dtype=float), pd.Series(dirc, index=df.index, dtype=int)


def analyze_asof(df_up_to_t, code="", name=""):
    """df_up_to_t: index=dt, cols o,h,l,c,v — 마지막 행이 as-of 일(t). 반환 dict | None."""
    if df_up_to_t is None or len(df_up_to_t) < MIN_BARS:
        return None
    d = df_up_to_t.iloc[-LIVE_WINDOW:]
    # ---- 이하 swing_daily.analyze 본문과 동일 ----
    c, h, l, v = d["c"], d["h"], d["l"], d["v"]
    ma20 = c.rolling(20).mean(); ma60 = c.rolling(60).mean()
    macd = S.ema(c,12)-S.ema(c,26); sig = S.ema(macd,9); hist = macd-sig
    sd = c.rolling(20).std(); up, lo = ma20+2*sd, ma20-2*sd
    pctb = (c-lo)/(up-lo).replace(0,np.nan)
    bw = (up-lo)/ma20
    st, dirc = (supertrend_fast if USE_FAST_SUPERTREND else S.supertrend)(d)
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
            "ma20":float(ma20.iloc[i]),"ma60":float(ma60.iloc[i]),
            "asof":str(d.index[-1].date()),
            "atr14":float(atr_wilder(d).iloc[-1])}  # Phase 1 신규 필드 (as-of t, 최근 200봉 창)


def slice_asof(df, t):
    """df 에서 t(포함)까지의 행만. t 이후 데이터는 절대 포함하지 않는다."""
    n = df.index.searchsorted(pd.Timestamp(t), side="right")
    return df.iloc[:n]


def scan_asof(universe_data, t, exclude=()):
    """t 종가 기준 전 종목 스캔 → score 내림차순 (동점은 UNIVERSE 순서, 라이브 sort 와 동일한 안정정렬).
    t 일자에 봉이 없는 종목(거래정지 등)은 제외."""
    t = pd.Timestamp(t)
    res = []
    for code, (name, df) in universe_data.items():
        if code in exclude: continue
        s = slice_asof(df, t)
        if len(s) == 0 or s.index[-1] != t: continue
        try:
            r = analyze_asof(s, code, name)
        except Exception:
            r = None  # 라이브 run_all 도 예외 종목은 조용히 건너뜀
        if r: res.append(r)
    res.sort(key=lambda x: -x["score"])
    return res
