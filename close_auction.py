#!/usr/bin/env python3
"""Closing-auction (종가매매) candidate screener.
Intended to run at ~15:20 KST on trading days. Ranks stocks for the
15:20-15:30 closing auction by: strong daily close near day high, small
upper wick, volume expansion, intact 5-min uptrend, 10-day new high.
Session end override (e.g. delayed-close days): CLOSE_AUCTION_SESSION_END=HH:MM (default 15:30).
Facts only — no buy/sell advice. Exits quietly when market is closed."""
import sys, os, json
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import screen_5m as S

KST = timezone(timedelta(hours=9))

def market_ok():
    now = datetime.now(KST)
    if now.weekday() >= 5:
        return False
    return True

def parse_session_end(value):
    """세션 종료시각 정확히 "HH:MM" (2자리:2자리 ASCII, 0<=HH<=23, 0<=MM<=59, 09:00 초과) → 그대로 반환. 잘못된 값이면 stderr 출력 후 SystemExit."""
    if (isinstance(value, str) and len(value) == 5 and value[2] == ":" and value.isascii()
            and value[:2].isdigit() and value[3:].isdigit()
            and int(value[:2]) <= 23 and int(value[3:]) <= 59 and value > "09:00"):
        return value
    # 09:00 이하는 between_time("09:00", end) 가 자정 넘김 구간으로 해석되므로 거부
    print(f"ERROR: CLOSE_AUCTION_SESSION_END 값이 잘못됨 (09:00 이후 HH:MM 형식 필요): {value!r}", file=sys.stderr)
    raise SystemExit(2)

def analyze_close(code, name, df1, session_end="15:30"):
    d1 = df1.between_time("09:00", session_end)
    if d1.empty:
        return None
    days = d1.resample("D")
    closes = days["c"].last().dropna()
    if len(closes) < 2:
        return None
    today = d1[d1.index.date == d1.index[-1].date()]
    o, h, l, c = today["o"].iloc[0], today["h"].max(), today["l"].min(), today["c"].iloc[-1]
    prev_c = closes.iloc[-2]
    chg = (c / prev_c - 1) * 100
    dr = h - l
    close_pos = (c - l) / dr if dr > 0 else 0.5
    wick = (h - c) / dr if dr > 0 else 0.0
    tvol = today["v"].sum()
    past_vol = days["v"].sum().dropna().iloc[-11:-1]
    vol_ratio = tvol / past_vol.mean() if len(past_vol) and past_vol.mean() > 0 else 1.0
    amount = float((today["c"] * today["v"]).sum())  # 거래대금(원)
    # 10일 신고가 여부 (오늘 제외)
    past_high = days["h"].max().dropna().iloc[-11:-1].max() if len(days["h"].max().dropna()) >= 2 else h
    new_high = h >= past_high
    # 5분봉 추세 (마감 시점)
    d5 = S.to5m(d1, session_end)
    if len(d5) < 60:
        return None
    macd = S.ema(d5["c"], 12) - S.ema(d5["c"], 26)
    sig = S.ema(macd, 9)
    st, dirc = S.supertrend(d5)
    r = S.rsi(d5["c"]).iloc[-1]
    vwap = (today["c"] * today["v"]).cumsum().iloc[-1] / tvol if tvol > 0 else c

    score, tags = 0, []
    if chg >= 1.5:
        score += 2; tags.append(f"당일 +{chg:.1f}%")
        if chg >= 25: tags.append("상한가 근접 — 변동성 주의")
    elif chg < 0:
        score -= 3; tags.append(f"당일 {chg:.1f}%")
    if close_pos >= 0.75:
        score += 2; tags.append("고점 근접 마감")
    elif close_pos >= 0.5:
        score += 1; tags.append("종가 일중 상위")
    else:
        tags.append("종가 눌림")
    if wick <= 0.25:
        score += 1; tags.append("윗꼬리 짧음")
    else:
        tags.append("윗꼬리 김")
    if vol_ratio >= 2.0:
        score += 2; tags.append(f"거래량 {vol_ratio:.1f}배 폭증")
    elif vol_ratio >= 1.5:
        score += 1; tags.append(f"거래량 {vol_ratio:.1f}배")
    if dirc.iloc[-1] == 1:
        score += 2; tags.append("5분 슈퍼트렌드 상승")
    if macd.iloc[-1] > sig.iloc[-1]:
        score += 1; tags.append("MACD>시그널")
    if c >= vwap:
        score += 1; tags.append("VWAP 위")
    if new_high:
        score += 2; tags.append("10일 신고가")
    if r > 85:
        score -= 2; tags.append(f"RSI {r:.0f} 과열")
    return {"code": code, "name": name, "price": float(c), "chg": float(chg),
            "close_pos": float(close_pos), "wick": float(wick),
            "vol_ratio": float(vol_ratio), "amount": amount,
            "new_high": bool(new_high), "rsi5": float(r), "score": score,
            "tags": tags}

def save_candidates(today, top):
    payload = {"date": today,
               "saved_at": datetime.now(KST).isoformat(timespec="seconds"),
               "candidates": [{k: r[k] for k in ("code", "name", "price", "chg", "score", "amount", "tags")}
                              for r in top]}
    for fn in ("close_candidates_latest.json", f"close_candidates_{today}.json"):
        path = os.path.join(BASE, fn)
        tmp = f"{path}.tmp{os.getpid()}"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=1)
            os.replace(tmp, path)
        except Exception as e:
            print(f"WARN 후보 저장 실패 {fn}: {e}", file=sys.stderr)
            try: os.remove(tmp)
            except OSError: pass

def main():
    session_end = parse_session_end(os.environ.get("CLOSE_AUCTION_SESSION_END", "15:30"))
    if not market_ok():
        print("MARKET_CLOSED weekend")
        return
    today = datetime.now(KST).strftime("%Y%m%d")
    results = []
    from concurrent.futures import ThreadPoolExecutor
    import time
    def one(code):
        try:
            c2, data, err = S.fetch(code)
            if data is None: return
            nm, df1 = data
            # 휴장 체크는 대표 종목으로
            r = analyze_close(c2, nm, df1, session_end)
            if r: results.append(r)
        except Exception:
            pass
    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(one, [c for c, _ in S.UNIVERSE]))
        time.sleep(0.1)
    if not results:
        print("NO_DATA"); return
    # 대표 종목 마지막 봉 날짜 확인
    _, data, _ = S.fetch("005930")
    if data is None or data[1].index[-1].strftime("%Y%m%d") != today:
        print("MARKET_CLOSED holiday"); return
    results.sort(key=lambda x: (-x["score"], -x["amount"]))
    save_candidates(today, results[:12])
    print(f"CLOSE_AUCTION {today} top {min(12, len(results))}")
    for r in results[:12]:
        print(f"- [{r['score']}] {r['name']}({r['code']}) {r['price']:,.0f}원 "
              f"({r['chg']:+.1f}%) | 거래대금 {r['amount']/1e8:.0f}억 | " + ", ".join(r["tags"]))

if __name__ == "__main__":
    main()
