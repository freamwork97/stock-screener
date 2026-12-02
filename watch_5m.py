#!/usr/bin/env python3
"""Periodic 5-min screener with change detection.
Runs the multi-indicator screen, diffs against the previous snapshot, and
prints alerts (급등/급락/신규진입/점수급변/추세전환). Exits quietly when the
market is closed. State: snapshot_5m.json next to this script."""
import sys, json, os, time
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import screen_5m as S

KST = timezone(timedelta(hours=9))
SNAP = os.path.join(BASE, "snapshot_5m.json")

UP_T, DOWN_T = 3.0, -3.0      # 30분 내 등락률 알림 기준(%)
SCORE_NEW = 10                 # 신규 고득점 기준
SCORE_JUMP = 3                 # 점수 급등 기준
SCORE_DROP = 4                 # 점수 급락 기준(기존 고득점 대상)

def market_open():
    now = datetime.now(KST)
    if now.weekday() >= 5:
        return False, "weekend"
    if not (now.hour > 9 or (now.hour == 9 and now.minute >= 0)) or (now.hour, now.minute) >= (15, 40):
        return False, "hours"
    if now.hour < 9:
        return False, "hours"
    return True, ""

def run_screen():
    out = {}
    def one(code):
        try:
            c2, data, err = S.fetch(code)
            if data is None: return
            nm, df1 = data
            r = S.analyze(c2, nm, df1)
            if r: out[c2] = r
        except Exception:
            pass
    with ThreadPoolExecutor(max_workers=6) as ex:
        list(ex.map(one, [c for c, _ in S.UNIVERSE]))
        time.sleep(0.1)
    return out

def main():
    ok, why = market_open()
    if not ok:
        print(f"MARKET_CLOSED {why}")
        return
    results = run_screen()
    if not results:
        print("NO_DATA")
        return
    # 휴장일 체크: 대표 종목 마지막 봉 날짜가 오늘이 아니면 조용히 종료
    today = datetime.now(KST).strftime("%Y%m%d")
    # (analyze 결과엔 날짜가 없으므로 fetch로 확인)
    _, data, _ = S.fetch("005930")
    if data is None:
        print("NO_DATA"); return
    last_day = data[1].index[-1].strftime("%Y%m%d")
    if last_day != today:
        print(f"MARKET_CLOSED holiday(last bar {last_day})")
        return

    prev = {}
    if os.path.exists(SNAP):
        try: prev = json.load(open(SNAP))
        except Exception: prev = {}

    alerts = []
    for code, r in results.items():
        p = prev.get(code)
        if p is None:
            if r["score"] >= SCORE_NEW:
                alerts.append(("신규진입", code, r["name"],
                    f"점수 {r['score']}점으로 상위권 진입 (현재가 {r['price']:,.0f}원, {r['chg']:+.1f}%)"))
            continue
        mv = (r["price"] / p["price"] - 1) * 100 if p["price"] else 0
        if mv >= UP_T:
            alerts.append(("급등", code, r["name"],
                f"30분 내 +{mv:.1f}% (현재가 {r['price']:,.0f}원, 점수 {r['score']})"))
        elif mv <= DOWN_T:
            alerts.append(("급락", code, r["name"],
                f"30분 내 {mv:.1f}% (현재가 {r['price']:,.0f}원, 점수 {r['score']})"))
        ds = r["score"] - p["score"]
        if ds >= SCORE_JUMP:
            alerts.append(("점수급등", code, r["name"],
                f"점수 {p['score']}→{r['score']} (현재가 {r['price']:,.0f}원)"))
        elif ds <= -SCORE_DROP and p["score"] >= 8:
            alerts.append(("점수급락", code, r["name"],
                f"점수 {p['score']}→{r['score']} (현재가 {r['price']:,.0f}원)"))
        if r["dirc"] != p.get("dirc") and r["score"] >= 8:
            d = "상승전환" if r["dirc"] == 1 else "하락전환"
            alerts.append(("추세전환", code, r["name"],
                f"슈퍼트렌드 {d} (현재가 {r['price']:,.0f}원, 점수 {r['score']})"))
        if "MACD 골든크로스(최근)" in r["tags"] and "MACD 골든크로스(최근)" not in p.get("tags", []):
            alerts.append(("MACD크로스", code, r["name"],
                f"MACD 골든크로스 신규 발생 (현재가 {r['price']:,.0f}원, RSI {r['rsi']:.0f})"))

    snap = {code: {"score": r["score"], "price": r["price"], "chg": r["chg"],
                   "dirc": r["dirc"], "name": r["name"], "tags": r["tags"]}
            for code, r in results.items()}
    tmp = SNAP + ".tmp"
    json.dump(snap, open(tmp, "w"), ensure_ascii=False)
    os.replace(tmp, SNAP)

    if alerts:
        print(f"ALERTS {len(alerts)}")
        for t, code, name, detail in alerts[:10]:
            print(f"- [{t}] {name}({code}) {detail}")
    else:
        print("NO_ALERTS")

if __name__ == "__main__":
    main()
