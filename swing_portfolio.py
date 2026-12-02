#!/usr/bin/env python3
"""Swing portfolio manager.
  weekly  - (Mon 08:30) run swing screener, fill open slots up to 5 with new
            picks (TP=tgt1, SL=stop), capped by market regime (regime.py:
            ON=all slots, REDUCED=3, CAUTION=2), report them. Quiet if 5 already open.
  monitor - check open positions' TP/SL against today's 1-min high/low;
            close + alert on hits. Quiet outside market hours.
State: swing_state.json  (positions + history)
Usage: python3 swing_portfolio.py weekly|monitor
"""
import sys, os, json
from datetime import datetime, timezone, timedelta

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import swing_daily as SW
import screen_5m as S
import regime as R

KST = timezone(timedelta(hours=9))
STATE = os.path.join(BASE, "swing_state.json")
MAX_POS = 5

def load_state():
    if os.path.exists(STATE):
        try:
            return json.load(open(STATE))
        except Exception:
            pass
    return {"positions": [], "history": []}

def save_state(st):
    tmp = STATE + ".tmp"
    json.dump(st, open(tmp, "w"), ensure_ascii=False, indent=1)
    os.replace(tmp, STATE)

def weekly():
    st = load_state()
    today = datetime.now(KST).strftime("%Y-%m-%d")
    open_pos = [p for p in st["positions"] if p["status"] == "open"]
    slots = MAX_POS - len(open_pos)
    if slots <= 0:
        print(f"NO_NEW_PICKS ({len(open_pos)} positions still open)")
        return
    reg = R.get_regime()
    cap = reg["cap"]
    n_new = min(slots, cap if cap is not None else slots)
    results = SW.run_all()
    if not results:
        print("NO_DATA"); return
    # 제외: 현재 보유 중 + 14일 내 청산 종목 (재진입 방지)
    excl = {p["code"] for p in open_pos}
    for h in st["history"]:
        try:
            d = datetime.strptime(h.get("closed_date", "2000-01-01"), "%Y-%m-%d").date()
            if (datetime.now(KST).date() - d).days <= 14:
                excl.add(h["code"])
        except Exception:
            pass
    picks = [r for r in results if r["code"] not in excl][:n_new]
    if not picks:
        print("NO_NEW_PICKS (no eligible candidates)")
        return
    new_pos = []
    for r in picks:
        tp_pct = (r["tgt1"]/r["price"]-1)*100
        sl_pct = (r["stop"]/r["price"]-1)*100
        pos = {"code": r["code"], "name": r["name"], "status": "open",
               "picked_date": today, "entry_ref": r["price"],
               "tp": r["tgt1"], "sl": r["stop"], "tgt2": r["tgt2"],
               "tp_pct": round(tp_pct,1), "sl_pct": round(sl_pct,1),
               "setup": r["setup"], "score": r["score"], "tags": r["tags"][:6]}
        st["positions"].append(pos)
        new_pos.append(pos)
    save_state(st)
    print(R.regime_line(reg))
    print(f"WEEKLY_PICKS {len(new_pos)} (open slots now {len(open_pos)+len(new_pos)}/{MAX_POS})")
    for p in new_pos:
        print(f"- {p['name']}({p['code']}) 기준가 {p['entry_ref']:,.0f}원 | "
              f"익절 {p['tp']:,.0f}원({p['tp_pct']:+.1f}%) | "
              f"손절 {p['sl']:,.0f}원({p['sl_pct']:+.1f}%) | "
              f"2차목표 {p['tgt2']:,.0f}원 | {','.join(p['setup'])}")

def monitor():
    now = datetime.now(KST)
    if now.weekday() >= 5 or not (datetime.strptime("09:00","%H:%M").time()
            <= now.time() <= datetime.strptime("15:40","%H:%M").time()):
        print("MARKET_CLOSED"); return
    st = load_state()
    open_pos = [p for p in st["positions"] if p["status"] == "open"]
    if not open_pos:
        print("NO_POSITIONS"); return
    today_d = now.date()
    alerts = []
    for p in open_pos:
        try:
            code, data, err = S.fetch(p["code"])
            if data is None: continue
            df1 = data[1]
            t = df1[df1.index.date == today_d]
            if t.empty: continue
            dh, dl = float(t["h"].max()), float(t["l"].min())
            if dl <= p["sl"]:
                p["status"] = "closed"; p["closed_date"] = now.strftime("%Y-%m-%d")
                p["close_reason"] = "손절"; p["close_price"] = p["sl"]
                p["ret_pct"] = round((p["sl"]/p["entry_ref"]-1)*100, 1)
                alerts.append(("손절", p))
            elif dh >= p["tp"]:
                p["status"] = "closed"; p["closed_date"] = now.strftime("%Y-%m-%d")
                p["close_reason"] = "익절"; p["close_price"] = p["tp"]
                p["ret_pct"] = round((p["tp"]/p["entry_ref"]-1)*100, 1)
                alerts.append(("익절", p))
        except Exception:
            continue
    for _, p in alerts:
        st["history"].append({k: p[k] for k in
            ("code","name","picked_date","entry_ref","tp","sl",
             "close_reason","close_price","ret_pct","closed_date")})
    save_state(st)
    if alerts:
        print(f"ALERTS {len(alerts)}")
        for kind, p in alerts:
            print(f"- [{kind}] {p['name']}({p['code']}) {kind}가 {p['close_price']:,.0f}원 "
                  f"도달 (기준가 {p['entry_ref']:,.0f}원 대비 {p['ret_pct']:+.1f}%)")
        hist = st.get("history", [])
        tp_n = sum(1 for h in hist if h.get("close_reason") == "익절")
        sl_n = sum(1 for h in hist if h.get("close_reason") == "손절")
        tot = tp_n + sl_n
        if tot:
            print(f"누적 기록: 청산 {tot}건 (익절 {tp_n} / 손절 {sl_n}), "
                  f"익절 비율 {tp_n/tot*100:.1f}%")
    else:
        n = len(open_pos)
        print(f"NO_ALERTS ({n} open)")

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "weekly"
    if mode == "monitor":
        monitor()
    else:
        weekly()
