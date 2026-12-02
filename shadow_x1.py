#!/usr/bin/env python3
"""X1 shadow tracker (페이퍼, 라이브 W1과 병행 관찰 — SPEC_SHADOW_X1.md).
  weekly  - 라이브 weekly와 동일 구조 (빈 슬롯 MAX 5, 레짐 상한, 보유+14일 내 청산 제외)
            + X1 필터: tgt1 <= price 인 퇴화 신호를 제외하고 다음 순위가 슬롯을 채운다.
  monitor - 라이브 monitor와 동일 로직 (당일 1분봉 고/저, 손절 우선), 섀도우 북만.
State: shadow_state.json (환경변수 SHADOW_STATE_PATH 로 재정의). 라이브 상태 파일은 일절 열지 않는다
       — 재정의 경로가 라이브 상태 파일(별칭/심볼릭/하드 링크 포함)로 해석되면 LiveStatePathError.
Usage: python3 shadow_x1.py weekly|monitor
"""
import sys, os, json
from datetime import datetime, timezone, timedelta

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import swing_daily as SW
import screen_5m as S
import regime as R

KST = timezone(timedelta(hours=9))
DEFAULT_STATE = os.path.join(BASE, "shadow_state.json")
# 격리 가드 전용 — 이 경로는 비교에만 쓰고 절대 열지 않는다.
LIVE_STATE = os.path.join(BASE, "swing_state.json")
MAX_POS = 5
REENTRY_DAYS = 14

class LiveStatePathError(RuntimeError):
    """섀도우 상태 경로가 라이브 상태 파일로 해석됨 — load/save 거부."""

def state_path():
    # 호출 시점에 해석 (테스트가 import 후 env 를 바꿔도 반영되도록)
    return os.environ.get("SHADOW_STATE_PATH") or DEFAULT_STATE

def checked_state_path(path=None):
    """path(기본 state_path()) 를 realpath 로 해석해 라이브 상태 파일(및 그 .tmp)과 같으면 거부.
    하드 링크는 경로 문자열로 안 잡히므로 둘 다 존재하면 samefile 로도 비교한다.
    save_state 는 자신의 .tmp 경로도 이 검사에 통과시킨다 (tmp 가 라이브로의 링크일 수 있음)."""
    if path is None:
        path = state_path()
    real = os.path.realpath(path)
    for live in (LIVE_STATE, LIVE_STATE + ".tmp"):
        live_real = os.path.realpath(live)
        same = real == live_real
        if not same and os.path.exists(path) and os.path.exists(live_real):
            same = os.path.samefile(path, live_real)
        if same:
            raise LiveStatePathError(
                f"shadow state path {path!r} resolves to live state {live_real!r}; refusing")
    return path

def now_kst():
    return datetime.now(KST)

def load_state():
    path = checked_state_path()   # try 밖: 거부는 삼키지 않는다
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return {"positions": [], "history": []}

def save_state(st):
    path = checked_state_path()
    tmp = checked_state_path(path + ".tmp")   # open(tmp, "w") 가 라이브를 truncate 하지 않도록
    with open(tmp, "w") as f:
        json.dump(st, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)

def is_degenerate(r):
    """X1 퇴화 신호: tgt1 <= price (동률 포함). backtest/rules.py 와 같이 `not tgt1 > price`
    로 판정해 NaN 도 제외한다."""
    return not r["tgt1"] > r["price"]

def select_x1(results, excl, n_new):
    """보유/재진입 제외 → X1 필터 → 상위 n_new. (picks, 집계 dict) 반환.
    E = 적격 후보열 (보유·재진입 제외 후, X1 적용 전).
    in_range: 픽이 있으면 E 에서 마지막 픽 인덱스까지 구간의 퇴화 수,
              픽이 없으면 E 의 앞 n_new 개 (필터가 없었다면 뽑혔을 후보) 중 퇴화 수."""
    all_degen = sum(1 for r in results if is_degenerate(r))
    eligible = [r for r in results if r["code"] not in excl]
    picks, last = [], None
    for i, r in enumerate(eligible):
        if len(picks) >= n_new:
            break
        if not is_degenerate(r):
            picks.append(r)
            last = i
    pick_range = eligible[:last + 1] if picks else eligible[:n_new]
    return picks, {"in_range": sum(1 for r in pick_range if is_degenerate(r)), "all": all_degen,
                   "eligible": sum(1 for r in eligible if is_degenerate(r)),
                   "n_candidates": len(results)}

def filter_line(f):
    return (f"SHADOW_FILTER degenerate_in_pick_range={f['in_range']} "
            f"(eligible {f['eligible']} / all candidates {f['all']} of {f['n_candidates']})")

def weekly():
    st = load_state()
    now = now_kst()
    today = now.strftime("%Y-%m-%d")
    open_pos = [p for p in st["positions"] if p["status"] == "open"]
    slots = MAX_POS - len(open_pos)
    if slots <= 0:
        print(f"SHADOW_NO_NEW_PICKS ({len(open_pos)} positions still open)")
        return
    reg = R.get_regime()
    cap = reg["cap"]
    n_new = min(slots, cap if cap is not None else slots)
    results = SW.run_all()
    if not results:
        print("SHADOW_NO_DATA"); return
    # 제외: 섀도우 보유 중 + 섀도우 14일 내 청산 종목 (재진입 방지)
    excl = {p["code"] for p in open_pos}
    for h in st["history"]:
        try:
            d = datetime.strptime(h.get("closed_date", "2000-01-01"), "%Y-%m-%d").date()
            if (now.date() - d).days <= REENTRY_DAYS:
                excl.add(h["code"])
        except Exception:
            pass
    picks, filt = select_x1(results, excl, n_new)
    if not picks:
        print(R.regime_line(reg))
        print("SHADOW_NO_NEW_PICKS (no eligible candidates)")
        print(filter_line(filt))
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
    print(f"SHADOW_WEEKLY_PICKS {len(new_pos)} (open slots now {len(open_pos)+len(new_pos)}/{MAX_POS})")
    for p in new_pos:
        print(f"- {p['name']}({p['code']}) 기준가 {p['entry_ref']:,.0f}원 | "
              f"익절 {p['tp']:,.0f}원({p['tp_pct']:+.1f}%) | "
              f"손절 {p['sl']:,.0f}원({p['sl_pct']:+.1f}%) | "
              f"2차목표 {p['tgt2']:,.0f}원 | {','.join(p['setup'])}")
    print(filter_line(filt))

def monitor():
    now = now_kst()
    if now.weekday() >= 5 or not (datetime.strptime("09:00","%H:%M").time()
            <= now.time() <= datetime.strptime("15:40","%H:%M").time()):
        print("SHADOW_MARKET_CLOSED"); return
    st = load_state()
    open_pos = [p for p in st["positions"] if p["status"] == "open"]
    if not open_pos:
        print("SHADOW_NO_POSITIONS"); return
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
        print(f"SHADOW_ALERTS {len(alerts)}")
        for kind, p in alerts:
            print(f"- [{kind}] {p['name']}({p['code']}) {kind}가 {p['close_price']:,.0f}원 "
                  f"도달 (기준가 {p['entry_ref']:,.0f}원 대비 {p['ret_pct']:+.1f}%)")
        hist = st.get("history", [])
        tp_n = sum(1 for h in hist if h.get("close_reason") == "익절")
        sl_n = sum(1 for h in hist if h.get("close_reason") == "손절")
        tot = tp_n + sl_n
        if tot:
            print(f"섀도우 누적 기록: 청산 {tot}건 (익절 {tp_n} / 손절 {sl_n}), "
                  f"익절 비율 {tp_n/tot*100:.1f}%")
    else:
        n = len(open_pos)
        print(f"SHADOW_NO_ALERTS ({n} open)")

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "weekly"
    if mode == "monitor":
        monitor()
    else:
        weekly()
