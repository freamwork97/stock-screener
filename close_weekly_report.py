#!/usr/bin/env python3
"""Weekly win-rate report for closing-auction candidate follow-ups.
Reads close_followup_log.json (written by close_followup.py) and aggregates
this week's days (Mon~Sun of the run date; records with the same followup_date
are merged into one day) plus the all-time totals. Only items with a finite vs_cand (09:30 price vs. candidate
price) are counted; verdicts are recomputed from vs_cand (rounded to 0.1)
instead of the stored verdict field.
Facts only — no buy/sell advice. Prints WEEKLY_EMPTY when there is nothing."""
import os, json, math
from fractions import Fraction
from datetime import datetime, timezone, timedelta

BASE = os.path.dirname(os.path.abspath(__file__))
KST = timezone(timedelta(hours=9))
LOG = os.path.join(BASE, "close_followup_log.json")
HYPO_BUDGET = 10_000_000  # 가정투자: 종목당 예산(원), 후보가로 정수주 매수, 잔액은 현금
INITIAL_CAPITAL = 120_000_000  # 누적 가정투자: 첫 기록 시작 시점 계좌 잔고(원), 손익만큼 증감

def load_records():
    """(하루 기록 list, {followup_date: 후보 날짜 list}) 또는 None.
    유효한 하루만: candidate_date·followup_date 가 실제 날짜(YYYYMMDD)인 기록을 _merge_days 로
    followup_date 당 1기록으로 병합(_day_items — close_followup 저장·_simulate 와 같은 규칙)한 뒤,
    results 가 list 이고 vs_cand 유한한 항목이 1개 이상인 날
    (주간 존재 여부, records 수, 전체 누적 건수·일수 모두 이 하루 기준).
    후보 날짜는 그날 기록들의 candidate_date + 항목 _src (collapse 된 기록의 원래 후보일)."""
    try:
        with open(LOG, encoding="utf-8") as f:
            recs = json.load(f)["records"]
    except Exception:
        return None
    if not isinstance(recs, list):
        return None
    cands = {}
    for r in recs:
        if not _sim_rec(r):
            continue
        c = cands.setdefault(r["followup_date"], set())
        c.add(r["candidate_date"])
        c.update(x["_src"] for x in _items(r) if _valid_date(x.get("_src")))
    days = [r for r in _merge_days(recs) if isinstance(r.get("results"), list)
            and any(isinstance(x, dict) and _num(x.get("vs_cand")) for x in r["results"])]
    return days, {d: sorted(c) for d, c in cands.items()}

def _items(rec):
    results = rec.get("results")
    if not isinstance(results, list):
        return []
    return [x for x in results if isinstance(x, dict)]

def _num(v):
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError, OverflowError):
        return False

def _to_fraction(v):
    """원래 값을 그대로 Fraction 으로: bool 제외, int 는 float 변환이 유한할 때만 Fraction(int) 그대로,
    float 는 유한할 때만, 그 외 타입 제외 (None)."""
    try:
        if isinstance(v, bool):
            return None
        if isinstance(v, int):
            try:
                if not math.isfinite(float(v)):
                    return None
            except OverflowError:
                return None
            return Fraction(v)
        if isinstance(v, float):
            return Fraction(v) if math.isfinite(v) else None
    except Exception:
        pass
    return None

def _exact_mean(vals):
    """유한한 값만 Fraction 으로 정확 합산 후 개수로 나눠 float 반환. 값이 없거나 실패 시 None."""
    try:
        fr = [f for f in (_to_fraction(v) for v in vals) if f is not None]
        return float(sum(fr, Fraction(0)) / len(fr)) if fr else None
    except Exception:
        return None

def _safe(s):
    """출력용: 단독 서로게이트 등 인코딩 불가 문자를 치환해 print 시 UnicodeEncodeError 방지."""
    try:
        return str(s).encode("utf-8", "replace").decode("utf-8", "replace")
    except Exception:
        return "?"

def _fmt_rate(succ, fail):
    return f"{succ / (succ + fail) * 100:.1f}%" if succ + fail else "-"

def _pct(num, den):
    """num / den × 100, 결과가 비유한(금액이 유한해도 inf 가능)이면 None."""
    try:
        r = num / den * 100
    except (ZeroDivisionError, OverflowError):
        return None
    return r if math.isfinite(r) else None

def _verdict(vs_cand):
    v = round(vs_cand, 1)
    return "성공" if v > 0 else "실패" if v < 0 else "보합"

def tally(items):
    """(성공, 실패, 보합, 승률 문자열, 평균 변동률 문자열, 판정 건수).
    vs_cand 유한한 항목만 집계, 판정은 vs_cand(09:30 기준) 로 재계산."""
    items = [x for x in items if _num(x.get("vs_cand"))]
    vds = [_verdict(x["vs_cand"]) for x in items]
    succ, fail, flat = vds.count("성공"), vds.count("실패"), vds.count("보합")
    vals = [x["vs_cand"] for x in items]
    m = _exact_mean(vals)
    avg = "-" if m is None else f"{m:+.1f}%"
    return succ, fail, flat, _fmt_rate(succ, fail), avg, len(items)

def _hypo_ok(cand_price, cur):
    """가정투자 계산 가능 여부: cand_price·cur 가 둘 다 유효한 양수."""
    return _num(cand_price) and _num(cur) and cand_price > 0 and cur > 0

def _hypo(cand_price, cur, budget=HYPO_BUDGET):
    """종목당 budget 을 후보가로 정수주 매수했다고 가정한 09:30 평가.
    {"shares","invested","value","pnl"} 반환, 가격이 유효한 양수가 아니거나 0주면 None."""
    if not _hypo_ok(cand_price, cur):
        return None
    cp, c = float(cand_price), float(cur)
    try:
        shares = int(budget // cp)
    except (OverflowError, ValueError):
        return None
    if shares <= 0:
        return None
    invested, value = shares * cp, shares * c
    pnl = value - invested
    if not all(math.isfinite(v) for v in (shares, invested, value, pnl)):
        return None
    return {"shares": shares, "invested": invested, "value": value, "pnl": pnl}

def _hypo_sums(items, budget=HYPO_BUDGET):
    """vs_cand 유한한 항목 중 cand_price·cur 로 종목당 budget 가정투자 계산 가능한 항목만 합산.
    (투자금, 평가금, 손익, 계산 종목 수), 합계가 비유한(극단값)이면 None."""
    hs = [h for h in (_hypo(x.get("cand_price"), x.get("cur"), budget)
                      for x in items if _num(x.get("vs_cand"))) if h is not None]
    inv = sum(h["invested"] for h in hs)
    val = sum(h["value"] for h in hs)
    pnl = sum(h["pnl"] for h in hs)
    if not all(math.isfinite(v) for v in (inv, val, pnl)):
        return None
    return inv, val, pnl, len(hs)

def hypo_tally(items, budget=HYPO_BUDGET):
    """(투자금, 평가금, 손익, 수익률% 또는 None, 계산 종목 수).
    합계가 비유한이면 계산 가능 항목 0개로 취급: (0, 0, 0, None, 0). 수익률만 비유한이면 None."""
    s = _hypo_sums(items, budget)
    if s is None:
        return 0, 0, 0, None, 0
    inv, val, pnl, hn = s
    ret = _pct(pnl, inv) if inv > 0 else None
    return inv, val, pnl, ret, hn

def _day_budget(balance, n):
    """잔고 부족 시 종목당 금액 자동 조정: 잔고 >= n × HYPO_BUDGET 이면 HYPO_BUDGET,
    부족하면 잔고 // n (원 단위 내림). 잔고 <= 0 이면 n 과 무관하게 0 (가장 먼저 판정). 매일 새로 판정 (래칫 아님)."""
    if balance <= 0:
        return 0
    if n <= 0 or balance >= n * HYPO_BUDGET:
        return HYPO_BUDGET
    return int(balance // n)

def _sim_rec(r):
    """_simulate 대상 기록: dict 이고 candidate_date·followup_date 모두 실제 날짜."""
    return isinstance(r, dict) and _valid_date(r.get("followup_date")) and _valid_date(r.get("candidate_date"))

def _day_items(records, stamp=False):
    """같은 followup_date 기록들 → 하루치 항목 리스트 (병합만 — 유효성 필터링은 호출 측에서 병합 후에).
    항목별 유효 후보일 = 항목의 _src(실제 날짜일 때), 없으면 소속 기록의 candidate_date.
    (유효 후보일, 입력 순서) 오름차순으로 적용해 문자열 code 기준 나중 우선 병합, code 없는 항목은 순서대로 뒤에 포함.
    stamp=True 이고 서로 다른 후보일이 섞인 날이면 dict 항목마다 _src=유효 후보일 을 붙인 사본 반환 (저장용 —
    collapse 후에도 항목별 출처 후보일 보존). 단일 후보일인 날은 스탬프 없음."""
    pairs = []
    for r in records:
        res = r.get("results")
        if not isinstance(res, list):
            continue
        for x in res:
            src = x.get("_src") if isinstance(x, dict) else None
            pairs.append((src if _valid_date(src) else r["candidate_date"], len(pairs), x))
    pairs.sort(key=lambda p: (p[0], p[1]))
    merged, keyless = {}, []
    for src, _, x in pairs:
        if isinstance(x, dict) and isinstance(x.get("code"), str):
            merged[x["code"]] = (src, x)
        else:
            keyless.append((src, x))
    out = list(merged.values()) + keyless
    mixed = len({r["candidate_date"] for r in records} | {p[0] for p in pairs}) > 1
    if stamp and mixed:
        return [dict(x, _src=src) if isinstance(x, dict) else x for src, x in out]
    return [x for _, x in out]

def _merge_days(records, stamp=False):
    """_sim_rec 기록만 followup_date 별 하루 1기록으로 병합해 followup_date 오름차순 반환.
    results 는 _day_items (같은 날 모든 기록의 항목을 유효 후보일·입력 순서로 병합), 대표 필드는 candidate_date
    오름차순(같으면 입력 순서)으로 덮어써 나중 기록 기준. 그날 results 가 list 인 기록이 없으면 마지막 기록의 results."""
    days = {}
    for r in records:
        if _sim_rec(r):
            days.setdefault(r["followup_date"], []).append(r)
    out = []
    for d in sorted(days):
        group, rep = days[d], {}
        for r in sorted(group, key=lambda r: r["candidate_date"]):
            rep.update(r)
        if any(isinstance(r.get("results"), list) for r in group):
            rep["results"] = _day_items(group, stamp)
        out.append(rep)
    return out

def _simulate(records):
    """계좌 순차 시뮬레이션: _merge_days 로 만든 하루(followup_date) 단위 항목을 날짜순으로,
    INITIAL_CAPITAL 에서 시작해 그날 시작 잔고·그날 전체 계산 가능 종목 수로 예산 1회 결정, 손익 합산 1회, 잔고 갱신 1회.
    {followup_date: {"balance_before","budget","n","invested","value","pnl","hypo_n","balance_after"}}
    반환 (삽입 순서 = 시뮬레이션 순서)."""
    balance, out = INITIAL_CAPITAL, {}
    for r in _merge_days(records):
        # _day_items 병합 결과에서 유효 항목(vs_cand 유한)만 집계
        items = [x for x in _items(r) if _num(x.get("vs_cand"))]
        n = sum(1 for x in items if _hypo_ok(x.get("cand_price"), x.get("cur")))
        budget = _day_budget(balance, n)
        sums = _hypo_sums(items, budget)
        # 합계가 비유한이면 그날은 계산 가능 항목 0개 (n=0, 손익 0 → 잔고 변동 없음)
        if sums is None:
            n, sums = 0, (0, 0, 0, 0)
        inv, val, pnl, hn = sums
        # 손익이 유한해도 누적 잔고가 비유한이 되면 그날은 계산 가능 항목 0개 (잔고 변동 없음)
        if not math.isfinite(balance + pnl):
            n, inv, val, pnl, hn = 0, 0, 0, 0, 0
        out[r["followup_date"]] = {
            "balance_before": balance, "budget": budget, "n": n, "invested": inv,
            "value": val, "pnl": pnl, "hypo_n": hn, "balance_after": balance + pnl}
        balance += pnl
    return out

def _fmt_hypo(day):
    """일별: _simulate 의 그날 값. 종목당 예산이 줄어든 날은 조정 금액 표시."""
    adj = f" (종목당 {day['budget']:,.0f}원으로 조정)" if day["budget"] < HYPO_BUDGET else ""
    if day["invested"] <= 0:
        return f" | 가정투자 -{adj}"
    ret = _pct(day["pnl"], day["invested"])
    return f" | 가정투자 손익 {day['pnl']:+,.0f}원 ({'-' if ret is None else f'{ret:+.1f}%'}){adj}"

def _fmt_hypo_week(days):
    """계좌 모델 주간: 주 시작 잔고 = 주 첫 기록의 시작 잔고, 수익률은 주 시작 잔고 대비."""
    if not sum(d["hypo_n"] for d in days):
        return " | 가정투자 -"
    start, end = days[0]["balance_before"], days[-1]["balance_after"]
    pnl = end - start
    r = _pct(pnl, start) if start != 0 else None
    ret = "-" if r is None else f"{r:+.1f}%"
    return (f" | 가정투자 손익 {pnl:+,.0f}원 | "
            f"잔고 {start:,.0f}원 → {end:,.0f}원 ({ret})")

def _fmt_hypo_total(sim):
    """계좌 모델 누적: 잔고 = 시뮬레이션 최종 잔고, 수익률은 초기 자본 대비."""
    days = list(sim.values())
    if not sum(d["hypo_n"] for d in days):
        return " | 가정투자 -"
    end = days[-1]["balance_after"]
    pnl = end - INITIAL_CAPITAL
    ret = _pct(pnl, INITIAL_CAPITAL)
    return (f" | 가정투자 잔고 {end:,.0f}원 | "
            f"누적 손익 {pnl:+,.0f}원 ({'-' if ret is None else f'{ret:+.1f}%'})")

def _valid_date(value):
    # 정확히 8자리 ASCII 숫자일 때만 파싱 시도 ('2026111' 같은 7자리 거부)
    if not (isinstance(value, str) and len(value) == 8 and value.isascii() and value.isdigit()):
        return False
    try:
        datetime.strptime(value, "%Y%m%d")
        return True
    except (TypeError, ValueError):
        return False

def _anchor(x):
    """항목의 판정 기준시각: anchor 가 유효 "HH:MM" 이면 그 값, 아니면 "09:30" (anchor 없는 기존 항목)."""
    a = x.get("anchor")
    ok = (isinstance(a, str) and len(a) == 5 and a[2] == ":" and a[:2].isdigit() and a[3:].isdigit()
          and a.isascii() and int(a[:2]) <= 23 and int(a[3:]) <= 59)
    return a if ok else "09:30"

def main():
    now = datetime.now(KST)
    mon = (now - timedelta(days=now.weekday())).date()
    sun = mon + timedelta(days=6)
    wk_from, wk_to = mon.strftime("%Y%m%d"), sun.strftime("%Y%m%d")
    loaded = load_records()
    if not loaded or not loaded[0]:
        print("WEEKLY_EMPTY"); return
    recs, cands = loaded
    # 하루(followup_date) 단위: recs 는 followup_date 당 1기록, followup_date 오름차순
    week = [r for r in recs if wk_from <= r["followup_date"] <= wk_to]
    if not week:
        print("WEEKLY_EMPTY"); return

    sim = _simulate(recs)
    print(f"WEEKLY_REPORT {wk_from}~{wk_to} records={len(week)}")
    for rec in week:
        s, f, fl, rate, avg, _ = tally(_items(rec))
        d = rec["followup_date"]
        print(f"- {d} (후보 {', '.join(_safe(c) for c in cands[d])}): "
              f"성공 {s} / 실패 {f} / 보합 {fl} | 성공률 {rate} | 평균 변동률 {avg}"
              f"{_fmt_hypo(sim[d])}")

    wk_items = [(rec.get("followup_date"), x) for rec in week for x in _items(rec)]
    ranked = [(d, x) for d, x in wk_items if _num(x.get("vs_cand"))]
    if ranked:
        d, x = max(ranked, key=lambda t: t[1]["vs_cand"])
        print(f"- 주간 최고: {_safe(x.get('name'))}({_safe(x.get('code'))}) {d} {_anchor(x)} 기준 {x['vs_cand']:+.1f}%")
        d, x = min(ranked, key=lambda t: t[1]["vs_cand"])
        print(f"- 주간 최저: {_safe(x.get('name'))}({_safe(x.get('code'))}) {d} {_anchor(x)} 기준 {x['vs_cand']:+.1f}%")
    else:
        print("- 주간 최고: -")
        print("- 주간 최저: -")

    wk_all = [x for _, x in wk_items]
    s, f, fl, rate, avg, n = tally(wk_all)
    print(f"주간: 성공 {s} / 실패 {f} / 보합 {fl} | 승률 {rate} | 평균 변동률 {avg} (총 {n}건)"
          f"{_fmt_hypo_week([sim[rec['followup_date']] for rec in week])}")
    all_items = [x for rec in recs for x in _items(rec)]
    s, f, fl, rate, avg, n = tally(all_items)
    print(f"전체 누적: 성공 {s} / 실패 {f} / 보합 {fl} | 누적 승률 {rate} | "
          f"누적 평균 변동률 {avg} (총 {n}건, {len(recs)}일)"
          f"{_fmt_hypo_total(sim)}")

if __name__ == "__main__":
    main()
