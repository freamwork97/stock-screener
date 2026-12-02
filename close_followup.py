#!/usr/bin/env python3
"""Closing-auction candidate follow-up.
Intended to run at ~09:30 KST on trading days. Reads the latest saved
close_auction candidates (from a previous trading day) and reports each
stock's move vs. the candidate price and vs. the previous close.
Success/fail verdict is based on the 09:30 current price (30 min after the
open) vs. the candidate price (vs_cand); the next-day open price (vs_open) is
kept as reference.
Anchor time override (e.g. delayed-open days): CLOSE_FOLLOWUP_ANCHOR=HH:MM, 09:00-15:30 (default 09:30).
Facts only — no buy/sell advice. Exits quietly when market is closed."""
import sys, os, json, fcntl, math, numbers
from fractions import Fraction
from datetime import datetime, time, timezone, timedelta

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
import screen_5m as S

KST = timezone(timedelta(hours=9))

LOG = os.path.join(BASE, "close_followup_log.json")
HYPO_BUDGET = 10_000_000  # 가정투자: 종목당 예산(원), 후보가로 정수주 매수, 잔액은 현금
INITIAL_CAPITAL = 120_000_000  # 누적 가정투자: 첫 기록 시작 시점 계좌 잔고(원), 손익만큼 증감

def _valid_hhmm(value):
    """정확히 "HH:MM" (2자리:2자리 ASCII, 0<=HH<=23, 0<=MM<=59) 문자열인지."""
    return (isinstance(value, str) and len(value) == 5 and value[2] == ":"
            and value[:2].isdigit() and value[3:].isdigit() and value.isascii()
            and int(value[:2]) <= 23 and int(value[3:]) <= 59)

SESSION_START, SESSION_END = time(9, 0), time(15, 30)  # _followup_data between_time 범위와 같음

def parse_anchor(value):
    """판정 기준시각 "HH:MM" (정확히 2자리:2자리, 09:00<=시각<=15:30 — 일중 데이터 범위) → time.
    잘못된 값이면 stderr 출력 후 SystemExit."""
    if _valid_hhmm(value):
        t = time(int(value[:2]), int(value[3:]))
        if SESSION_START <= t <= SESSION_END:
            return t
    print(f"ERROR: CLOSE_FOLLOWUP_ANCHOR 값이 잘못됨 (HH:MM 형식, 09:00~15:30 필요): {value!r}", file=sys.stderr)
    raise SystemExit(2)

def _read_candidates(path, want_date):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    date = str(d["date"])
    cands = d["candidates"]
    if date != want_date or not isinstance(cands, list):
        return None
    return date, cands

def load_candidates(prev_day):
    """prev_day(YYYYMMDD) 후보만 사용. 날짜별 파일 우선, 없으면 latest(날짜 일치 시)."""
    dated = os.path.join(BASE, f"close_candidates_{prev_day}.json")
    path = dated if os.path.exists(dated) else os.path.join(BASE, "close_candidates_latest.json")
    try:
        return _read_candidates(path, prev_day)
    except Exception:
        return None

def verdict(vs_cand):
    v = round(vs_cand, 1)
    return "성공" if v > 0 else "실패" if v < 0 else "보합"

def _rate(succ, fail):
    return succ / (succ + fail) * 100 if succ + fail else None

def _finite(v):
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return False
    try:
        return math.isfinite(float(v))
    except (TypeError, ValueError, OverflowError):
        return False

def _price(v):
    # numbers.Real 기준 검사: np.float64/np.int64 등 pandas·numpy 스칼라도 통과
    if isinstance(v, bool) or not isinstance(v, numbers.Real):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError, OverflowError):
        return None
    return f if math.isfinite(f) else None

def _pct(num, den):
    """num / den × 100, 결과가 비유한(금액이 유한해도 inf 가능)이면 None."""
    try:
        r = num / den * 100
    except (ZeroDivisionError, OverflowError):
        return None
    return r if math.isfinite(r) else None

def _hypo_prices(cand_price, cur):
    """가정투자 계산 가능한 (후보가, 현재가) 또는 None — 둘 다 유효한 양수일 때만."""
    cp, c = _price(cand_price), _price(cur)
    if cp is None or c is None or cp <= 0 or c <= 0:
        return None
    return cp, c

def _hypo(cand_price, cur, budget=HYPO_BUDGET):
    """종목당 budget 을 후보가로 정수주 매수했다고 가정한 09:30 평가.
    {"shares","invested","value","pnl"} 반환, 가격이 유효한 양수가 아니거나 0주면 None."""
    p = _hypo_prices(cand_price, cur)
    if p is None:
        return None
    cp, c = p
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
    """각 항목의 cand_price·cur 로 종목당 budget _hypo 재계산 후 합산 (저장된 hypo_* 필드는 사용 안 함).
    (invested, value, pnl, 계산 종목 수), 합계가 비유한(극단값)이면 None."""
    hs = [h for h in (_hypo(x.get("cand_price"), x.get("cur"), budget) for x in items) if h is not None]
    inv = sum(h["invested"] for h in hs)
    val = sum(h["value"] for h in hs)
    pnl = sum(h["pnl"] for h in hs)
    if not all(math.isfinite(v) for v in (inv, val, pnl)):
        return None
    return inv, val, pnl, len(hs)

def _hypo_total(items, budget=HYPO_BUDGET):
    """(invested, value, pnl, return% 또는 None, 계산 종목 수).
    합계가 비유한이면 계산 가능 항목 0개로 취급: (0, 0, 0, None, 0). 수익률만 비유한이면 None."""
    s = _hypo_sums(items, budget)
    if s is None:
        return 0, 0, 0, None, 0
    inv, val, pnl, hn = s
    ret = _pct(pnl, inv) if inv > 0 else None
    return inv, val, pnl, ret, hn

def _hypo_n(items):
    """그날 가정투자 계산 가능 항목 수 (cand_price·cur 가 유효한 양수)."""
    return sum(1 for x in items if _hypo_prices(x.get("cand_price"), x.get("cur")) is not None)

def _day_budget(balance, n):
    """잔고 부족 시 종목당 금액 자동 조정: 잔고 >= n × HYPO_BUDGET 이면 HYPO_BUDGET,
    부족하면 잔고 // n (원 단위 내림). 잔고 <= 0 이면 n 과 무관하게 0 (가장 먼저 판정). 매일 새로 판정 (래칫 아님)."""
    if balance <= 0:
        return 0
    if n <= 0 or balance >= n * HYPO_BUDGET:
        return HYPO_BUDGET
    return int(balance // n)

def _record_hypo(items, balance):
    """기록 단위 가정투자: 시작 잔고 balance·계산 가능 수 n 으로 예산을 정해 합산.
    (budget, n, invested, value, pnl, hypo_n). 합계가 비유한이면 계산 가능 항목 0개로 취급
    (n=0, 손익 0 → 잔고 변동 없음; 예산은 판정에 쓴 값 그대로 — summarize 도 같은 예산에서 0개 처리)."""
    n = _hypo_n(items)
    budget = _day_budget(balance, n)
    s = _hypo_sums(items, budget)
    if s is None:
        return budget, 0, 0, 0, 0, 0
    return (budget, n) + s

def _merge_pair(prev, r):
    """두 기록을 하나로: results 는 문자열 code 기준 병합(r 우선), code 없는 항목은 그대로 유지,
    그 외 대표 필드는 r 기준."""
    merged, keyless = {}, []
    for x in [x for rr in (prev, r) if isinstance(rr.get("results"), list) for x in rr["results"]]:
        if isinstance(x, dict) and isinstance(x.get("code"), str):
            merged[x["code"]] = x
        else:
            keyless.append(x)
    res = (list(merged.values()) + keyless
           if isinstance(prev.get("results"), list) or isinstance(r.get("results"), list)
           else r.get("results"))
    return {**prev, **r, "results": res}

def _merge_records(records):
    """같은 (candidate_date, followup_date) 기록들을 _merge_pair 로 하나로 병합 (첫 등장 위치 유지, 나중 기록 우선).
    키가 같은 기록이 없으면 원본 그대로."""
    out, idx = [], {}
    for r in records:
        try:
            k = (r.get("candidate_date"), r.get("followup_date"))
            hash(k)
        except Exception:
            out.append(r); continue
        if k not in idx:
            idx[k] = len(out); out.append(r); continue
        out[idx[k]] = _merge_pair(out[idx[k]], r)
    return out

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
    오름차순(같으면 입력 순서)으로 덮어써 나중 기록 기준. 그날 results 가 list 인 기록이 없으면 마지막 기록의 results.
    같은 기록 안의 code 중복도 여기(_day_items)서만 나중 우선으로 처리 (별도 dedup 없음)."""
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

def _sim_item(x):
    """_simulate 가 가정투자 집계에 넣는 항목 조건: dict 이고 vs_cand 가 유한 (기존 누적 집계 규칙과 동일).
    _fill_record 의 항목별 hypo_* 저장도 이 조건을 통과한 항목만 채움."""
    return isinstance(x, dict) and _finite(x.get("vs_cand"))

def _simulate(records):
    """계좌 순차 시뮬레이션: _merge_days 로 만든 하루(followup_date) 단위 항목을 날짜순으로,
    INITIAL_CAPITAL 에서 시작해 그날 시작 잔고·그날 전체 계산 가능 종목 수로 예산 1회 결정, 손익 합산 1회, 잔고 갱신 1회.
    {followup_date: {"balance_before","budget","n","invested","value","pnl","hypo_n","balance_after"}}
    반환 (삽입 순서 = 시뮬레이션 순서)."""
    balance, out = INITIAL_CAPITAL, {}
    for r in _merge_days(records):
        res = r.get("results")
        # _sim_item 통과 항목(vs_cand 유한)만 집계
        items = [x for x in res if _sim_item(x)] if isinstance(res, list) else []
        budget, n, inv, val, pnl, hn = _record_hypo(items, balance)
        # 손익이 유한해도 누적 잔고가 비유한이 되면 그날은 계산 가능 항목 0개 (잔고 변동 없음)
        if not math.isfinite(balance + pnl):
            n, inv, val, pnl, hn = 0, 0, 0, 0, 0
        out[r["followup_date"]] = {
            "balance_before": balance, "budget": budget, "n": n, "invested": inv,
            "value": val, "pnl": pnl, "hypo_n": hn, "balance_after": balance + pnl}
        balance += pnl
    return out

def _final_balance(sim):
    return next(reversed(sim.values()))["balance_after"] if sim else INITIAL_CAPITAL

# _simulate 대상이 아닌 기록(날짜 비정상)용: 항목 hypo_* 는 None, summary hypo 는 0/None (hypo_budget None)
_NO_SIM = {"budget": None, "n": 0, "invested": 0, "value": 0, "pnl": 0, "hypo_n": 0}

def _fill_record(rec, day):
    """sim 하루 항목 day(그날 예산·n·합계)로 rec 의 항목별 hypo_* 와 summary 를 채운 사본 반환.
    판정 통계는 summarize 재계산(vs_cand 유한 항목 기준), hypo 합계·hypo_budget 은 day 값.
    dict 항목의 verdict 는 저장값 대신 vs_cand 로 재계산 (vs_cand 비유한이면 None — 누적·주간과 같은 기준).
    항목별 hypo_* 는 _sim_item 통과 항목만 그날 예산으로 채우고, 나머지 dict 항목은 None 으로 비움.
    n=0 (계산 가능 항목 없음, 합계·잔고 비유한으로 제외, 또는 _NO_SIM) 이면 전 항목 hypo_* 는 None, summary 합계는 0/None.
    results 가 list 가 아니면 results 는 그대로 두고 summary 를 빈 results 기준(summarize([]))으로
    다시 만든 뒤 hypo 부분을 day 값(0/None)으로 채움 (원본 summary 의 옛 금액·Infinity 제거)."""
    res = rec.get("results")
    budget, n = day["budget"], day["n"]
    if isinstance(res, list):
        item_budget = budget if n else 0
        results = [_fill_hypo(dict(x, verdict=verdict(x["vs_cand"]) if _finite(x.get("vs_cand")) else None),
                              item_budget if _sim_item(x) else 0) if isinstance(x, dict) else x
                   for x in res]
        summ = summarize([x for x in results if isinstance(x, dict)], budget or 0)
    else:
        results = res
        summ = summarize([], budget or 0)
    inv = day["invested"]
    summ.update(hypo_invested=inv, hypo_value=day["value"], hypo_pnl=day["pnl"],
                hypo_return=_pct(day["pnl"], inv) if inv > 0 else None, hypo_n=day["hypo_n"],
                hypo_budget=budget)
    return dict(rec, results=results, summary=summ)

def _refill_all(records):
    """전체 records 를 _simulate 한 뒤 모든 기록을 그날(followup_date) sim 항목으로 _fill_record.
    과거 날짜 재실행 시 뒤 날짜 기록의 예산·hypo_*·summary 도 함께 갱신됨.
    sim 대상이 아닌 기록(날짜 비정상)은 _NO_SIM 으로 정리 (verdict 재계산, hypo_* None, summary hypo 0/None)."""
    sim = _simulate(records)
    return [r if not isinstance(r, dict)
            else _fill_record(r, sim[r["followup_date"]] if _sim_rec(r) else _NO_SIM)
            for r in records]

def _prepare(old, rec):
    """old(로그 기록들) + 오늘 기록 rec → (저장할 전체 records, 저장될 오늘 기록).
    _sim_rec 기록은 _merge_days(stamp=True) 로 followup_date 당 1기록 (병합 규칙은 _simulate 와 동일한 _day_items,
    후보일이 섞인 날은 항목에 _src 스탬프). 오늘 기록은 같은 날 기존 기록 뒤에 rec 를 넣어 병합(같은 후보일이면 rec 우선,
    rec 안의 code 중복도 _day_items 규칙대로 나중 항목 우선)한 다음 유효 항목(_sim_item 통과)은 vs_cand 내림차순, 비정상 항목은 버리지 않고
    그 뒤에 병합 순서대로 — 저장에 남겨야 이후 병합에서도 계속 이겨 제외됨 (제외는 집계·표시에서만, verdict None·hypo_* None).
    날짜 비정상 기록은 _merge_records 로 같은 키만 병합. 정렬 후 _refill_all 로 모든 기록의 hypo_*·summary 를
    재계산하고 _sanitize 로 비유한 float 는 None."""
    fd = rec["followup_date"]
    sim_old = [r for r in old if _sim_rec(r)]
    today = _merge_days([r for r in sim_old if r["followup_date"] == fd] + [rec], stamp=True)[0]
    # 기록 단위 anchor = 그날 마지막 실행(rec)의 앵커 — 후보일이 다르면 _merge_days 대표 필드에서 옛 기록 값이 이길 수 있음
    # (항목별 실제 앵커는 각 항목의 anchor)
    if "anchor" in rec:
        today["anchor"] = rec["anchor"]
    # 유효 anchor 없는 dict 항목(구 버전 기록 — 전부 09:30 기준 계산)은 출처 "09:30" 을 사본에 찍어 보존
    # (조회 실패로 유지된 구 항목이 다른 앵커 실행과 섞여도 항목별 기준시각이 정확하도록; 다른 날짜 기록은 그대로)
    if isinstance(today.get("results"), list):
        today["results"] = [dict(x, anchor="09:30") if isinstance(x, dict) and not _valid_hhmm(x.get("anchor")) else x
                            for x in today["results"]]
    # 비정상 항목도 저장에 남김 (버리면 나중에 중간 후보일의 같은 code 정상 항목이 부활) — 제외는 집계·표시에서만
    res = today["results"]
    if isinstance(res, list):
        today["results"] = (sorted((x for x in res if _sim_item(x)), key=lambda x: -x["vs_cand"])
                            + [x for x in res if not _sim_item(x)])
    recs = (_merge_days([r for r in sim_old if r["followup_date"] != fd], stamp=True) + [today]
            + _merge_records([r for r in old if not _sim_rec(r)]))
    recs.sort(key=lambda r: (str(r.get("followup_date")), str(r.get("candidate_date"))))
    recs = _sanitize(_refill_all(recs))
    return recs, next(r for r in recs if _sim_rec(r) and r["followup_date"] == fd)

def _valid_date(value):
    # 정확히 8자리 ASCII 숫자일 때만 파싱 시도 ('2026111' 같은 7자리 거부)
    if not (isinstance(value, str) and len(value) == 8 and value.isascii() and value.isdigit()):
        return False
    try:
        datetime.strptime(value, "%Y%m%d")
        return True
    except (TypeError, ValueError):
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

def _avg(vals):
    m = _exact_mean(vals)
    return 0.0 if m is None else m

def summarize(results, budget=HYPO_BUDGET):
    """vs_cand 유한한 항목만으로 건수·성공률·평균(vs_cand·vs_open)·가정투자 합계 (누적·주간과 같은 기준).
    판정은 저장된 verdict 대신 vs_cand 로 재계산."""
    results = [r for r in results if _finite(r.get("vs_cand"))]
    vds = [verdict(r["vs_cand"]) for r in results]
    succ, fail = vds.count("성공"), vds.count("실패")
    return {"success": succ, "fail": fail, "flat": len(results) - succ - fail,
            "success_rate": _rate(succ, fail),
            "avg_vs_open": _avg(r.get("vs_open") for r in results),
            "avg_vs_cand": _avg(r.get("vs_cand") for r in results),
            **dict(zip(("hypo_invested", "hypo_value", "hypo_pnl", "hypo_return", "hypo_n"),
                       _hypo_total(results, budget))),
            "hypo_budget": budget}

def load_log():
    """파일 없음 → []. 파일은 있는데 읽기/파싱 실패 → None (덮어쓰기 방지용 구분)."""
    try:
        with open(LOG, encoding="utf-8") as f:
            recs = json.load(f)["records"]
    except FileNotFoundError:
        return []
    except Exception as e:
        print(f"WARN: close_followup_log.json 읽기 실패: {e}", file=sys.stderr)
        return None
    if not isinstance(recs, list):
        print("WARN: close_followup_log.json 형식 오류 (records 가 list 아님)", file=sys.stderr)
        return None
    bad = sum(1 for r in recs if not isinstance(r, dict))
    if bad:
        print(f"WARN: close_followup_log.json records 에 dict 아닌 항목 {bad}건 건너뜀", file=sys.stderr)
    return [r for r in recs if isinstance(r, dict)]

def _sanitize(v):
    """dict/list 를 재귀로 돌며 float NaN·inf·-inf 를 None 으로 바꾼 사본 (키·문자열·int·bool 은 그대로)."""
    if isinstance(v, dict):
        return {k: _sanitize(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_sanitize(x) for x in v]
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v

def save_record(rec):
    """잠금 안에서 읽은 최신 로그 전체 + 오늘 기록 rec 를 _prepare 로 정리해 저장:
    같은 followup_date 기록은 _day_items 규칙으로 하루 1기록으로 합침
    (항목별 유효 후보일 순 code 병합 — 같은 후보일이면 새 결과 우선, 나중 후보일 우선, 새 결과에 없는 종목은 기존 유지;
    비정상 항목도 그대로 저장 — 집계·당일 표시에서만 제외).
    전체 records 를 _simulate 해 오늘뿐 아니라 모든 기록의 hypo_*·summary(hypo_budget 포함)를
    그날 sim 항목(날짜순 시작 잔고·예산·제외 판정)으로 재계산 (_refill_all), 날짜 비정상 기록도 정리.
    저장 직전 전체 records 를 _sanitize 해 비유한 float 는 None 으로 저장하고,
    json.dump(allow_nan=False) 로 남은 비유한 값이 있으면 저장 실패로 처리.
    성공 시 (True, 저장된 전체 records, 저장된 오늘 기록). 잠금/읽기/쓰기/교체 실패 시 기존 파일 보존, (False, [], None)."""
    try:
        lock_fd = os.open(LOG + ".lock", os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as e:
        print(f"WARN: close_followup_log.json.lock 열기 실패 — 저장 건너뜀: {e}", file=sys.stderr)
        return False, [], None
    try:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
        except OSError as e:
            print(f"WARN: close_followup_log.json.lock 잠금 실패 — 저장 건너뜀: {e}", file=sys.stderr)
            return False, [], None
        old = load_log()
        if old is None:
            print("WARN: 기존 close_followup_log.json 을 읽지 못해 저장 중단 (기존 파일 보존)", file=sys.stderr)
            return False, [], None
        # 같은 키·같은 followup_date 기록을 하나로 합친 뒤 모든 기록의 hypo_*·summary 재확정 (followup_date 당 1기록)
        recs, rec = _prepare(old, rec)
        tmp = LOG + ".tmp" + str(os.getpid())
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump({"records": recs}, f, ensure_ascii=False, indent=1, allow_nan=False)
            os.replace(tmp, LOG)
        except Exception as e:
            print(f"WARN: close_followup_log.json 저장 실패: {e}", file=sys.stderr)
            try: os.remove(tmp)
            except OSError: pass
            return False, [], None
        return True, recs, rec
    finally:
        try: fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError: pass
        os.close(lock_fd)

def _label(r):
    """출력용 종목 표시: name, 없으면 code, 그것도 없으면 '-' (_safe 적용)."""
    for k in ("name", "code"):
        v = r.get(k)
        if v is not None and v != "":
            return _safe(v)
    return "-"

def _verdict_label(items):
    """판정 줄 라벨: 표시 항목들의 항목별 anchor(유효 "HH:MM" 아니면 구 버전 기본값 "09:30" — 주간 리포트 _anchor 와 같은 기준)
    집합이 1개면 '판정(HH:MM 기준)', 2개 이상이면 '판정(기준시각 항목별 상이)'."""
    anchors = {x.get("anchor") if _valid_hhmm(x.get("anchor")) else "09:30" for x in items}
    return f"판정({anchors.pop()} 기준)" if len(anchors) == 1 else "판정(기준시각 항목별 상이)"

def _fmt_rate(rate):
    return "-" if rate is None else f"{rate:.1f}%"

def _fmt_hypo_item(r, budget=HYPO_BUDGET):
    h = _hypo(r.get("cand_price"), r.get("cur"), budget)
    return " | 가정투자 -" if h is None else f" | 가정투자 손익 {h['pnl']:+,.0f}원 ({h['shares']}주)"

def _fmt_hypo(label, inv, val, pnl, ret, n=None, total=None):
    # 수익률만 비유한(None)이고 투자금이 있으면 금액은 표시, 수익률만 '-'
    if ret is None and not (_finite(inv) and inv > 0):
        return f"{label}: -"
    tail = f" ({n}종목 기준)" if n is not None and total is not None and n < total else ""
    rs = "-" if ret is None else f"{ret:+.1f}%"
    return (f"{label}: 투자 {inv:,.0f}원 → 평가 {val:,.0f}원 | "
            f"손익 {pnl:+,.0f}원 ({rs}){tail}")

def _fmt_account(label, pnl, n):
    """초기 자본 INITIAL_CAPITAL 계좌 모델: 잔고 = 초기 자본 + 누적 손익, 수익률은 초기 자본 대비."""
    if not n:
        return f"{label}: -"
    ret = _pct(pnl, INITIAL_CAPITAL)
    return (f"{label}: 잔고 {INITIAL_CAPITAL + pnl:,.0f}원 | "
            f"누적 손익 {pnl:+,.0f}원 ({'-' if ret is None else f'{ret:+.1f}%'})")

def _placeholder(cand, nm, cprice, anchor=time(9, 30)):
    """데이터는 받았지만 유효 값을 못 만든 후보의 자리표시 항목: 가격·변동률 전부 None (vs_cand None →
    집계·표시 제외). 저장 병합에서 같은 날 기존 같은 code 항목을 덮어 옛 정상 값이 집계에 남지 않게 함.
    anchor 는 이 항목을 계산한 앵커 ("HH:MM" 으로 저장)."""
    cp = cprice if cprice is not None and cprice > 0 else None
    return {"code": cand["code"], "name": cand.get("name") or nm,
            "score": cand.get("score"), "cand_price": cp,
            "open_price": None, "vs_open": None, "cur": None,
            "prev_c": None, "vs_cand": None, "vs_prev": None,
            "hypo_shares": None, "hypo_invested": None,
            "hypo_value": None, "hypo_pnl": None, "anchor": anchor.strftime("%H:%M")}

def followup(cand, today_date, anchor=time(9, 30)):
    """데이터 조회 실패(S.fetch 예외·data None)만 None — 데이터를 받았는데 유효 값을 못 만들면 (오늘 봉·앵커 이하 봉
    없음, 가격 비정상, vs_cand 비유한, 처리 중 예외) 자리표시 항목 (_placeholder)."""
    try:
        _, data, _ = S.fetch(cand["code"])
    except Exception:
        return None
    if data is None:
        return None
    cprice = _price(cand.get("price"))
    try:
        return _followup_data(cand, today_date, data, cprice, anchor)
    except Exception:
        # 데이터 형태 이상(열 누락 등)으로 처리 중 예외 → 조회 실패가 아니므로 자리표시로 기존 항목을 덮음
        return _placeholder(cand, data[0] if isinstance(data, tuple) and data else None, cprice, anchor)

def _followup_data(cand, today_date, data, cprice, anchor=time(9, 30)):
    """조회된 data 로 후속 항목 계산 — 유효 값을 못 만들면 자리표시, 예외는 호출자(followup)가 자리표시로."""
    nm, df1 = data
    d1 = df1.between_time("09:00", "15:30")
    today = d1[d1.index.date == today_date]
    if today.empty:
        return _placeholder(cand, nm, cprice, anchor)
    # 현재가는 앵커(기본 09:30) 시각 이하 마지막 봉 종가로 고정 (앵커 이후 재실행해도 같은 판정)
    upto = today[today.index.time <= anchor]
    if upto.empty:
        return _placeholder(cand, nm, cprice, anchor)
    cur = _price(upto["c"].iloc[-1])
    if cur is None or cprice is None or cur <= 0 or cprice <= 0:
        return _placeholder(cand, nm, cprice, anchor)
    vs_cand = (cur / cprice - 1) * 100
    # 입력이 유한해도 비율이 inf 가 될 수 있음
    if not math.isfinite(vs_cand):
        return _placeholder(cand, nm, cprice, anchor)
    # 시가·전일 종가는 참고값: 없거나 비정상이면 None
    open_price = _price(today["o"].iloc[0]) if "o" in today.columns else None
    if open_price is not None and open_price <= 0:
        open_price = None
    closes = d1["c"].groupby(d1.index.date).last().dropna()
    prev = closes[closes.index < today_date]
    prev_c = None if prev.empty else _price(prev.iloc[-1])
    if prev_c is not None and prev_c <= 0:
        prev_c = None
    vs_open = None if open_price is None else (open_price / cprice - 1) * 100
    if vs_open is not None and not math.isfinite(vs_open):
        open_price = vs_open = None
    vs_prev = None if prev_c is None else (cur / prev_c - 1) * 100
    if vs_prev is not None and not math.isfinite(vs_prev):
        vs_prev = None
    # hypo_* 는 main 이 오늘 예산을 정한 뒤 _fill_hypo 로 채움
    return {"code": cand["code"], "name": cand.get("name") or nm,
            "score": cand.get("score"), "cand_price": cprice,
            "open_price": open_price, "vs_open": vs_open, "cur": cur,
            "prev_c": prev_c, "vs_cand": vs_cand,
            "vs_prev": vs_prev,
            "hypo_shares": None, "hypo_invested": None,
            "hypo_value": None, "hypo_pnl": None, "anchor": anchor.strftime("%H:%M")}

def _fill_hypo(r, budget):
    """항목의 hypo_* 필드를 종목당 budget 기준으로 채움 (계산 불가·0주면 None)."""
    h = _hypo(r.get("cand_price"), r.get("cur"), budget) or {}
    r.update(hypo_shares=h.get("shares"), hypo_invested=h.get("invested"),
             hypo_value=h.get("value"), hypo_pnl=h.get("pnl"))
    return r

def main():
    anchor = parse_anchor(os.environ.get("CLOSE_FOLLOWUP_ANCHOR", "09:30"))
    now = datetime.now(KST)
    today = now.strftime("%Y%m%d")
    if now.weekday() >= 5:
        print("MARKET_CLOSED weekend"); return
    # 앵커 시각 전 실행: 앵커 봉이 아직 없어 이전 봉을 앵커 판정으로 저장할 수 있음 — 조회·저장 없이 종료
    if now.time() < anchor:
        print("NO_DATA"); return
    try:
        _, data, _ = S.fetch("005930")
    except Exception:
        data = None
    if data is None or data[1].empty:
        print("NO_DATA"); return
    ref = data[1]
    if ref.index[-1].strftime("%Y%m%d") != today:
        print("MARKET_CLOSED holiday"); return
    prev_days = sorted(d for d in {ts.strftime("%Y%m%d") for ts in ref.index} if d < today)
    if not prev_days:
        print("NO_DATA"); return
    prev_day = prev_days[-1]
    loaded = load_candidates(prev_day)
    if loaded is None:
        print("NO_CANDIDATES"); return
    cdate, cands = loaded
    from concurrent.futures import ThreadPoolExecutor
    def one(cand):
        try:
            return followup(cand, now.date(), anchor)
        except Exception:
            return None
    # 후보 순서 그대로 (ex.map 은 입력 순서 유지) — code 중복은 여기서 거르거나 정렬하지 않고
    # _prepare 의 _day_items 가 이 순서 기준 나중 우선으로 처리, 정렬도 _prepare 에서 병합 후에.
    # 자리표시 항목(vs_cand None)도 포함해 병합에 전달 — 조회 실패(None)만 빠져 기존 기록 유지
    with ThreadPoolExecutor(max_workers=6) as ex:
        results = [r for r in ex.map(one, cands) if r]
    # 항목 자체가 없을 때(전부 조회 실패)만 저장 없이 종료 — 자리표시만 있어도 저장해 같은 날 기존 정상 항목을 덮음
    if not results:
        print("NO_DATA"); return
    for r in results:
        r["verdict"] = verdict(r["vs_cand"]) if _finite(r.get("vs_cand")) else None
    rec = {"candidate_date": cdate, "followup_date": today,
           "checked_at": now.isoformat(timespec="seconds"), "anchor": anchor.strftime("%H:%M"),
           "results": results}
    saved, recs, final = save_record(rec)
    if not saved:
        # 저장 실패 시 당일 출력용 폴백 (저장 성공 경로와 같은 _prepare): 지금 읽을 수 있는 기록 + 오늘 기록을
        # 같은 키·같은 followup_date 병합 후 _refill_all·_sanitize 한 오늘 기록 (저장된 기록과 같은 형태)
        _, final = _prepare(load_log() or [], rec)
    # 당일 출력은 저장 성공 시 저장된 오늘 기록, 실패 시 폴백 (둘 다 병합된 results·summary·hypo_budget)
    results, summ = final["results"], final["summary"]
    budget = summ["hypo_budget"]
    # 합계 비유한으로 계산 가능 0개 취급된 날은 항목별 가정투자도 '-' (hypo_n=0 이면 원래 전부 '-')
    item_budget = budget if summ["hypo_n"] else 0
    # 저장 기록엔 비정상 항목(vs_cand 비유한)도 남아 있음 — 종목 줄·최고·최저는 vs_cand 유한 항목만 (판정·요약은 summary)
    results = [r for r in results if _sim_item(r)]
    # 저장(또는 폴백) 후 병합된 그날 기록에 유효 항목이 없으면 (전부 자리표시) FOLLOWUP 대신 NO_DATA
    if not results:
        print("NO_DATA"); return
    print(f"FOLLOWUP {cdate} -> {today} n={len(results)}")
    for r in results:
        # 병합된 기존 항목은 필드가 비정상일 수 있어 숫자 필드는 검증 후 출력
        vs_prev, open_price, vs_open = (_price(r.get(k)) for k in ("vs_prev", "open_price", "vs_open"))
        cur = _price(r.get("cur"))
        day = "당일 -" if vs_prev is None else f"당일 {vs_prev:+.1f}%"
        opn = ("시가 -" if open_price is None or vs_open is None
               else f"시가 {open_price:,.0f}원 (후보가 대비 {vs_open:+.1f}%)")
        print(f"- [{_safe(r.get('score'))}] {_safe(r.get('name'))}({_safe(r.get('code'))}) "
              f"현재가 {'-' if cur is None else f'{cur:,.0f}'}원 (후보가 대비 {r['vs_cand']:+.1f}%, {day}) | "
              f"{opn} | "
              f"{_safe(r.get('verdict') or '-')}{_fmt_hypo_item(r, item_budget)}")
    hilo = (f"최고 {_label(results[0])} {results[0]['vs_cand']:+.1f}% | "
            f"최저 {_label(results[-1])} {results[-1]['vs_cand']:+.1f}%" if results else "최고 - | 최저 -")
    print(f"{_verdict_label(results)}: 성공 {summ['success']} / 실패 {summ['fail']} / 보합 {summ['flat']} | "
          f"성공률 {_fmt_rate(summ['success_rate'])} | 평균 변동률 {summ['avg_vs_cand']:+.1f}% | {hilo}")
    label = ("가정투자(종목당 1천만원)" if budget == HYPO_BUDGET
             else f"가정투자(종목당 {budget:,.0f}원, 잔고 부족으로 조정)")
    print(_fmt_hypo(label, summ["hypo_invested"], summ["hypo_value"],
                    summ["hypo_pnl"], summ["hypo_return"], summ["hypo_n"], len(results)))
    if not saved:
        print("누적: (기록 저장 실패로 누적 집계 생략)"); return
    # candidate_date·followup_date 가 실제 날짜인 기록만 누적 대상, followup_date 당 하루 1기록으로 병합 (_simulate 와 같은 기준)
    recs = _merge_days(recs)
    # vs_cand 유한한 항목만 집계, 판정은 저장된 verdict 대신 vs_cand(09:30 기준) 로 재계산
    allr = [x for rec in recs if isinstance(rec.get("results"), list) for x in rec["results"]
            if isinstance(x, dict) and _finite(x.get("vs_cand"))]
    vds = [verdict(x["vs_cand"]) for x in allr]
    ts, tf, tflat = vds.count("성공"), vds.count("실패"), vds.count("보합")
    vals = [x["vs_cand"] for x in allr]
    m = _exact_mean(vals)
    tavg = "-" if m is None else f"{m:+.1f}%"
    # 누적 일수: allr 와 같은 기준 — 실제 날짜 + vs_cand 유한한 항목이 1개 이상인 하루(followup_date)만
    ndays = sum(1 for rec in recs if isinstance(rec.get("results"), list)
                and any(isinstance(x, dict) and _finite(x.get("vs_cand")) for x in rec["results"]))
    ranked = allr
    if ranked:
        thi = max(ranked, key=lambda x: x["vs_cand"])
        tlo = min(ranked, key=lambda x: x["vs_cand"])
        thilo = (f"누적 최고 {_label(thi)} {thi['vs_cand']:+.1f}% | "
                 f"누적 최저 {_label(tlo)} {tlo['vs_cand']:+.1f}%")
    else:
        thilo = "-"
    print(f"누적: 성공 {ts} / 실패 {tf} / 보합 {tflat} | 누적 성공률 {_fmt_rate(_rate(ts, tf))} | "
          f"누적 평균 변동률 {tavg} (총 {len(allr)}건, {ndays}일) | {thilo}")
    sim = _simulate(recs)
    pnl = _final_balance(sim) - INITIAL_CAPITAL
    hn = sum(d["hypo_n"] for d in sim.values())
    print(_fmt_account("누적 가정투자(초기 자본 1억2천)", pnl, hn))

if __name__ == "__main__":
    main()
