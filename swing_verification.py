#!/usr/bin/env python3
"""스윙 가정투자 검증 — swing_state.json(읽기 전용)으로 초기 자본 50,000,000원 계좌를 결정적으로 재구성.

규칙 (close_followup.py hypo 계열, 비용 제외):
- 종목당 예산 10,000,000원. 주수 = int(예산 // entry_ref), 투자금 = 주수 × entry_ref, 잔액은 현금.
- 같은 날짜 신규 선정 n종목: 그날 매수 시작 시점 현금 cash // n 이 기본 예산보다 작을 때만 그 값을 예산으로.
- 이벤트: 날짜 오름차순, 같은 날짜는 매수(장전 선정) → 청산(장중), 같은 종류는 positions 순서.
- 청산: pnl = round(주수 × close_price − 주수 × entry_ref) — 반올림 전 원금액 차이로 계산하고 최종 손익만 반올림.
  proceeds = 투자금(원 단위) + pnl (원 단위 정수) — 로그의 pnl == proceeds − invested 가 항상 성립.
- 금액 계산은 Decimal(가격의 JSON 표기 그대로) 로 하고, 원 단위 반올림은 ROUND_HALF_UP (0.5 는 0 에서 먼 쪽).
  swing_state.json 은 parse_float=Decimal 로 읽어 파싱 단계부터 자릿수를 보존한다 (정수는 int 그대로).
  Decimal 연산은 입력 가격 자릿수로 정한 정밀도(최소 60자리) 컨텍스트에서 수행 — 기본 28자리나 고정 자릿수면
  긴 가격 표기 × 주수의 곱셈·뺄셈 중간값이 반올림된다. 로그에는 float 로 정확히 되읽히는 값만 숫자, 그 외는 문자열.
- 주수 0 인 선정(현금 없음·기준가 > 예산)은 실제 거래가 아니므로 trades 에는 남기되 summary 집계·BASELINE 건수·
  NEW_CLOSE 알림에서 뺀다. seen_closes 에도 기록하지 않아, 재구성으로 실제 주수가 생기면 그때 NEW_CLOSE 로 알린다.
- state 의 positions 가 없거나 null·리스트가 아니면 ValueError (빈 계좌로 덮어쓰지 않음).
  원소가 객체(dict)가 아니면 그 인덱스를 밝힌 ValueError.
- 누적수익률(realized_return_pct)은 Decimal 로 계산해 소수 2자리 ROUND_HALF_UP — 실현손익이 float 범위를
  넘어도 OverflowError 없이, 로그 직렬화와 같은 규칙(float 로 정확히 되읽히면 float, 아니면 문자열)으로 저장.
- --state 와 --log 가 같은 파일(같은 경로·심볼릭 링크·하드 링크)이면 실행 중단.
- 두 경로는 시작 시 os.path.realpath 로 정규화 — 심볼릭 링크로 실행해도 잠금(.lock)·원자적 교체가 실제 로그 파일 기준.
- Decimal 지수 범위(Emax/Emin)도 입력 가격 지수로 넓힌다 (최소 기본 ±999999) — 1e1000000 같은 극단 지수에서 Overflow 없음.

출력: swing_verification_log.json 전면 재구성 (원자적 쓰기, .lock flock — state 읽기부터 로그 쓰기까지 잠금 안에서).
stdout: 첫 실행 "BASELINE n" / 새 청산 "NEW_CLOSES n" + "NEW_CLOSE ..." 줄들 / 없으면 "NO_NEW_CLOSES",
마지막에 항상 "SUMMARY ..." 한 줄.
Usage: python3 swing_verification.py [--state PATH] [--log PATH]"""
import sys, os, re, json, math, fcntl, argparse
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP, Context, localcontext, MAX_EMAX

BASE = os.path.dirname(os.path.abspath(__file__))
STATE = os.path.join(BASE, "swing_state.json")
LOG = os.path.join(BASE, "swing_verification_log.json")
INITIAL_CAPITAL = 50_000_000
BASE_BUDGET = 10_000_000
# 금액 연산용 Decimal 정밀도 하한·여유분. 기본 28자리는 긴 JSON 가격 표기 × 주수에서 중간 반올림이 생긴다.
# 실제 정밀도는 입력 자릿수로 정하고(_sim_prec), 전역 getcontext() 는 바꾸지 않고 localcontext 로 적용한다.
_MIN_PREC = 60
_PREC_SLACK = 10
# 지수 범위 하한 — 기본 컨텍스트 Emax(999999)/Emin(−999999) 는 유지하고, 입력 지수가 크면 넓힌다 (_ctx).
_MIN_EMAX = Context().Emax


def _ctx(prec, max_exp=0, **kw):
    """정밀도 prec, 지수 범위 ±max(max_exp, 기본 Emax) 인 Context — 1e1000000 같은 극단 지수에서 decimal.Overflow 방지."""
    emax = min(max(_MIN_EMAX, max_exp), MAX_EMAX)
    return Context(prec=prec, Emax=emax, Emin=-emax, **kw)


def _dec(x):
    """숫자 → Decimal. float 는 repr(최단 표기 = JSON 에 적힌 값) 기준으로 변환해 이진 오차를 들이지 않는다."""
    return x if isinstance(x, Decimal) else Decimal(repr(x)) if isinstance(x, float) else Decimal(x)


def _won(x):
    """원 단위 정수. round() 의 은행가 반올림(2.5→2) 대신 ROUND_HALF_UP (2.5→3, -2.5→-3)."""
    d = _dec(x)
    # 정수부 자릿수 + 1(올림 자리올림) 이상이면 quantize 가 정밀도 초과로 실패하지 않는다 (지수 범위도 같이)
    ctx = _ctx(max(_MIN_PREC, d.adjusted() + 2), abs(d.adjusted()) + _PREC_SLACK)
    return int(d.quantize(Decimal(1), rounding=ROUND_HALF_UP, context=ctx))


def close_key(t, idx):
    """청산 식별 키. 같은 코드·선정일·청산일 레코드가 여럿일 수 있어 positions 내 순서 idx 를 붙인다.
    swing_portfolio 는 positions 에 append 만 하므로 idx 는 레코드별로 고정된다."""
    return f"{t['code']}|{t['picked_date']}|{t['closed_date']}|#{idx}"


def _legacy_key(key):
    """새 형식 키 → 구 형식(code|picked|closed) 키. 구 형식 키는 그대로."""
    return key.rsplit("|#", 1)[0]


def _is_legacy(key):
    return "|#" not in key


_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _check_date(p, i, field):
    """YYYY-MM-DD 문자열 검증 (이벤트 정렬이 문자열 비교라 형식이 정확해야 함)."""
    v = p.get(field)
    who = f"positions[{i}] {p.get('name')}({p.get('code')})"
    if v is None:
        raise ValueError(f"{who}: {field} 없음")
    if not isinstance(v, str) or not _DATE_RE.fullmatch(v):
        raise ValueError(f"{who}: {field} 형식 오류 (YYYY-MM-DD 아님): {v!r}")
    try:
        datetime.strptime(v, "%Y-%m-%d")
    except ValueError:
        raise ValueError(f"{who}: {field} 날짜 오류: {v!r}") from None
    return v


def _check_num(p, i, field):
    """유한한 양수 가격 검증 (0·음수·NaN·Infinity 거부). Decimal(JSON 파싱값) 도 숫자로 받는다."""
    v = p.get(field)
    who = f"positions[{i}] {p.get('name')}({p.get('code')})"
    if isinstance(v, bool) or not isinstance(v, (int, float, Decimal)):
        raise ValueError(f"{who}: {field} 숫자 아님: {v!r}")
    # 유한성은 타입별로: int 는 항상 유한 (math.isfinite 는 float 범위 밖 정수 10**400 등에서 OverflowError)
    if isinstance(v, Decimal):
        finite = v.is_finite()
    elif isinstance(v, float):
        finite = math.isfinite(v)
    else:
        finite = True
    if not finite or v <= 0:
        raise ValueError(f"{who}: {field} 유한한 양수 아님: {v!r}")
    return v


def _validate(positions):
    """simulate 전 입력 검증 — 문제 있으면 종목·필드를 밝힌 ValueError (None 연산으로 죽지 않도록)."""
    for i, p in enumerate(positions):
        if not isinstance(p, dict):
            raise ValueError(f"positions[{i}] 형식 오류 (객체 아님): {p!r:.80}")
        if not p.get("code"):
            raise ValueError(f"positions[{i}]: code 없음")
        status = p.get("status")
        if status not in ("open", "closed"):   # 누락·대소문자·오타를 보유로 간주하지 않고 중단
            raise ValueError(f"positions[{i}] {p.get('name')}({p['code']}): status 오류 "
                             f"('open'/'closed' 아님): {status!r}")
        picked = _check_date(p, i, "picked_date")
        for field in ("entry_ref", "tp", "sl"):
            _check_num(p, i, field)
        if p.get("status") == "closed":
            closed = _check_date(p, i, "closed_date")
            if closed < picked:
                raise ValueError(f"positions[{i}] {p.get('name')}({p['code']}): closed_date {closed} 가 "
                                 f"picked_date {picked} 보다 빠름")
            _check_num(p, i, "close_price")


def _close_label(p):
    """청산 표기 사유. 청산 여부는 원본 status 로 이미 정해졌고 여기서는 표기만 정한다.
    - close_reason 이 "익절"/"손절" 이면 그대로 (swing_portfolio 가 TP/SL 터치로 기록한 값).
    - 그 외(None·"open"·기타 값)면 실제 결과로 판단: ret_pct 부호, ret_pct 가 없거나 0 이면 close_price vs entry_ref.
      > 0 이면 익절, 그 외(손실·본전)는 손절 — 비용을 빼면 본전 청산도 손실이라 보수적으로 손절 쪽에 둔다."""
    r = p.get("close_reason")
    if r in ("익절", "손절"):
        return r
    ret = p.get("ret_pct")
    if isinstance(ret, (int, float, Decimal)) and not isinstance(ret, bool) and ret != 0:
        sign = ret
    else:
        sign = _dec(p["close_price"]) - _dec(p["entry_ref"])
    return "익절" if sign > 0 else "손절"


def _sim_prices(state):
    """simulate 정밀도·지수 범위 산정용: positions 의 유한한 0 아닌 가격(entry_ref·close_price) → (필드, Decimal).
    검증 전에 불리므로 형식이 틀린 값은 건너뛴다 (오류 보고는 _validate 몫)."""
    positions = state.get("positions") if isinstance(state, dict) else None
    for p in positions if isinstance(positions, list) else ():
        if not isinstance(p, dict):
            continue
        for field in ("entry_ref", "close_price"):
            v = p.get(field)
            if isinstance(v, bool) or not isinstance(v, (int, float, Decimal)):
                continue
            d = _dec(v)
            if d.is_finite() and d:
                yield field, d


def _sim_prec(state, base_budget):
    """simulate 의 Decimal 정밀도: 가격(entry_ref·close_price) 고정소수 자릿수(정수부 최대 + 소수부 최대)
    + 주수 자릿수 + 여유분, 최소 _MIN_PREC. 주수 ≤ 예산 / 기준가 라 주수 자릿수 ≤ 예산 정수부 + 기준가 소수부.
    이 크기면 예산 // 기준가, 주수 × 가격, 두 곱의 차가 반올림 없이 정확하다.
    검증 전에 불리므로 형식이 틀린 값은 건너뛴다 (오류 보고는 _validate 몫)."""
    int_w = frac_w = entry_frac = 0
    for field, d in _sim_prices(state):
        w = max(1, d.adjusted() + 1), max(0, -d.as_tuple().exponent)
        int_w, frac_w = max(int_w, w[0]), max(frac_w, w[1])
        if field == "entry_ref":
            entry_frac = max(entry_frac, w[1])
    return max(_MIN_PREC, int_w + frac_w + _budget_width(base_budget) + entry_frac + _PREC_SLACK)


def _budget_width(base_budget):
    """예산 정수부 자릿수 (형식이 틀리거나 0 이면 1)."""
    if isinstance(base_budget, bool) or not isinstance(base_budget, (int, float, Decimal)):
        return 1
    d = _dec(base_budget)
    return max(1, d.adjusted() + 1) if d.is_finite() and d else 1


def _sim_emax(state, base_budget):
    """simulate 의 Decimal 지수 범위(±): 가격 지수 절댓값 최대 A(adjusted·exponent 중 큰 쪽), 예산 자릿수 B 일 때
    주수 ≤ 10^(B+A), 주수 × 가격 ≤ 10^(B+2A), 결과 지수 ≥ −A 이므로 2A + B + 여유분. 최소 기본 Emax 는 _ctx 가 유지."""
    a = 0
    for _, d in _sim_prices(state):
        a = max(a, abs(d.adjusted()), abs(d.as_tuple().exponent))
    return 2 * a + _budget_width(base_budget) + _PREC_SLACK


def simulate(state, initial=INITIAL_CAPITAL, base_budget=BASE_BUDGET):
    """state(dict) → (trades, summary, close_events). close_events 는 청산 발생 순서대로
    (trade, 누적실현손익, 청산 직후 equity). 입력 오류는 ValueError. Decimal 연산은 _sim_prec 정밀도·_sim_emax 지수 범위로."""
    with localcontext(_ctx(_sim_prec(state, base_budget), _sim_emax(state, base_budget))):
        return _simulate(state, initial, base_budget)


def _simulate(state, initial, base_budget):
    if not isinstance(state, dict):
        raise ValueError(f"state 형식 오류 (객체 아님): {type(state).__name__}")
    if "positions" not in state:
        raise ValueError("state 에 positions 없음 — 빈 계좌로 간주하지 않고 중단")
    positions = state["positions"]
    if not isinstance(positions, list):
        raise ValueError(f"state.positions 형식 오류 (리스트 아님): {positions!r:.80} — 빈 계좌로 간주하지 않고 중단")
    _validate(positions)
    trades = []
    is_closed = []   # 청산 여부는 원본 status 로만 판단 (close_reason 값과 무관)
    for p in positions:
        closed = p.get("status") == "closed"
        is_closed.append(closed)
        trades.append({
            "code": p["code"], "name": p.get("name"), "picked_date": p["picked_date"],
            "entry_ref": p["entry_ref"], "tp": p.get("tp"), "sl": p.get("sl"), "tgt2": p.get("tgt2"),
            "budget": None, "shares": None, "invested": None,
            "status": _close_label(p) if closed else "open",
            "closed_date": p.get("closed_date") if closed else None,
            "close_price": p.get("close_price") if closed else None,
            "ret_pct": p.get("ret_pct") if closed else None,
            "proceeds": None, "pnl": None, "cash_after_close": None,
        })

    # (날짜, 종류 0=매수 1=청산, positions 순서)
    events = [(t["picked_date"], 0, i) for i, t in enumerate(trades)]
    events += [(t["closed_date"], 1, i) for i, t in enumerate(trades) if is_closed[i]]
    events.sort()

    cash, realized, open_inv = initial, 0, 0
    close_events = []
    buy_budget = {}   # 날짜 → 그날 예산 (그날 첫 매수 시점 현금으로 확정)
    n_new = {}
    for t in trades:
        n_new[t["picked_date"]] = n_new.get(t["picked_date"], 0) + 1

    for date, kind, i in events:
        t = trades[i]
        if kind == 0:
            if date not in buy_budget:
                adj = cash // n_new[date]
                buy_budget[date] = adj if adj < base_budget else base_budget
            budget = buy_budget[date]
            # float // 는 이진 오차로 1주 적게 나올 수 있어 (예: 0.3 표기가 0.30000000000000004) Decimal 정수 나눗셈
            shares = int(_dec(budget) // _dec(t["entry_ref"])) if t["entry_ref"] > 0 else 0
            invested = _won(shares * _dec(t["entry_ref"]))
            t.update(budget=budget, shares=shares, invested=invested)
            cash -= invested
            open_inv += invested
        else:
            # 손익은 반올림 전 원금액 차이로 계산 (원 단위 투자금 기준이면 소수 가격에서 1원 오차)
            pnl = _won(t["shares"] * _dec(t["close_price"]) - t["shares"] * _dec(t["entry_ref"]))
            proceeds = t["invested"] + pnl
            cash += proceeds
            open_inv -= t["invested"]
            realized += pnl
            # 0주 선정은 실제 거래가 아니므로 청산 직후 현금도 기록하지 않음
            t.update(proceeds=proceeds, pnl=pnl, cash_after_close=cash if t["shares"] else None)
            close_events.append((t, realized, cash + open_inv))

    # 0주 선정(현금 없음·기준가 > 예산)은 실제 가정투자 거래가 아니므로 집계에서 제외 (trades 에는 남김)
    closes = [t for i, t in enumerate(trades) if is_closed[i] and t["shares"]]
    opens = [t for i, t in enumerate(trades) if not is_closed[i] and t["shares"]]
    tp = sum(1 for t in closes if t["status"] == "익절")
    sl = sum(1 for t in closes if t["status"] == "손절")
    open_invested = sum(t["invested"] for t in opens)
    summary = {
        "realized_pnl": realized,
        "realized_return_pct": _num(_pct(realized, initial, 2)),
        "closes": len(closes), "tp_count": tp, "sl_count": sl,
        "tp_share": round(tp / len(closes) * 100, 1) if closes else None,
        "cash": cash, "open_count": len(opens), "open_invested": open_invested,
        "equity": cash + open_invested,
    }
    return trades, summary, close_events


def _load_prev(path):
    """이전 로그 (없으면 None). 읽기/파싱 실패는 예외 — baseline 으로 오인하지 않도록."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if not isinstance(d.get("seen_closes"), list):
        raise ValueError("seen_closes 없음")
    return d


def _num(d):
    """Decimal → float 로 쓰면 같은 값으로 되읽히는 경우만 float, 아니면 문자열 (float 범위 밖은 inf 가 되어 문자열)."""
    f = float(d)
    return f if Decimal(repr(f)) == d else str(d)


def _pct(num, den, places):
    """num / den × 100 을 소수 places 자리 ROUND_HALF_UP 한 Decimal. float 나눗셈은 큰 정수에서 OverflowError 라
    Decimal 로, 몫의 정수부 자릿수 + places + 여유분 이상의 정밀도로 계산한다 (전역 컨텍스트 무관)."""
    n, d = _dec(num), _dec(den)
    adj = (n.adjusted() if n else 0) - (d.adjusted() if d else 0)
    big = max(abs(n.adjusted()), abs(d.adjusted())) if n and d else 0
    ctx = _ctx(max(_MIN_PREC, adj + 4 + places + _PREC_SLACK), big + places + _PREC_SLACK, rounding=ROUND_HALF_UP)
    return ctx.divide(ctx.multiply(n, 100), d).quantize(Decimal(1).scaleb(-places), context=ctx)


def _json_default(x):
    """로그 저장용: Decimal(JSON 파싱값) → float 로 쓰면 같은 값으로 되읽히는 경우만 float (기존 표기 유지),
    아니면 문자열 — 로그 숫자가 재구성에 쓴 값과 달라지지 않도록. 되읽기 기준은 _dec·parse_float=Decimal 과
    같은 repr(최단 표기): Decimal(float(x)) 이진 전개값 비교는 70877.76944769654 같은 일반 소수도 문자열로 바꾼다."""
    if isinstance(x, Decimal):
        return _num(x)
    raise TypeError(f"JSON 직렬화 불가: {type(x).__name__}")


def _fmt(x):
    return f"{x:,}"


def _fmt_s(x):
    return f"{x:+,}"


def _match_seen(keys, prev_seen):
    """keys: 현재 청산 키 (positions 순서). prev_seen: 이전 seen_closes → (새 키 집합, 저장할 seen 집합).
    구 형식 키(code|picked|closed, #idx 없음) 호환 — 마이그레이션 단계·baseline 재시작 없이 처리:
    구 키 하나는 같은 (code, picked, closed) 를 가진 현재 청산 중 positions 순서상 첫 번째 1건을 '본 것'으로 덮는다.
    그 첫 번째 건이 이미 새 키로 확인돼 있어도 구 키는 그 건에 소비된다 (다음 건으로 넘어가 2건째를 가리지 않도록).
    구 형식에선 중복 레코드가 키 하나로 뭉개져 2건째는 애초에 알림된 적이 없으므로, 2건째부터는 NEW 로 알린다.
    덮인 구 키는 새 형식 키로 바뀌어 저장되고, 현재 청산과 안 맞는 구 키는 정보 손실 없이 그대로 보존한다."""
    seen_new = {k for k in prev_seen if not _is_legacy(k)}
    legacy = {k for k in prev_seen if _is_legacy(k)}
    used, new = set(), set()
    for k in keys:
        lk = _legacy_key(k)
        first = lk in legacy and lk not in used
        if first:
            used.add(lk)
        if k in seen_new or first:
            continue
        new.add(k)
    return new, seen_new | set(keys) | (legacy - used)


def _check_distinct(state_path, log_path):
    """state 와 log 가 같은 파일이면 중단 — 로그 쓰기가 state 를 덮어쓰지 않도록.
    realpath 비교(같은 경로·심볼릭 링크, 아직 없는 파일 포함) + 둘 다 있으면 samefile(하드 링크)."""
    same = os.path.realpath(state_path) == os.path.realpath(log_path)
    if not same and os.path.exists(state_path) and os.path.exists(log_path):
        same = os.path.samefile(state_path, log_path)
    if same:
        raise SystemExit(f"ERROR: --state 와 --log 가 같은 파일을 가리킴 — 실행 중단: {state_path} / {log_path}")


def run(state_path=None, log_path=None, initial=INITIAL_CAPITAL, base_budget=BASE_BUDGET, out=None):
    """재구성·저장 후 출력 줄 리스트 반환 (out 이 있으면 거기에 print). 실패 시 SystemExit, 입력 오류는 ValueError.
    state 와 log 가 같은 파일이면 잠금·읽기 전에 SystemExit.
    경로 기본값은 호출 시점의 모듈 상수 STATE/LOG (정의 시점 고정 아님 — 테스트에서 monkeypatch 가능).
    state 읽기·검증·재구성·로그 읽기/쓰기 전 과정을 잠금 안에서 수행 — 늦게 끝난 프로세스가 오래된 state 로
    만든 결과로 최신 로그를 덮어쓰지 않도록."""
    state_path = STATE if state_path is None else state_path
    log_path = LOG if log_path is None else log_path
    _check_distinct(state_path, log_path)
    # 심볼릭 링크 경로로 실행해도 잠금 파일·os.replace 대상이 실제 파일 기준이 되도록 (링크 자체를 교체하지 않고 잠금 공유)
    state_path, log_path = os.path.realpath(state_path), os.path.realpath(log_path)
    lock_fd = os.open(log_path + ".lock", os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        with open(state_path, encoding="utf-8") as f:
            state = json.load(f, parse_float=Decimal)   # float 변환 전 JSON 표기 그대로 보존
        trades, summary, close_events = simulate(state, initial, base_budget)
        try:
            prev = _load_prev(log_path)
        except Exception as e:
            raise SystemExit(f"ERROR: 기존 {os.path.basename(log_path)} 읽기 실패 — 저장 중단 (기존 파일 보존): {e}")

        idx = {id(t): i for i, t in enumerate(trades)}          # trade → positions 인덱스
        key_of = lambda t: close_key(t, idx[id(t)])
        cur_keys = [key_of(t) for t in trades if t["proceeds"] is not None]   # 청산분, positions 순서
        # 0주 청산은 실제 거래가 아니므로 seen 에 기록하지 않음 — 재구성으로 주수가 생기면 그때 NEW_CLOSE
        zero_keys = {key_of(t) for t in trades if t["proceeds"] is not None and not t["shares"]}
        lines = []
        if prev is None:
            seen = set(cur_keys) - zero_keys
            lines.append(f"BASELINE {summary['closes']}")   # 실제 거래(주수>0) 청산만 — SUMMARY 청산 건수와 같은 기준
        else:
            new_keys, seen = _match_seen(cur_keys, set(prev["seen_closes"]))
            seen -= zero_keys   # 이전 로그에 남은 0주 청산 키도 제거 (구 키 대응은 _match_seen 그대로)
            # 청산 발생 순서. 0주 선정은 실제 거래가 아니므로 알림 제외
            new = [ev for ev in close_events if key_of(ev[0]) in new_keys and ev[0]["shares"]]
            if new:
                lines.append(f"NEW_CLOSES {len(new)}")
                for t, cum, eq in new:
                    lines.append(f"NEW_CLOSE {t['name']}({t['code']}) {t['status']} {_fmt(_won(t['close_price']))} "
                                 f"{_fmt_s(t['pnl'])} {_fmt_s(cum)} {_fmt(eq)}")
            else:
                lines.append("NO_NEW_CLOSES")

        log = {"initial_capital": initial, "base_budget": base_budget, "trades": trades,
               "summary": summary, "seen_closes": sorted(seen)}
        tmp = log_path + ".tmp" + str(os.getpid())
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(log, f, ensure_ascii=False, indent=1, allow_nan=False, default=_json_default)
            os.replace(tmp, log_path)
        except Exception:
            try: os.remove(tmp)
            except OSError: pass
            raise
    finally:
        try: fcntl.flock(lock_fd, fcntl.LOCK_UN)
        except OSError: pass
        os.close(lock_fd)

    s = summary
    lines.append(f"SUMMARY 실현손익 {_fmt_s(s['realized_pnl'])} 누적수익률 {_dec(s['realized_return_pct']):+.2f}% "
                 f"청산 {s['closes']} (익절 {s['tp_count']} / 손절 {s['sl_count']}) 현금 {_fmt(s['cash'])} "
                 f"보유 {s['open_count']}종목 투자원금 {_fmt(s['open_invested'])} 평가잔고 {_fmt(s['equity'])}")
    if out is not None:
        for ln in lines:
            print(ln, file=out)
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--state", default=None, help="기본: swing_state.json")
    ap.add_argument("--log", default=None, help="기본: swing_verification_log.json")
    a = ap.parse_args()
    run(a.state, a.log, out=sys.stdout)


if __name__ == "__main__":
    main()
