"""swing_verification 테스트 — 임시 swing_state 픽스처만 사용. 실 swing_state.json / 로그는 건드리지 않는다.
Usage: python3 -m pytest tests_swing_verify -q"""
import hashlib, io, json, os, sys
import pytest

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
import swing_verification as SV

REAL = [os.path.join(BASE, f) for f in ("swing_state.json", "swing_verification_log.json")]


def _md5(p):
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    """기본 경로도 임시로 돌려 실 파일 접근을 막고, 테스트 전후 실 파일 md5 불변 확인."""
    before = {p: _md5(p) for p in REAL}
    monkeypatch.setattr(SV, "STATE", str(tmp_path / "default_state.json"))
    monkeypatch.setattr(SV, "LOG", str(tmp_path / "default_log.json"))
    yield
    assert {p: _md5(p) for p in REAL} == before


def pos(code, picked, entry, closed=None, reason=None, price=None, ret=None, name=None):
    p = {"code": code, "name": name or f"N{code}", "status": "closed" if closed else "open",
         "picked_date": picked, "entry_ref": entry, "tp": entry * 1.1, "sl": entry * 0.9, "tgt2": entry * 1.3}
    if closed:
        p.update(closed_date=closed, close_reason=reason, close_price=price, ret_pct=ret)
    return p


def write_state(tmp_path, positions):
    p = tmp_path / "swing_state.json"
    p.write_text(json.dumps({"positions": positions, "history": []}, ensure_ascii=False), encoding="utf-8")
    return str(p)


def by_code(trades):
    return {(t["code"], t["picked_date"]): t for t in trades}


# (1) 예산 조정
def test_budget_full_when_cash_enough():
    st = {"positions": [pos(f"00000{i}", "2026-10-26", 1000.0) for i in range(5)]}
    trades, s, _ = SV.simulate(st)
    assert all(t["budget"] == 10_000_000 for t in trades)
    assert s["cash"] == 0 and s["equity"] == 50_000_000


def test_budget_adjusted_cash_div_n_when_short():
    # 첫날 3종목 × 10M = 30M → 현금 20M. 다음 날 3종목: 20M//3 = 6,666,666 < 10M
    ps = [pos(f"A{i}", "2026-10-26", 1000.0) for i in range(3)]
    ps += [pos(f"B{i}", "2026-11-02", 1000.0) for i in range(3)]
    trades, s, _ = SV.simulate({"positions": ps})
    d = by_code(trades)
    assert all(d[(f"B{i}", "2026-11-02")]["budget"] == 6_666_666 for i in range(3))
    assert all(d[(f"B{i}", "2026-11-02")]["shares"] == 6666 for i in range(3))
    assert s["cash"] == 20_000_000 - 3 * 6_666_000


def test_budget_uses_cash_at_start_of_day_not_running():
    # 같은 날 예산은 그날 첫 매수 시점 현금 기준으로 고정 (매수 진행 중 줄어든 현금으로 재계산 안 함)
    ps = [pos(f"A{i}", "2026-10-26", 1000.0) for i in range(4)]          # 현금 10M 남음
    ps += [pos("B0", "2026-11-02", 3000.0), pos("B1", "2026-11-02", 7.0)]  # 10M//2 = 5M
    trades, _, _ = SV.simulate({"positions": ps})
    d = by_code(trades)
    assert d[("B0", "2026-11-02")]["budget"] == d[("B1", "2026-11-02")]["budget"] == 5_000_000


def test_single_pick_short_cash_uses_all_cash():
    ps = [pos(f"A{i}", "2026-10-26", 1000.0) for i in range(5)]
    ps.append(pos("C", "2026-10-26", 1000.0))   # 6종목: 50M//6 = 8,333,333
    trades, _, _ = SV.simulate({"positions": ps})
    assert {t["budget"] for t in trades} == {8_333_333}


# (2) 주수·투자금·손익
def test_shares_invested_pnl():
    st = {"positions": [pos("X", "2026-10-26", 82500.0, "2026-11-04", "손절", 70877.76944769654, -14.1),
                        pos("Y", "2026-10-26", 208500.0, "2026-11-11", "익절", 216000.0, 3.6)]}
    trades, s, _ = SV.simulate(st)
    x, y = trades
    assert x["shares"] == 121 and x["invested"] == 121 * 82500
    assert x["pnl"] == round(121 * 70877.76944769654 - 121 * 82500)
    assert isinstance(x["pnl"], int) and isinstance(x["proceeds"], int)
    assert x["proceeds"] == x["invested"] + x["pnl"]
    assert y["shares"] == 47 and y["invested"] == 47 * 208500
    assert y["pnl"] == 47 * (216000 - 208500)
    assert x["status"] == "손절" and y["status"] == "익절"
    assert s["realized_pnl"] == x["pnl"] + y["pnl"]
    assert s["tp_count"] == 1 and s["sl_count"] == 1 and s["tp_share"] == 50.0


# (3) 순서와 equity 일관성
def test_buy_before_close_same_day():
    # 4종목 보유(현금 10M) 상태에서 11-11 에 A0 청산 + B 2종목 신규 선정.
    # 매수가 먼저라 B 예산은 청산 회수 전 현금 10M//2 = 5M.
    ps = [pos(f"A{i}", "2026-10-26", 1000.0) for i in range(4)]
    ps[0] = pos("A0", "2026-10-26", 1000.0, "2026-11-11", "익절", 1100.0, 10.0)
    ps += [pos("B0", "2026-11-11", 1000.0), pos("B1", "2026-11-11", 1000.0)]
    trades, s, _ = SV.simulate({"positions": ps})
    d = by_code(trades)
    assert d[("B0", "2026-11-11")]["budget"] == 5_000_000
    assert d[("A0", "2026-10-26")]["cash_after_close"] == 0 + 11_000_000


def test_equity_consistency_and_cash_after_close():
    ps = [pos("A", "2026-10-26", 1234.5, "2026-11-04", "손절", 1100.123),
          pos("B", "2026-10-26", 999.0, "2026-11-11", "익절", 1050.7),
          pos("C", "2026-10-26", 50000.0),
          pos("D", "2026-11-09", 7777.0, "2026-11-11", "손절", 7000.0),
          pos("A", "2026-11-23", 1300.0)]   # 같은 코드 재선정 — picked_date 로 구분
    trades, s, evs = SV.simulate({"positions": ps})
    assert s["equity"] == SV.INITIAL_CAPITAL + s["realized_pnl"]
    assert s["equity"] == s["cash"] + s["open_invested"]
    assert s["open_count"] == 2 and s["closes"] == 3
    # 청산 이벤트는 날짜순, 각 시점 equity == initial + 누적실현
    assert [t["closed_date"] for t, _, _ in evs] == sorted(t["closed_date"] for t, _, _ in evs)
    for t, cum, eq in evs:
        assert eq == SV.INITIAL_CAPITAL + cum
    assert evs[-1][0]["cash_after_close"] == s["cash"] + sum(
        t["invested"] for t in trades if t["picked_date"] > "2026-11-11")


# (4) BASELINE / NEW_CLOSES / NO_NEW_CLOSES
def test_baseline_then_new_closes(tmp_path):
    log = str(tmp_path / "log.json")
    ps = [pos("A", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0, name="에이"),
          pos("B", "2026-10-26", 2000.0)]
    st = write_state(tmp_path, ps)
    out = SV.run(st, log)
    assert out[0] == "BASELINE 1" and out[-1].startswith("SUMMARY ") and len(out) == 2
    saved = json.load(open(log, encoding="utf-8"))
    assert saved["seen_closes"] == ["A|2026-10-26|2026-11-04|#0"]   # 키에 positions 인덱스 포함 (리뷰 3)
    assert saved["seen_closes"] == [SV.close_key(saved["trades"][0], 0)]   # 스크립트 close_key 형식이 기준
    assert set(saved) == {"initial_capital", "base_budget", "trades", "summary", "seen_closes"}

    out = SV.run(st, log)
    assert out[0] == "NO_NEW_CLOSES" and len(out) == 2

    ps[1] = pos("B", "2026-10-26", 2000.0, "2026-11-19", "익절", 2200.0, name="비")
    st = write_state(tmp_path, ps)
    buf = io.StringIO()
    out = SV.run(st, log, out=buf)
    assert out[0] == "NEW_CLOSES 1"
    assert out[1].startswith("NEW_CLOSE 비(B) 익절 2,200 +1,000,000 ")
    assert out[1].endswith(f"{50_000_000 - 1_000_000 + 1_000_000:,}")
    assert buf.getvalue().splitlines() == out
    s = json.load(open(log, encoding="utf-8"))["summary"]
    assert s["realized_pnl"] == 0 and s["equity"] == 50_000_000

    assert SV.run(st, log)[0] == "NO_NEW_CLOSES"


def test_corrupt_prev_log_aborts_without_overwrite(tmp_path):
    log = tmp_path / "log.json"
    log.write_text("{broken", encoding="utf-8")
    st = write_state(tmp_path, [pos("A", "2026-10-26", 1000.0)])
    with pytest.raises(SystemExit):
        SV.run(st, str(log))
    assert log.read_text(encoding="utf-8") == "{broken"


# (5) 원본 불변
def test_state_file_unchanged(tmp_path):
    st = write_state(tmp_path, [pos("A", "2026-10-26", 82500.0, "2026-11-04", "손절", 70877.76944769654),
                                pos("B", "2026-11-09", 1000.0)])
    before = _md5(st), os.stat(st).st_mtime_ns
    SV.run(st, str(tmp_path / "log.json"))
    SV.run(st, str(tmp_path / "log.json"))
    assert (_md5(st), os.stat(st).st_mtime_ns) == before
    assert sorted(os.listdir(tmp_path)) == ["log.json", "log.json.lock", "swing_state.json"]


# (6) Codex 리뷰 회귀 테스트
# 리뷰 1: 청산 여부는 원본 status, 표기 사유는 close_reason(익절/손절) 아니면 ret_pct 부호 → close_price vs entry_ref
def test_closed_with_odd_close_reason_still_closes():
    ps = [pos("A", "2026-10-26", 1000.0, "2026-11-04", "open", 900.0, -10.0),   # 사유 "open" → 손절(ret<0)
          pos("B", "2026-10-26", 1000.0, "2026-11-04", None, 1200.0, 20.0),     # 사유 없음 → 익절(ret>0)
          pos("C", "2026-10-26", 1000.0, "2026-11-04", "기타", 1100.0, None),    # ret 없음 → 가격 비교 익절
          pos("D", "2026-10-26", 1000.0, "2026-11-04", "", 1000.0, 0.0),        # 본전 → 손절
          pos("E", "2026-10-26", 1000.0, "2026-11-04", "손절", 1100.0, 10.0)]   # 익절/손절 값은 그대로 사용
    trades, s, evs = SV.simulate({"positions": ps})
    assert [t["status"] for t in trades] == ["손절", "익절", "익절", "손절", "손절"]
    assert s["closes"] == 5 and s["open_count"] == 0 and len(evs) == 5
    assert all(t["pnl"] is not None and t["closed_date"] == "2026-11-04" for t in trades)
    assert s["tp_count"] == 2 and s["sl_count"] == 3
    assert s["cash"] == s["equity"] == SV.INITIAL_CAPITAL + s["realized_pnl"]


def test_closed_with_odd_reason_reported_as_new_close(tmp_path):
    log = str(tmp_path / "log.json")
    ps = [pos("A", "2026-10-26", 1000.0)]
    SV.run(write_state(tmp_path, ps), log)
    ps[0] = pos("A", "2026-10-26", 1000.0, "2026-11-04", "open", 900.0, -10.0, name="에이")
    out = SV.run(write_state(tmp_path, ps), log)
    assert out[0] == "NEW_CLOSES 1" and out[1].startswith("NEW_CLOSE 에이(A) 손절 900 ")


# 리뷰 2: 입력 검증 — 종목·필드를 밝힌 ValueError, 로그는 쓰지 않음
@pytest.mark.parametrize("patch, field", [
    ({"closed_date": None}, "closed_date 없음"),
    ({"closed_date": "2026-10-20"}, "closed_date 2026-10-20 가 picked_date 2026-10-26 보다 빠름"),
    ({"closed_date": "2026/11/04"}, "closed_date 형식 오류"),
    ({"closed_date": "2026-11-4"}, "closed_date 형식 오류"),
    ({"closed_date": "2026-02-30"}, "closed_date 날짜 오류"),
    ({"picked_date": "20261026"}, "picked_date 형식 오류"),
    ({"picked_date": None}, "picked_date 없음"),
    ({"close_price": None}, "close_price 숫자 아님"),
])
def test_invalid_input_raises_clear_valueerror(tmp_path, patch, field):
    p = pos("041510", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0, name="에스엠")
    p.update(patch)
    ps = [pos("A", "2026-10-26", 1000.0), p]
    with pytest.raises(ValueError) as ei:
        SV.simulate({"positions": ps})
    assert "positions[1] 에스엠(041510)" in str(ei.value) and field in str(ei.value)
    log = tmp_path / "log.json"
    with pytest.raises(ValueError):
        SV.run(write_state(tmp_path, ps), str(log))
    assert not log.exists()


def test_open_position_without_closed_date_ok():
    p = pos("A", "2026-10-26", 1000.0)
    assert "closed_date" not in p
    SV.simulate({"positions": [p]})   # open 은 closed_date 불필요


def test_same_day_close_allowed():
    trades, s, _ = SV.simulate({"positions": [pos("A", "2026-10-26", 1000.0, "2026-10-26", "익절", 1100.0, 10.0)]})
    assert trades[0]["pnl"] == 1_000_000


# 리뷰 3: 같은 코드·선정일·청산일 2건 구분 + 구 형식 seen_closes 호환
def test_duplicate_records_distinct_keys(tmp_path):
    log = str(tmp_path / "log.json")
    dup = lambda: pos("A", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0, name="에이")
    ps = [dup(), pos("B", "2026-10-26", 1000.0)]
    SV.run(write_state(tmp_path, ps), log)
    ps.append(dup())   # 동일 (code, picked, closed) 레코드 추가
    out = SV.run(write_state(tmp_path, ps), log)
    assert out[0] == "NEW_CLOSES 1" and out[1].startswith("NEW_CLOSE 에이(A) 손절 ")
    assert json.load(open(log, encoding="utf-8"))["seen_closes"] == [
        "A|2026-10-26|2026-11-04|#0", "A|2026-10-26|2026-11-04|#2"]
    assert SV.run(write_state(tmp_path, ps), log)[0] == "NO_NEW_CLOSES"


def _legacy_log(tmp_path, keys):
    log = tmp_path / "log.json"
    log.write_text(json.dumps({"initial_capital": SV.INITIAL_CAPITAL, "base_budget": SV.BASE_BUDGET,
                               "trades": [], "summary": {}, "seen_closes": keys}), encoding="utf-8")
    return str(log)


def test_legacy_seen_keys_migrated_without_new_closes(tmp_path):
    ps = [pos("A", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0),
          pos("B", "2026-10-26", 1000.0),
          pos("C", "2026-10-26", 1000.0, "2026-11-11", "익절", 1100.0)]
    log = _legacy_log(tmp_path, ["A|2026-10-26|2026-11-04", "C|2026-10-26|2026-11-11",
                                 "Z|2026-01-01|2026-01-02"])   # 현재 청산과 안 맞는 구 키
    st = write_state(tmp_path, ps)
    assert SV.run(st, log)[0] == "NO_NEW_CLOSES"
    assert json.load(open(log, encoding="utf-8"))["seen_closes"] == [
        "A|2026-10-26|2026-11-04|#0", "C|2026-10-26|2026-11-11|#2", "Z|2026-01-01|2026-01-02"]
    assert SV.run(st, log)[0] == "NO_NEW_CLOSES"


def test_legacy_key_covers_only_first_duplicate(tmp_path):
    dup = lambda: pos("A", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0)
    log = _legacy_log(tmp_path, ["A|2026-10-26|2026-11-04"])
    out = SV.run(write_state(tmp_path, [dup(), dup()]), log)
    assert out[0] == "NEW_CLOSES 1"
    assert json.load(open(log, encoding="utf-8"))["seen_closes"] == [
        "A|2026-10-26|2026-11-04|#0", "A|2026-10-26|2026-11-04|#1"]


def test_legacy_key_not_new_when_close_missing(tmp_path):
    # 구 키만 있고 현재 청산이 아닌 경우(open) 는 NEW 아님, 구 키는 보존
    log = _legacy_log(tmp_path, ["A|2026-10-26|2026-11-04"])
    assert SV.run(write_state(tmp_path, [pos("A", "2026-10-26", 1000.0)]), log)[0] == "NO_NEW_CLOSES"
    assert json.load(open(log, encoding="utf-8"))["seen_closes"] == ["A|2026-10-26|2026-11-04"]


# 리뷰 4: 정확한 정수 나눗셈 + ROUND_HALF_UP
def test_shares_exact_division_no_float_error():
    # float 0.1 의 이진값은 0.1000000000000000055... 라 1 // 0.1 == 9.0 (1주 부족) → Decimal("0.1") 기준 10주
    assert 1 // 0.1 == 9.0
    trades, _, _ = SV.simulate({"positions": [pos("A", "2026-10-26", 0.1)]}, initial=1, base_budget=1)
    assert trades[0]["shares"] == 10 and trades[0]["invested"] == 1


def test_shares_exact_division_large_budget():
    # 10,000,000 // 0.1 은 float 로 99,999,999 — 정확한 값은 100,000,000
    assert 10_000_000 // 0.1 == 99_999_999.0
    trades, _, _ = SV.simulate({"positions": [pos("A", "2026-10-26", 0.1)]})
    assert trades[0]["shares"] == 100_000_000 and trades[0]["invested"] == 10_000_000


def test_won_round_half_up():
    assert round(2.5) == 2 and round(-2.5) == -2           # 은행가 반올림 (기존 동작)
    assert SV._won(2.5) == 3 and SV._won(3.5) == 4 and SV._won(0.5) == 1
    assert SV._won(-2.5) == -3                              # 0 에서 먼 쪽
    assert SV._won(2.4999) == 2 and SV._won(1234) == 1234
    assert isinstance(SV._won(2.5), int)


def test_pnl_half_won_rounds_up():
    # 1주 × (1000.5 - 1000) = +0.5원 → round() 는 0, ROUND_HALF_UP 은 1
    ps = [pos("A", "2026-10-26", 1000.0, "2026-11-04", "익절", 1000.5)]
    trades, s, _ = SV.simulate({"positions": ps}, initial=1000, base_budget=1000)
    assert trades[0]["shares"] == 1 and trades[0]["pnl"] == 1 and trades[0]["proceeds"] == 1001
    # 1주 × (999.5 - 1000) = -0.5원 → -1
    ps = [pos("A", "2026-10-26", 1000.0, "2026-11-04", "손절", 999.5)]
    trades, _, _ = SV.simulate({"positions": ps}, initial=1000, base_budget=1000)
    assert trades[0]["pnl"] == -1


# 리뷰 2-2: 손익은 반올림 전 원금액 차이로, 최종 손익만 ROUND_HALF_UP. pnl == proceeds − invested 유지
def test_pnl_from_unrounded_amounts():
    # 1주 entry 1000.3 → invested 1000. close 1000.6: 원 단위 투자금 기준이면 round(0.6)=+1 이지만 실제 차이는 0.3 → 0
    ps = [pos("A", "2026-10-26", 1000.3, "2026-11-04", "익절", 1000.6)]
    trades, s, _ = SV.simulate({"positions": ps}, initial=1001, base_budget=1001)
    t = trades[0]
    assert t["shares"] == 1 and t["invested"] == 1000 and t["pnl"] == 0 and t["proceeds"] == 1000
    assert s["cash"] == s["equity"] == 1001


def test_pnl_proceeds_invested_consistent_on_half_won():
    # entry 1000.5 → invested 1001 (half-up). close 1001.0: 실제 차이 +0.5 → pnl +1.
    # round(회수 1001.0)=1001 을 따로 쓰면 proceeds − invested = 0 ≠ pnl 이 되므로 proceeds = invested + pnl = 1002.
    ps = [pos("A", "2026-10-26", 1000.5, "2026-11-04", "익절", 1001.0)]
    trades, s, _ = SV.simulate({"positions": ps}, initial=1001, base_budget=1001)
    t = trades[0]
    assert (t["invested"], t["pnl"], t["proceeds"]) == (1001, 1, 1002)
    assert t["pnl"] == t["proceeds"] - t["invested"]
    assert s["cash"] == s["equity"] == 1002 == 1001 + s["realized_pnl"]


@pytest.mark.parametrize("entry, close", [
    (1000.3, 1000.6), (1000.5, 1001.0), (999.5, 999.0), (82500.0, 70877.76944769654),
    (22500.0, 20113.91787317163), (333.33, 366.67), (0.3, 0.7), (1234.5, 1100.123), (7.77, 7.25)])
def test_pnl_identity_fractional_prices(entry, close):
    from decimal import Decimal
    trades, s, evs = SV.simulate({"positions": [pos("A", "2026-10-26", entry, "2026-11-04", "익절", close),
                                                pos("B", "2026-10-26", 1000.0)]})
    t = trades[0]
    n, e, c = t["shares"], Decimal(repr(entry)), Decimal(repr(close))
    assert t["invested"] == SV._won(n * e)
    assert t["pnl"] == SV._won(n * c - n * e)
    assert t["pnl"] == t["proceeds"] - t["invested"]
    assert s["equity"] == SV.INITIAL_CAPITAL + s["realized_pnl"] == s["cash"] + s["open_invested"]
    assert evs[0][2] == SV.INITIAL_CAPITAL + evs[0][1]


# 리뷰 2-3: 가격(entry_ref, close_price, tp, sl) 은 유한한 양수 — 0·음수·NaN·Infinity 는 ValueError
_BAD = [0, 0.0, -1, -1000.0, float("nan"), float("inf"), float("-inf")]


@pytest.mark.parametrize("field", ["entry_ref", "close_price", "tp", "sl"])
@pytest.mark.parametrize("bad", _BAD, ids=repr)
def test_nonpositive_or_nonfinite_price_raises(tmp_path, field, bad):
    p = pos("041510", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0, name="에스엠")
    p[field] = bad
    ps = [pos("A", "2026-10-26", 1000.0), p]
    with pytest.raises(ValueError) as ei:
        SV.simulate({"positions": ps})
    assert f"positions[1] 에스엠(041510): {field} 유한한 양수 아님" in str(ei.value)
    log = tmp_path / "log.json"
    with pytest.raises(ValueError):
        SV.run(write_state(tmp_path, ps), str(log))   # JSON 의 NaN/Infinity 표기도 거부
    assert not log.exists()


@pytest.mark.parametrize("field", ["entry_ref", "tp", "sl"])
@pytest.mark.parametrize("bad", [0, -5.0, float("nan"), float("inf"), None, "1000"], ids=repr)
def test_open_position_price_validated(field, bad):
    p = pos("A", "2026-10-26", 1000.0, name="에이")
    p[field] = bad
    with pytest.raises(ValueError) as ei:
        SV.simulate({"positions": [p]})
    assert f"positions[0] 에이(A): {field} " in str(ei.value)


def test_close_price_ignored_for_open_position():
    p = pos("A", "2026-10-26", 1000.0)
    p["close_price"] = float("nan")   # open 은 close_price 미사용 — 검증 대상 아님 (기존 동작)
    SV.simulate({"positions": [p]})


# 리뷰 2-4: 구 키·새 키 혼재 — 새 키로 확인된 건이 구 키를 소비해 2건째 신규 청산이 누락되지 않음
def test_mixed_keys_second_duplicate_reported(tmp_path):
    dup = lambda: pos("A", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0, name="에이")
    log = _legacy_log(tmp_path, ["A|2026-10-26|2026-11-04", "A|2026-10-26|2026-11-04|#0"])
    st = write_state(tmp_path, [dup(), pos("B", "2026-10-26", 1000.0), dup()])
    out = SV.run(st, log)
    assert out[0] == "NEW_CLOSES 1" and out[1].startswith("NEW_CLOSE 에이(A) 손절 ")
    assert len([ln for ln in out if ln.startswith("NEW_CLOSE ")]) == 1
    assert json.load(open(log, encoding="utf-8"))["seen_closes"] == [
        "A|2026-10-26|2026-11-04|#0", "A|2026-10-26|2026-11-04|#2"]
    assert SV.run(st, log)[0] == "NO_NEW_CLOSES"


def test_match_seen_mixed_keys_unit():
    k0, k1, lk = "A|d1|d2|#0", "A|d1|d2|#1", "A|d1|d2"
    assert SV._match_seen([k0, k1], {lk, k0}) == ({k1}, {k0, k1})      # #0 이 새 키로 확인 → 구 키 소비, #1 NEW
    assert SV._match_seen([k0, k1], {lk, k1}) == (set(), {k0, k1})     # 구 키가 #0, 새 키가 #1 → NEW 없음
    assert SV._match_seen([k0, k1], {lk}) == ({k1}, {k0, k1})          # 기존 동작 유지
    assert SV._match_seen([k0], {lk, "Z|x|y"}) == (set(), {k0, "Z|x|y"})


# 리뷰 5: run() 기본 경로는 호출 시점의 모듈 상수
def test_run_default_paths_follow_module_constants(tmp_path):
    # isolate 픽스처가 SV.STATE / SV.LOG 를 tmp 로 monkeypatch 해 둔 상태
    with open(SV.STATE, "w", encoding="utf-8") as f:
        json.dump({"positions": [pos("A", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0)]}, f)
    assert SV.run()[0] == "BASELINE 1"
    assert os.path.exists(SV.LOG) and SV.LOG.startswith(str(tmp_path))
    assert SV.run()[0] == "NO_NEW_CLOSES"


def test_run_signature_defaults_none():
    import inspect
    sig = inspect.signature(SV.run)
    assert sig.parameters["state_path"].default is None and sig.parameters["log_path"].default is None


# 3라운드 리뷰 1: state 읽기·재구성이 잠금 안 — 잠금 대기 중 갱신된 state 가 반영됨
def test_state_read_inside_lock(tmp_path, monkeypatch):
    import fcntl, threading
    log = str(tmp_path / "log.json")
    st = write_state(tmp_path, [pos("A", "2026-10-26", 1000.0)])
    SV.run(st, log)                                     # BASELINE 0
    waiting = threading.Event()

    class Shim:   # run() 이 LOCK_EX 를 요청하는 시점을 알리는 fcntl 대역
        LOCK_EX, LOCK_UN = fcntl.LOCK_EX, fcntl.LOCK_UN
        @staticmethod
        def flock(fd, op):
            if op == fcntl.LOCK_EX:
                waiting.set()
            return fcntl.flock(fd, op)
    monkeypatch.setattr(SV, "fcntl", Shim)

    holder = os.open(log + ".lock", os.O_RDWR)
    fcntl.flock(holder, fcntl.LOCK_EX)                  # 다른 프로세스가 잠금 보유 중
    res = {}
    th = threading.Thread(target=lambda: res.setdefault("out", SV.run(st, log)))
    try:
        th.start()
        assert waiting.wait(5)
        # run() 이 잠금 대기 중일 때 state 갱신 (A 청산) — 잠금 전에 읽었다면 반영되지 않음
        write_state(tmp_path, [pos("A", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0, name="에이")])
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        os.close(holder)
    th.join(5)
    assert not th.is_alive()
    assert res["out"][0] == "NEW_CLOSES 1" and res["out"][1].startswith("NEW_CLOSE 에이(A) 손절 900 ")
    saved = json.load(open(log, encoding="utf-8"))
    assert saved["summary"]["closes"] == 1 and saved["trades"][0]["closed_date"] == "2026-11-04"


def test_invalid_state_releases_lock(tmp_path):
    import fcntl
    log = str(tmp_path / "log.json")
    bad = pos("A", "2026-10-26", 1000.0)
    bad["entry_ref"] = 0
    with pytest.raises(ValueError):
        SV.run(write_state(tmp_path, [bad]), log)
    fd = os.open(log + ".lock", os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)   # 예외 후에도 잠금이 풀려 있어야 함
    finally:
        os.close(fd)
    assert not os.path.exists(log)


# 3라운드 리뷰 2: JSON 실수는 parse_float=Decimal 로 파싱 — float 변환으로 자릿수 손실 없음
def _raw_state(tmp_path, entry_text, close_text=None):
    p = ('{"code": "A", "name": "에이", "picked_date": "2026-10-26", "entry_ref": %s, '
         '"tp": 1100.5, "sl": 900.5, "tgt2": 1300, "status": "%s"' % (entry_text, "closed" if close_text else "open"))
    if close_text:
        p += ', "closed_date": "2026-11-04", "close_reason": "손절", "close_price": %s, "ret_pct": -0.1' % close_text
    path = tmp_path / "raw_state.json"
    path.write_text('{"positions": [' + p + '}]}', encoding="utf-8")
    return str(path)


def test_json_float_precision_preserved_in_shares(tmp_path):
    # float 로는 1000.0 이 돼 10,000,000 // 1000.0 = 10000주 — JSON 표기 그대로면 10000주에 미달해 9999주
    assert float("1000.00000000000000001") == 1000.0
    log = str(tmp_path / "log.json")
    SV.run(_raw_state(tmp_path, "1000.00000000000000001"), log)
    t = json.load(open(log, encoding="utf-8"))["trades"][0]
    assert t["shares"] == 9999 and t["invested"] == 9_999_000


def test_json_float_precision_preserved_in_pnl(tmp_path):
    # 10000주 × (999.99995000000000001 − 1000) = −0.49999999999999990 → −0 원. float 로는 999.99995 → −0.5 → −1 원
    from decimal import Decimal
    assert float("999.99995000000000001") == 999.99995
    assert SV._won(10000 * Decimal(repr(999.99995)) - 10000 * 1000) == -1
    log = str(tmp_path / "log.json")
    SV.run(_raw_state(tmp_path, "1000", "999.99995000000000001"), log)
    t = json.load(open(log, encoding="utf-8"))["trades"][0]
    assert t["shares"] == 10000 and t["pnl"] == 0 and t["proceeds"] == 10_000_000


def test_json_int_fields_stay_int_and_log_format(tmp_path):
    log = str(tmp_path / "log.json")
    SV.run(_raw_state(tmp_path, "82500", "70877.76944769654"), log)
    t = json.load(open(log, encoding="utf-8"))["trades"][0]
    assert t["entry_ref"] == 82500 and type(t["entry_ref"]) is int and type(t["tgt2"]) is int
    assert t["tp"] == 1100.5 and t["close_price"] == 70877.76944769654   # 로그 숫자 표기는 기존과 동일
    assert t["pnl"] == round(121 * 70877.76944769654 - 121 * 82500)
    assert all(type(t[k]) is int for k in ("budget", "shares", "invested", "pnl", "proceeds", "cash_after_close"))


def test_decimal_inputs_simulate_same_as_float():
    from decimal import Decimal as D
    fl = [pos("A", "2026-10-26", 1234.5, "2026-11-04", "손절", 1100.123, -10.9),
          pos("B", "2026-10-26", 999.0, "2026-11-11", None, 1050.7, 5.2),
          pos("C", "2026-10-26", 7.77)]
    dec = [{k: D(repr(v)) if isinstance(v, float) else v for k, v in p.items()} for p in fl]
    tf, sf, ef = SV.simulate({"positions": fl})
    td, sd, ed = SV.simulate({"positions": dec})
    keys = ("budget", "shares", "invested", "pnl", "proceeds", "cash_after_close", "status")
    assert [[t[k] for k in keys] for t in td] == [[t[k] for k in keys] for t in tf]
    assert sd == sf and [e[1:] for e in ed] == [e[1:] for e in ef]


@pytest.mark.parametrize("bad", ["0", "-1.5", "NaN", "Infinity"])
def test_decimal_price_validated(bad):
    from decimal import Decimal
    p = pos("A", "2026-10-26", 1000.0, name="에이")
    p["entry_ref"] = Decimal(bad)
    with pytest.raises(ValueError) as ei:
        SV.simulate({"positions": [p]})
    assert "positions[0] 에이(A): entry_ref 유한한 양수 아님" in str(ei.value)


# 3라운드 리뷰 3: 0주 선정은 summary 집계·NEW_CLOSE 알림에서 제외, trades 에는 shares 0 으로 남김
def test_zero_share_excluded_from_summary():
    ps = [pos(f"A{i}", "2026-10-26", 1000.0) for i in range(4)]                      # 현금 10M
    ps.append(pos("X", "2026-10-27", 20_000_000.0, "2026-11-04", "익절", 22_000_000.0, 10.0))  # 기준가 > 예산
    ps.append(pos("A4", "2026-10-28", 1000.0))                                          # 현금 0
    ps += [pos("Z0", "2026-11-02", 1000.0),                                             # 현금 없음 → 0주 open
           pos("Z1", "2026-11-02", 1000.0, "2026-11-04", "익절", 1100.0, 10.0),          # 0주 익절
           pos("Z2", "2026-11-02", 1000.0, "2026-11-04", "손절", 900.0, -10.0)]          # 0주 손절
    ps[0] = pos("A0", "2026-10-26", 1000.0, "2026-11-11", "손절", 900.0, -10.0)          # 실제 청산 1건
    trades, s, evs = SV.simulate({"positions": ps})
    d = by_code(trades)
    zeros = [d[("Z0", "2026-11-02")], d[("Z1", "2026-11-02")], d[("Z2", "2026-11-02")], d[("X", "2026-10-27")]]
    assert all(t["shares"] == 0 and t["invested"] == 0 for t in zeros)
    assert [t["status"] for t in zeros] == ["open", "익절", "손절", "익절"]              # status 표기는 유지
    assert all(t["cash_after_close"] is None for t in zeros)
    assert [t["pnl"] for t in zeros[1:]] == [0, 0, 0]
    assert d[("A0", "2026-10-26")]["cash_after_close"] is not None
    assert len(trades) == len(ps)
    assert s["closes"] == 1 and s["tp_count"] == 0 and s["sl_count"] == 1 and s["tp_share"] == 0.0
    assert s["open_count"] == 4
    assert s["equity"] == s["cash"] + s["open_invested"] == SV.INITIAL_CAPITAL + s["realized_pnl"]


def test_zero_share_only_closes_tp_share_none():
    ps = [pos("X", "2026-10-26", 20_000_000.0, "2026-11-04", "익절", 22_000_000.0, 10.0)]
    _, s, _ = SV.simulate({"positions": ps})
    assert s["closes"] == s["tp_count"] == s["sl_count"] == s["open_count"] == 0 and s["tp_share"] is None
    assert s["realized_pnl"] == 0 and s["cash"] == s["equity"] == SV.INITIAL_CAPITAL


def test_zero_share_close_not_alerted(tmp_path):
    log = str(tmp_path / "log.json")
    ps = [pos("X", "2026-10-26", 20_000_000.0, name="엑스"), pos("B", "2026-10-26", 1000.0, name="비")]
    SV.run(write_state(tmp_path, ps), log)
    ps[0] = pos("X", "2026-10-26", 20_000_000.0, "2026-11-04", "익절", 22_000_000.0, 10.0, name="엑스")
    out = SV.run(write_state(tmp_path, ps), log)
    assert out[0] == "NO_NEW_CLOSES" and len(out) == 2                    # 0주 청산만 새로 생김 → 알림 없음
    assert "청산 0 (익절 0 / 손절 0)" in out[-1] and "보유 1종목" in out[-1]
    saved = json.load(open(log, encoding="utf-8"))
    assert saved["trades"][0]["shares"] == 0 and saved["trades"][0]["status"] == "익절"
    ps[1] = pos("B", "2026-10-26", 1000.0, "2026-11-11", "익절", 1100.0, 10.0, name="비")
    out = SV.run(write_state(tmp_path, ps), log)
    assert out[0] == "NEW_CLOSES 1" and out[1].startswith("NEW_CLOSE 비(B) 익절 1,100 ")
    assert not any("엑스" in ln for ln in out)
    assert SV.run(write_state(tmp_path, ps), log)[0] == "NO_NEW_CLOSES"


def test_zero_share_close_mixed_with_real_close_same_run(tmp_path):
    log = str(tmp_path / "log.json")
    ps = [pos("X", "2026-10-26", 20_000_000.0, name="엑스"), pos("B", "2026-10-26", 1000.0, name="비")]
    SV.run(write_state(tmp_path, ps), log)
    ps = [pos("X", "2026-10-26", 20_000_000.0, "2026-11-04", "익절", 22_000_000.0, 10.0, name="엑스"),
          pos("B", "2026-10-26", 1000.0, "2026-11-11", "손절", 900.0, -10.0, name="비")]
    out = SV.run(write_state(tmp_path, ps), log)
    assert out[0] == "NEW_CLOSES 1" and out[1].startswith("NEW_CLOSE 비(B) 손절 900 ")
    assert len([ln for ln in out if ln.startswith("NEW_CLOSE ")]) == 1


# 4라운드 리뷰 1: Decimal 연산 정밀도 60자리 — 기본 28자리 컨텍스트의 중간 반올림 없음
_LONG_CLOSE = "999.9999500000000000000000000001"   # 10000주 × 이 값 = 9999999.500000000000000000000001 (31자리)


def _long_close_state():
    from decimal import Decimal as D
    return {"positions": [{"code": "A", "name": "에이", "picked_date": "2026-10-26", "entry_ref": D("1000"),
                           "tp": D("1100"), "sl": D("900"), "status": "closed", "closed_date": "2026-11-04",
                           "close_reason": "손절", "close_price": D(_LONG_CLOSE), "ret_pct": D("-0.1")}]}


def test_decimal_precision_no_intermediate_rounding():
    from decimal import Decimal as D, getcontext, localcontext
    # 28자리면 곱이 9999999.5 로 반올림돼 pnl −0.5 → −1 원. 정확값은 −0.4999…9 → −0 원
    with localcontext() as c:
        c.prec = 28
        assert 10000 * D(_LONG_CLOSE) - 10000 * D(1000) == D("-0.5")
    prec_before = getcontext().prec
    trades, s, _ = SV.simulate(_long_close_state())
    assert trades[0]["shares"] == 10000 and trades[0]["pnl"] == 0 and trades[0]["proceeds"] == 10_000_000
    assert s["realized_pnl"] == 0 and s["equity"] == SV.INITIAL_CAPITAL
    assert getcontext().prec == prec_before                      # 호출자 컨텍스트는 건드리지 않음
    assert SV._sim_prec(_long_close_state(), SV.BASE_BUDGET) >= 60


def test_decimal_precision_in_fresh_thread_and_run(tmp_path):
    # 새 스레드는 기본(28자리) 컨텍스트로 시작 — 그래도 같은 결과여야 함
    import threading
    res = {}
    th = threading.Thread(target=lambda: res.setdefault("r", SV.simulate(_long_close_state())))
    th.start(); th.join(5)
    assert res["r"][0][0]["pnl"] == 0
    log = str(tmp_path / "log.json")
    out = SV.run(_raw_state(tmp_path, "1000", _LONG_CLOSE), log)   # JSON 원문 경로도 동일
    assert "실현손익 +0 " in out[-1]
    assert json.load(open(log, encoding="utf-8"))["trades"][0]["pnl"] == 0


# 4라운드 리뷰 2: BASELINE n 은 실제 거래(주수>0) 청산만 — SUMMARY 청산 건수와 같은 기준
def test_baseline_count_excludes_zero_share_closes(tmp_path):
    log = str(tmp_path / "log.json")
    ps = [pos("X", "2026-10-26", 20_000_000.0, "2026-11-04", "익절", 22_000_000.0, 10.0),   # 0주 청산
          pos("A", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0, -10.0),                  # 실제 청산
          pos("Y", "2026-10-27", 30_000_000.0, "2026-11-05", "손절", 27_000_000.0, -10.0)]     # 0주 청산
    st = write_state(tmp_path, ps)
    out = SV.run(st, log)
    assert out[0] == "BASELINE 1" and "청산 1 (익절 0 / 손절 1)" in out[-1]
    saved = json.load(open(log, encoding="utf-8"))
    assert saved["seen_closes"] == ["A|2026-10-26|2026-11-04|#1"]   # 0주 청산은 seen 에 기록하지 않음 (5라운드 1)
    assert SV.run(st, log)[0] == "NO_NEW_CLOSES"


def test_baseline_zero_when_only_zero_share_closes(tmp_path):
    ps = [pos("X", "2026-10-26", 20_000_000.0, "2026-11-04", "익절", 22_000_000.0, 10.0)]
    out = SV.run(write_state(tmp_path, ps), str(tmp_path / "log.json"))
    assert out[0] == "BASELINE 0" and "청산 0 " in out[-1]


# 4라운드 리뷰 3: positions 없음·null·리스트 아님 → 빈 계좌로 덮어쓰지 않고 ValueError
@pytest.mark.parametrize("text, msg", [
    ('{"history": []}', "positions 없음"),
    ('{"positions": null}', "리스트 아님"),
    ('{"positions": {}}', "리스트 아님"),
    ('{"positions": "x"}', "리스트 아님"),
    ('{"positions": 0}', "리스트 아님"),
    ('[]', "객체 아님"),
])
def test_bad_positions_raises_and_keeps_log(tmp_path, text, msg):
    log = str(tmp_path / "log.json")
    SV.run(write_state(tmp_path, [pos("A", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0, -10.0)]), log)
    before = _md5(log)
    bad = tmp_path / "bad_state.json"
    bad.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=msg):
        SV.run(str(bad), log)
    assert _md5(log) == before                                  # 기존 로그 보존


def test_empty_positions_list_still_ok(tmp_path):
    out = SV.run(write_state(tmp_path, []), str(tmp_path / "log.json"))
    assert out[0] == "BASELINE 0" and "평가잔고 50,000,000" in out[-1]


# 4라운드 리뷰 4: --state 와 --log 가 같은 파일이면 중단 (같은 경로·심볼릭 링크·하드 링크)
@pytest.mark.parametrize("kind", ["same", "relative", "symlink", "symlink_dir", "hardlink"])
def test_same_state_and_log_aborts(tmp_path, monkeypatch, kind):
    st = write_state(tmp_path, [pos("A", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0, -10.0)])
    before = _md5(st)
    if kind == "same":
        log = st
    elif kind == "relative":
        monkeypatch.chdir(tmp_path)
        log = os.path.join(".", "sub", "..", "swing_state.json")
        os.mkdir(tmp_path / "sub")
    elif kind == "symlink":
        log = str(tmp_path / "log.json")
        os.symlink(st, log)
    elif kind == "symlink_dir":
        os.symlink(tmp_path, tmp_path / "alias")
        log = str(tmp_path / "alias" / "swing_state.json")
    else:
        log = str(tmp_path / "log.json")
        os.link(st, log)
        assert os.path.realpath(log) != os.path.realpath(st)    # realpath 로는 못 잡는 경우
    with pytest.raises(SystemExit, match="같은 파일"):
        SV.run(st, log)
    assert _md5(st) == before
    assert not os.path.exists(log + ".lock")                    # 잠금 파일 생성 전에 중단


def test_same_file_check_cli(tmp_path):
    import subprocess
    st = write_state(tmp_path, [pos("A", "2026-10-26", 1000.0)])
    before = _md5(st)
    r = subprocess.run([sys.executable, os.path.join(BASE, "swing_verification.py"), "--state", st, "--log", st],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "같은 파일" in r.stderr and r.stdout == ""
    assert _md5(st) == before


def test_distinct_files_not_blocked(tmp_path):
    st = write_state(tmp_path, [pos("A", "2026-10-26", 1000.0)])
    log = str(tmp_path / "log.json")
    assert SV.run(st, log)[0] == "BASELINE 0"                   # log 없음 (samefile 생략) → 정상
    assert SV.run(st, log)[0] == "NO_NEW_CLOSES"                # 둘 다 있음 (samefile False) → 정상


# 5라운드 리뷰 1: 0주 청산은 seen_closes 에 기록하지 않음 — 재구성으로 실제 주수가 생기면 그때 NEW_CLOSE
def _cash_short_state(a0_closed):
    """10-26 에 5종목으로 현금 소진 → 10-27 선정 X 는 0주 (A0 가 10-26 에 청산되면 현금이 생겨 실제 거래)."""
    ps = [pos(f"A{i}", "2026-10-26", 1000.0, name=f"에이{i}") for i in range(5)]
    if a0_closed:
        ps[0] = pos("A0", "2026-10-26", 1000.0, "2026-10-26", "손절", 900.0, -10.0, name="에이0")
    ps.append(pos("X", "2026-10-27", 1000.0, "2026-11-04", "익절", 1100.0, 10.0, name="엑스"))
    return ps


def test_zero_share_close_not_in_seen_then_alerted_when_real(tmp_path):
    log = str(tmp_path / "log.json")
    ps = _cash_short_state(False)
    assert SV.run(write_state(tmp_path, ps), log)[0] == "BASELINE 0"
    assert json.load(open(log, encoding="utf-8"))["seen_closes"] == []        # baseline: 0주 청산 미기록
    assert SV.run(write_state(tmp_path, ps), log)[0] == "NO_NEW_CLOSES"
    assert json.load(open(log, encoding="utf-8"))["seen_closes"] == []        # 이후 실행도 미기록
    out = SV.run(write_state(tmp_path, _cash_short_state(True)), log)         # 재구성으로 X 가 9000주
    assert out[0] == "NEW_CLOSES 2"
    assert out[1].startswith("NEW_CLOSE 에이0(A0) 손절 900 ")
    assert out[2].startswith("NEW_CLOSE 엑스(X) 익절 1,100 +900,000 ")
    saved = json.load(open(log, encoding="utf-8"))
    assert saved["trades"][5]["shares"] == 9000
    assert saved["seen_closes"] == ["A0|2026-10-26|2026-10-26|#0", "X|2026-10-27|2026-11-04|#5"]
    assert SV.run(write_state(tmp_path, _cash_short_state(True)), log)[0] == "NO_NEW_CLOSES"


def test_zero_share_key_in_prev_seen_dropped_and_alerted_later(tmp_path):
    # 이전 방식으로 0주 청산 키가 seen 에 남은 로그 → 0주인 동안 제거되고, 실제 거래가 되면 알림
    log = str(tmp_path / "log.json")
    ps = [pos("X", "2026-10-26", 20_000_000.0, "2026-11-04", "익절", 22_000_000.0, 10.0, name="엑스")]
    SV.run(write_state(tmp_path, ps), log)
    d = json.load(open(log, encoding="utf-8"))
    d["seen_closes"] = ["X|2026-10-26|2026-11-04|#0", "OLD|2026-01-01|2026-01-02|#0"]
    open(log, "w", encoding="utf-8").write(json.dumps(d, ensure_ascii=False))
    assert SV.run(write_state(tmp_path, ps), log)[0] == "NO_NEW_CLOSES"
    assert json.load(open(log, encoding="utf-8"))["seen_closes"] == ["OLD|2026-01-01|2026-01-02|#0"]
    ps[0] = pos("X", "2026-10-26", 2_000_000.0, "2026-11-04", "익절", 2_200_000.0, 10.0, name="엑스")  # 5주
    out = SV.run(write_state(tmp_path, ps), log)
    assert out[0] == "NEW_CLOSES 1" and out[1].startswith("NEW_CLOSE 엑스(X) 익절 2,200,000 +1,000,000 ")


# 5라운드 리뷰 2: Decimal 정밀도는 입력 자릿수로 동적 결정 (최소 60), 전역 컨텍스트 불변
_LONGER_CLOSE = "999.99995" + "0" * 70 + "1"    # 10000주 × 이 값 = 83자리 — 60자리로는 9999999.5 로 반올림


def _state_with(entry, close=None):
    from decimal import Decimal as D
    p = {"code": "A", "name": "에이", "picked_date": "2026-10-26", "entry_ref": D(entry),
         "tp": D("1100"), "sl": D("900"), "status": "open"}
    if close is not None:
        p.update(status="closed", closed_date="2026-11-04", close_reason="손절", close_price=D(close),
                 ret_pct=D("-0.1"))
    return {"positions": [p]}


def test_dynamic_precision_beyond_60_digits():
    from decimal import Decimal as D, getcontext, localcontext
    with localcontext() as c:
        c.prec = 60                                                     # 고정 60자리였다면 −0.5 → −1 원
        assert 10000 * D(_LONGER_CLOSE) - 10000 * D(1000) == D("-0.5")
    prec_before = getcontext().prec
    st = _state_with("1000", _LONGER_CLOSE)
    assert SV._sim_prec(st, SV.BASE_BUDGET) > 60
    trades, s, _ = SV.simulate(st)
    assert trades[0]["shares"] == 10000 and trades[0]["pnl"] == 0 and trades[0]["proceeds"] == 10_000_000
    assert s["realized_pnl"] == 0 and getcontext().prec == prec_before


def test_dynamic_precision_huge_share_count():
    # 기준가 3e-70 → 주수 3.3e76 (77자리). 60자리면 예산 // 기준가 가 DivisionImpossible
    from decimal import Decimal as D, InvalidOperation, getcontext, localcontext
    entry = "0." + "0" * 69 + "3"
    with localcontext() as c:
        c.prec = 60
        with pytest.raises(InvalidOperation):
            D(10_000_000) // D(entry)
    prec_before = getcontext().prec
    trades, s, _ = SV.simulate(_state_with(entry, "0." + "0" * 69 + "4"))
    t = trades[0]
    assert t["shares"] == int("3" * 77) and t["invested"] == 10_000_000
    assert t["pnl"] == 3_333_333 and s["realized_pnl"] == 3_333_333   # 주수 × 1e-70 = 3.33…
    assert getcontext().prec == prec_before


def test_dynamic_precision_minimum_60_for_normal_prices():
    from decimal import Decimal as D
    st = {"positions": [pos("A", "2026-10-26", 82500.0, "2026-11-04", "손절", 70877.76944769654, -14.1)]}
    assert SV._sim_prec(st, SV.BASE_BUDGET) == 60
    assert SV._sim_prec({"positions": None}, SV.BASE_BUDGET) == 60                     # 형식 오류는 건너뜀
    assert SV._sim_prec({"positions": [{"entry_ref": "x"}, 3]}, SV.BASE_BUDGET) == 60
    # 정수부 7 + 소수부 75 + 예산 8 + 기준가 소수부 0 + 여유 10
    assert SV._sim_prec(_state_with("1000000", "1." + "1" * 75), SV.BASE_BUDGET) == 100


def test_won_beyond_60_integer_digits():
    from decimal import Decimal as D
    assert SV._won(D("1" * 80 + ".5")) == int("1" * 79 + "2")


# 5라운드 리뷰 3: 로그 직렬화 — float 로 정확히 되읽히는 Decimal 만 float, 아니면 문자열
def test_json_default_float_only_when_roundtrips():
    from decimal import Decimal as D
    for text in ("216000.0", "70877.76944769654", "-10.6", "0.1", "1100.5", "82500"):
        v = SV._json_default(D(text))
        assert type(v) is float and D(repr(v)) == D(text)
    for text in ("1000.00000000000000001", _LONG_CLOSE, "1E+400", "1e-400"):
        assert SV._json_default(D(text)) == str(D(text))
    with pytest.raises(TypeError):
        SV._json_default(object())


def test_log_prices_self_consistent(tmp_path):
    from decimal import Decimal as D
    log = str(tmp_path / "log.json")
    SV.run(_raw_state(tmp_path, "1000.00000000000000001", _LONG_CLOSE), log)
    text = open(log, encoding="utf-8").read()
    t = json.loads(text)["trades"][0]
    assert t["entry_ref"] == "1000.00000000000000001" and t["close_price"] == _LONG_CLOSE   # 문자열로 보존
    assert t["tp"] == 1100.5 and type(t["tp"]) is float                                    # 정확한 값은 숫자 유지
    assert t["shares"] == 9999 and t["pnl"] == SV._won(9999 * D(_LONG_CLOSE) - 9999 * D(t["entry_ref"]))
    assert '"tp": 1100.5,' in text and '"ret_pct": -0.1,' in text
    log2 = str(tmp_path / "log2.json")
    SV.run(_raw_state(tmp_path, "82500", "70877.76944769654"), log2)
    assert '"close_price": 70877.76944769654,' in open(log2, encoding="utf-8").read()     # 기존 표기 그대로


# 6라운드 리뷰 1: 실현손익이 float 범위를 넘어도 누적수익률 계산이 OverflowError 없이 — Decimal 계산, 직렬화 규칙대로 저장
def test_realized_return_pct_huge_pnl_no_overflow(tmp_path):
    from decimal import Decimal as D
    log = str(tmp_path / "log.json")
    out = SV.run(_raw_state(tmp_path, "1000", "1e400"), log)          # 10000주 × (1e400 − 1000)
    pnl = 10000 * 10 ** 400 - 10000 * 1000
    assert pnl * 100 % 50_000_000 == 0                                # 몫이 정확한 정수 2e398 − 20
    with open(log, encoding="utf-8") as f:
        s = json.load(f)["summary"]
    assert s["realized_pnl"] == pnl
    assert s["realized_return_pct"] == f"{2 * 10 ** 398 - 20}.00"     # float 범위 밖 → 문자열 (반올림 오차 없음)
    assert out[0] == "BASELINE 1" and f"누적수익률 +{D(s['realized_return_pct']):.2f}% " in out[-1]
    assert SV.run(_raw_state(tmp_path, "1000", "1e400"), log)[0] == "NO_NEW_CLOSES"   # 이전 로그 재읽기도 정상


def test_realized_return_pct_float_when_exact_and_half_up():
    from decimal import Decimal as D
    st = lambda close: {"positions": [pos("A", "2026-10-26", 1000.0, "2026-11-04", "손절", close, -1.0)]}
    _, s, _ = SV.simulate(st(432.6533))                     # 10000주: −5,673,467 → −11.346934 %
    assert s["realized_return_pct"] == -11.35 and type(s["realized_return_pct"]) is float
    _, s, _ = SV.simulate(st(1545.75))                      # +5,457,500 → 10.915 % 정확히 반 — ROUND_HALF_UP
    assert s["realized_return_pct"] == 10.92 and round(5_457_500 / 50_000_000 * 100, 2) == 10.91   # float 은 10.91
    _, s, _ = SV.simulate(st(454.25))                       # −5,457,500 → −10.915 % → 0 에서 먼 쪽
    assert s["realized_return_pct"] == -10.92
    _, s, _ = SV.simulate(st(999.9999))                     # −1원 → −0.000002 % → −0.0 (기존과 같은 값·표기)
    assert repr(s["realized_return_pct"]) == "-0.0"
    assert SV._num(D("1E+400")) == "1E+400" and SV._num(D("-11.35")) == -11.35


def test_pct_ignores_global_context():
    import decimal
    from decimal import Decimal as D
    with decimal.localcontext(decimal.Context(prec=3)):
        assert SV._pct(10 ** 80 + 1, 50_000_000, 2) == D(2 * 10 ** 74) + D("0.00")   # 2e-6 × (1e80+1) → 0.000002 버림
        assert SV._pct(-5_673_467, 50_000_000, 2) == D("-11.35")


# 6라운드 리뷰 2: positions 원소가 객체가 아니면 AttributeError 가 아니라 인덱스를 밝힌 ValueError, 로그 보존
@pytest.mark.parametrize("bad", ["null", "0", "1.5", '"x"', "[]", "true"])
def test_non_dict_position_raises_valueerror_with_index(tmp_path, bad):
    log = str(tmp_path / "log.json")
    good = json.dumps(pos("A", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0, -10.0), ensure_ascii=False)
    SV.run(write_state(tmp_path, [json.loads(good)]), log)
    before = _md5(log)
    p = tmp_path / "bad_state.json"
    p.write_text('{"positions": [%s, %s]}' % (good, bad), encoding="utf-8")
    with pytest.raises(ValueError, match=r"^positions\[1\] 형식 오류 \(객체 아님\)"):
        SV.run(str(p), log)
    assert _md5(log) == before


def test_non_dict_position_simulate_and_cli(tmp_path):
    import subprocess
    with pytest.raises(ValueError, match=r"positions\[0\] 형식 오류 \(객체 아님\): None"):
        SV.simulate({"positions": [None]})
    p = tmp_path / "s.json"
    p.write_text('{"positions": [null]}', encoding="utf-8")
    r = subprocess.run([sys.executable, os.path.join(BASE, "swing_verification.py"), "--state", str(p),
                        "--log", str(tmp_path / "l.json")], capture_output=True, text=True)
    assert r.returncode != 0 and "ValueError: positions[0] 형식 오류" in r.stderr and "AttributeError" not in r.stderr


# 7라운드 리뷰 1: 큰 정수 가격(float 범위 밖) 은 OverflowError 없이 검증 — int 는 항상 유한, 부호만 검사
_HUGE = 10 ** 400


@pytest.mark.parametrize("field", ["entry_ref", "close_price", "tp", "sl"])
def test_huge_int_price_no_overflow(tmp_path, field):
    p = pos("041510", "2026-10-26", 1000, "2026-11-04", "손절", 900, name="에스엠")
    p[field] = _HUGE
    SV.simulate({"positions": [p]})                                   # 양의 큰 정수는 유효
    log = str(tmp_path / "log.json")
    SV.run(write_state(tmp_path, [p]), log)                           # JSON 정수 표기로 읽어도 동일
    assert os.path.exists(log)
    p[field] = -_HUGE
    with pytest.raises(ValueError) as ei:
        SV.simulate({"positions": [p]})
    assert f"positions[0] 에스엠(041510): {field} 유한한 양수 아님" in str(ei.value)
    before = _md5(log)
    with pytest.raises(ValueError):
        SV.run(write_state(tmp_path, [p]), log)
    assert _md5(log) == before


def test_check_num_type_specific_finiteness():
    from decimal import Decimal as D
    ok = lambda v: SV._check_num({"x": v}, 0, "x")
    assert ok(_HUGE) == _HUGE and ok(D("1E+400")) == D("1E+400") and ok(1.5) == 1.5
    for bad in (-_HUGE, 0, float("nan"), float("inf"), D("NaN"), D("sNaN"), D("-Infinity"), D("Infinity"), D(0)):
        with pytest.raises(ValueError, match="유한한 양수 아님"):
            ok(bad)


# 7라운드 리뷰 2: status 가 "open"/"closed" 가 아니면 보유로 간주하지 않고 종목을 밝힌 ValueError, 로그 보존
_BAD_STATUS = [None, "Closed", "CLOSED", "Open", "closd", "close", "", " closed", 1, True]


@pytest.mark.parametrize("bad", _BAD_STATUS + ["<missing>"], ids=repr)
def test_invalid_status_raises_valueerror(tmp_path, bad):
    p = pos("041510", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0, -10.0, name="에스엠")
    if bad == "<missing>":
        del p["status"]
        shown = "None"
    else:
        p["status"] = bad
        shown = repr(bad)
    ps = [pos("A", "2026-10-26", 1000.0), p]
    with pytest.raises(ValueError) as ei:
        SV.simulate({"positions": ps})
    assert str(ei.value) == f"positions[1] 에스엠(041510): status 오류 ('open'/'closed' 아님): {shown}"
    log = str(tmp_path / "log.json")
    SV.run(write_state(tmp_path, ps[:1]), log)
    before = _md5(log)
    with pytest.raises(ValueError, match=r"positions\[1\] 에스엠\(041510\): status 오류"):
        SV.run(write_state(tmp_path, ps), log)
    assert _md5(log) == before


def test_valid_status_values_unchanged():
    ps = [pos("A", "2026-10-26", 1000.0), pos("B", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0, -10.0)]
    trades, s, _ = SV.simulate({"positions": ps})
    assert [t["status"] for t in trades] == ["open", "손절"] and s["open_count"] == 1 and s["closes"] == 1


# 8라운드 리뷰 1: Decimal 지수 범위 — 정밀도뿐 아니라 Emax/Emin 도 입력 지수로 넓혀 극단 가격에서 Overflow 없음
_EXTREME = [("1000", "1e1000000"),             # 손익 ≈ 1e1000005 > 기본 Emax
            ("1e-1000000", "2e-1000000")]      # 주수 = 1e1000007, 주수 × 가격 은 정상 크기


def test_sim_context_default_exponent_range_for_normal_prices(monkeypatch):
    from decimal import Context, getcontext
    seen = {}
    real = SV._simulate
    monkeypatch.setattr(SV, "_simulate", lambda *a: (seen.setdefault("ctx", getcontext().copy()), real(*a))[1])
    st = {"positions": [pos("A", "2026-10-26", 82500.0, "2026-11-04", "손절", 70877.76944769654, -14.1)]}
    SV.simulate(st)
    d = Context()
    assert (seen["ctx"].prec, seen["ctx"].Emax, seen["ctx"].Emin) == (60, d.Emax, d.Emin)   # 일반 가격은 기본 범위 유지
    assert SV._ctx(60).Emax == d.Emax and SV._ctx(60, 5).Emin == d.Emin


@pytest.mark.parametrize("entry,close", _EXTREME)
def test_sim_context_wide_exponent_exact(entry, close):
    from decimal import Decimal as D, Overflow, localcontext
    st = _state_with(entry, close)
    prec, emax = SV._sim_prec(st, SV.BASE_BUDGET), SV._sim_emax(st, SV.BASE_BUDGET)
    assert emax > 2_000_000
    e, c = D(entry), D(close)
    calc = lambda: (lambda sh: sh * c - sh * e)(D(SV.BASE_BUDGET) // e)
    with localcontext(SV._ctx(prec)):                     # 정밀도만 늘린 기존 방식: 기본 Emax/Emin 에서 Overflow
        with pytest.raises(Overflow):
            calc()
    with localcontext(SV._ctx(prec, emax)) as ctx:
        diff = calc()
        # 10000주 × (1e1000000 − 1000) / 1e1000007주 × (2e-1000000 − 1e-1000000) = 1e7
        exact = 10000 * c - 10000 * D(1000) if entry == "1000" else D(10_000_000)
        assert diff == exact and not ctx.flags[Overflow]


def test_pct_extreme_exponent_no_overflow():
    from decimal import Decimal as D
    assert SV._pct(D("1e1000000"), 50_000_000, 2) == D("2e999994")    # 1e1000000 × 100 / 5e7
    assert SV._pct(D("1e-1000000"), 50_000_000, 2) == D("0.00")


@pytest.mark.skipif(not os.environ.get("SV_SLOW"), reason="백만 자리 int↔Decimal 변환 ~1분 — SV_SLOW=1 로 실행")
def test_simulate_extreme_exponent_end_to_end():
    trades, s, _ = SV.simulate(_state_with(*_EXTREME[0]))
    assert trades[0]["shares"] == 10000 and s["realized_pnl"] == 10000 * 10 ** 1000000 - 10000 * 1000


# 8라운드 리뷰 2: 로그·state 경로는 realpath 로 정규화 — 심볼릭 링크로 실행해도 실제 파일 교체·잠금 공유
@pytest.fixture(params=["file_link", "dir_link"])
def linked_log(tmp_path, request):
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    real = real_dir / "log.json"
    if request.param == "file_link":
        link = tmp_path / "link_log.json"
        os.symlink(real, link)                     # 아직 없는 대상을 가리키는 링크 (첫 실행 BASELINE)
    else:
        os.symlink(real_dir, tmp_path / "link_dir")
        link = tmp_path / "link_dir" / "log.json"
    return str(real), str(link)


def test_symlink_log_replaces_real_file(tmp_path, linked_log):
    real, link = linked_log
    st = write_state(tmp_path, [pos("A", "2026-10-26", 1000.0)])
    assert SV.run(st, link)[0] == "BASELINE 0"
    assert os.path.isfile(real) and os.path.exists(real + ".lock")
    assert not os.path.exists(link + ".lock") or os.path.samefile(link + ".lock", real + ".lock")
    assert os.path.islink(link) or os.path.islink(os.path.dirname(link))   # 링크 자체가 일반 파일로 바뀌지 않음
    st = write_state(tmp_path, [pos("A", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0, name="에이")])
    out = SV.run(st, link)
    assert out[0] == "NEW_CLOSES 1"
    assert json.load(open(real, encoding="utf-8"))["summary"]["closes"] == 1
    assert SV.run(st, real)[0] == "NO_NEW_CLOSES"   # 실제 경로·링크 경로가 같은 로그를 본다
    assert [f for f in os.listdir(os.path.dirname(real)) if ".tmp" in f] == []


def test_symlink_log_shares_lock_with_real_path(tmp_path, linked_log):
    import fcntl, threading
    real, link = linked_log
    st = write_state(tmp_path, [pos("A", "2026-10-26", 1000.0)])
    holder = os.open(real + ".lock", os.O_RDWR | os.O_CREAT)
    fcntl.flock(holder, fcntl.LOCK_EX)              # 실제 경로로 잠금 보유 중
    res = {}
    th = threading.Thread(target=lambda: res.setdefault("out", SV.run(st, link)))
    try:
        th.start()
        th.join(0.5)
        assert th.is_alive() and not os.path.exists(real)   # 링크 경로 실행도 같은 잠금에서 대기
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        os.close(holder)
    th.join(5)
    assert not th.is_alive() and res["out"][0] == "BASELINE 0" and os.path.isfile(real)


def test_symlink_state_reads_real_file(tmp_path):
    st = write_state(tmp_path, [pos("A", "2026-10-26", 1000.0, "2026-11-04", "손절", 900.0)])
    link = tmp_path / "state_link.json"
    os.symlink(st, link)
    log = str(tmp_path / "log.json")
    assert SV.run(str(link), log)[0] == "BASELINE 1"
    assert os.path.islink(link)
    log_link = tmp_path / "log_link.json"
    os.symlink(st, log_link)                        # 로그 링크가 state 를 가리키면 여전히 중단
    with pytest.raises(SystemExit):
        SV.run(str(link), str(log_link))
