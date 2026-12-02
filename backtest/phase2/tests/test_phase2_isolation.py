"""Phase 2 단독 변형 테스트: 각 변형이 룰 1개만 활성화하는지 (사이징·레짐·손절·부분청산 교차 확인),
W2 CAUTION 스캔 진입 0, W3 비정상 손절거리 건너뜀, 확장 청산 경로 = 기준선 청산 경로."""
import math
import unittest
import numpy as np
import pandas as pd
from _p2common import universe
import data as D
import simulate as SIM
import rules as RL
import run_phase2 as P2

N_PRE = 70                       # 2024-01-01(월) 부터 70 영업일 → idx70 = 월요일 (스캔일 D)
SLOT = SIM.INITIAL_CAPITAL * SIM.SLOT_FRACTION
BUY = 100 * (1 + SIM.SLIP_BUY)


def flat(n, px=100.0, rng=1.0):
    idx = pd.bdate_range("2024-01-01", periods=n, name="dt")
    return pd.DataFrame({"o": px, "h": px + rng, "l": px - rng, "c": px, "v": 1.0}, index=idx)


def index_df(trend, n):
    """trend='up' → 종가 > MA20·MA60 (ON) / 'down' → 종가 < MA60 (CAUTION)."""
    c = np.linspace(100, 200, n) if trend == "up" else np.linspace(200, 100, n)
    idx = pd.bdate_range("2024-01-01", periods=n, name="dt")
    return pd.DataFrame({"o": c, "h": c, "l": c, "c": c, "v": 1.0}, index=idx)


def sig(code, **kw):
    # atr14=0.5 → V1 손절캡이면 stop 이 99 로 올라가 저가 99 에 손절됨 (구조적 95 면 안 걸림) — 손절캡 활성 여부 판별용
    return {"code": code, "score": 1, "setup": ["돌파"], "tags": [], "price": 100.0, "stop": 95.0,
            "tgt1": 110.0, "tgt2": 120.0, "atr14": 0.5, **kw}


def run_fake(rules, sigs, paths=None, trend="up", n=N_PRE + 30):
    """sigs: 스캔일(idx N_PRE) 신호 목록 (순위순). paths: {code: df} 로 특정 종목 봉 교체."""
    codes = [s["code"] for s in sigs] + ["ZZZ"]
    uni = {c: (c, (paths or {}).get(c, flat(n))) for c in codes}
    idx = {"KOSPI": index_df(trend, n), "KOSDAQ": index_df(trend, n)}
    cal = SIM.trading_calendar(uni)
    D_ = cal[N_PRE]
    t_sig = dict(SIM.week_first_days(cal))[D_]
    orig = SIM.scan_asof

    def fake_scan(universe_data, t, exclude=()):
        return [dict(s) for s in sigs if s["code"] not in exclude] if t == t_sig else []
    SIM.scan_asof = fake_scan
    try:
        eq, tr, scans = SIM.run(uni, rules=rules, index_data=idx)
    finally:
        SIM.scan_asof = orig
    return eq, tr, [s for s in scans if s["scan_day"] == str(D_.date())][0], D_


def slot_shares(px=BUY, budget=SLOT):
    return math.floor(budget / (px * (1 + SIM.BUY_FEE)))


FIVE = [sig(c) for c in ("A", "B", "C", "D", "E")]


class TestSingleRuleDefinitions(unittest.TestCase):
    def test_each_variant_one_rule_group(self):
        groups = {k: P2.active_groups(r) for k, _, r in P2.VARIANTS}
        self.assertEqual(groups, {"w0": [], "w1": ["regime"], "w2": ["regime"], "w3": ["risk"], "w4": ["partial"]})
        for k, _, r in P2.VARIANTS[1:]:
            self.assertEqual(P2.assert_single_rule(r), groups[k][0])

    def test_no_phase1_other_rules(self):
        for _, _, r in P2.VARIANTS[1:]:
            for bad in ("stop_cap", "max_hold", "weekly_cb", "mdd_cb", "trailing"):
                self.assertNotIn(bad, r)
        self.assertNotIn("risk_frac", P2.W1); self.assertNotIn("partial", P2.W3); self.assertNotIn("regime", P2.W4)

    def test_assert_rejects_combo_and_unknown(self):
        with self.assertRaises(AssertionError): P2.assert_single_rule({"regime": True, "partial": True})
        with self.assertRaises(AssertionError): P2.assert_single_rule({"regime": True, "stop_cap": True})
        with self.assertRaises(AssertionError): P2.assert_single_rule({"foo": True})

    def test_fixed_params(self):
        self.assertEqual(RL.REGIME_CAP, {"ON": None, "REDUCED": 3, "CAUTION": 2})
        self.assertEqual(RL.REGIME_CAP_HARDOFF, {"ON": None, "REDUCED": 3, "CAUTION": 0})
        self.assertEqual(P2.W3["risk_frac"], 0.007)
        self.assertIs(P2.W2["regime_cap"], RL.REGIME_CAP_HARDOFF)


class TestW1RegimeOnly(unittest.TestCase):
    def test_caution_caps_2_slot_sizing_structural_stop_full_exit(self):
        a = flat(N_PRE + 30); a.iloc[N_PRE + 1, a.columns.get_loc("h")] = 111.0     # A: D+1 고가 ≥ tgt1
        eq, tr, rec, D_ = run_fake(P2.W1, FIVE, {"A": a}, trend="down")
        self.assertEqual(rec["regime"], "CAUTION"); self.assertEqual(rec["cap"], 2)
        self.assertEqual([p["code"] for p in rec["picks"]], ["A", "B"])
        self.assertTrue((tr["shares"] == slot_shares()).all())                      # 슬롯 20% 고정
        self.assertTrue(tr["risk_frac"].isna().all())
        self.assertTrue((tr["stop"] == 95.0).all() and (tr["stop_final"] == 95.0).all())   # 구조적 손절 (손절캡이면 99 → 저가 99 손절)
        ta = tr.set_index("code").loc["A"]
        self.assertEqual(ta["reason"], "목표"); self.assertFalse(ta["partial"])     # 절반 익절 없음 → 전량
        self.assertEqual(ta["final_shares"], ta["shares"])
        self.assertEqual(tr.set_index("code").loc["B", "reason"], "시간청산")
        self.assertEqual(tr.set_index("code").loc["B", "hold_days"], SIM.MAX_HOLD)

    def test_on_all_slots(self):
        _, tr, rec, _ = run_fake(P2.W1, FIVE, trend="up")
        self.assertEqual(rec["regime"], "ON"); self.assertEqual(len(rec["picks"]), 5)


class TestW2HardOff(unittest.TestCase):
    def test_caution_scan_zero_entries(self):
        eq, tr, rec, _ = run_fake(P2.W2, FIVE, trend="down")
        self.assertEqual(rec["regime"], "CAUTION"); self.assertEqual(rec["cap"], 0)
        self.assertEqual(rec["picks"], []); self.assertEqual(len(tr), 0)
        self.assertEqual(eq["equity"].iloc[-1], SIM.INITIAL_CAPITAL)

    def test_on_same_as_w1(self):
        r1 = run_fake(P2.W1, FIVE, trend="up"); r2 = run_fake(P2.W2, FIVE, trend="up")
        pd.testing.assert_frame_equal(r1[1], r2[1])


class TestW3RiskOnly(unittest.TestCase):
    def test_no_regime_limit_risk_sizing_structural_full_exit(self):
        a = flat(N_PRE + 30); a.iloc[N_PRE + 1, a.columns.get_loc("h")] = 111.0
        eq, tr, rec, _ = run_fake(P2.W3, FIVE, {"A": a}, trend="down")              # 지수 CAUTION 이어도
        self.assertNotIn("regime", rec); self.assertEqual(rec["cap"], 5); self.assertEqual(len(rec["picks"]), 5)
        self.assertTrue(tr["regime"].isna().all())
        # 리스크 사이징: 평가액 1천만 × 0.7% / ((100.1 − 95)/100.1) = 1,373,941 → 슬롯(2백만) 미만
        amt = SIM.INITIAL_CAPITAL * RL.RISK_FRAC / ((BUY - 95.0) / BUY)
        self.assertLess(amt, SLOT)
        first = tr.set_index("code").loc["A"]
        self.assertEqual(first["shares"], slot_shares(budget=amt))
        self.assertTrue((tr["stop"] == 95.0).all() and (tr["stop_final"] == 95.0).all())
        self.assertEqual(first["reason"], "목표"); self.assertFalse(first["partial"])

    def test_bad_stop_reason(self):
        self.assertIsNone(RL.bad_stop_reason(100.0, 95.0))
        self.assertEqual(RL.bad_stop_reason(100.0, 100.0), "stop>=진입가")
        self.assertEqual(RL.bad_stop_reason(100.0, 120.0), "stop>=진입가")
        self.assertEqual(RL.bad_stop_reason(100.0, 0.0), "stop<=0")
        self.assertEqual(RL.bad_stop_reason(100.0, -1.0), "stop<=0")
        self.assertEqual(RL.bad_stop_reason(100.0, float("nan")), "stop결측")
        self.assertEqual(RL.bad_stop_reason(100.0, None), "stop결측")

    def test_abnormal_stop_skipped_not_replaced(self):
        gap = flat(N_PRE + 30); gap.iloc[N_PRE] = [94.0, 95.0, 93.0, 94.0, 1.0]     # 진입일 시가 94 < 구조적 stop 95
        sigs = [sig("A"), sig("B", stop=0.0), sig("C"), sig("D"), sig("E"), sig("F"), sig("G")]
        eq, tr, rec, _ = run_fake(P2.W3, sigs, {"A": gap})
        sk = rec["skipped_bad_stop"]
        self.assertEqual([(x["code"], x["reason"]) for x in sk], [("A", "stop>=진입가"), ("B", "stop<=0")])
        self.assertEqual([p["code"] for p in rec["picks"]], ["C", "D", "E"])        # 다음 순위(F, G)로 대체 안 함
        self.assertEqual(sorted(tr["code"]), ["C", "D", "E"])
        # 기준선은 같은 신호를 그대로 진입 (A 는 당일 시가 손절, B 는 손절 없는 포지션)
        _, tr0, rec0, _ = run_fake(None, sigs, {"A": gap})
        self.assertEqual([p["code"] for p in rec0["picks"]], ["A", "B", "C", "D", "E"])
        self.assertNotIn("skipped_bad_stop", rec0)

    def test_skip_flag_only_with_w3(self):
        gap = flat(N_PRE + 30); gap.iloc[N_PRE] = [94.0, 95.0, 93.0, 94.0, 1.0]
        for rules in (P2.W1, P2.W4):
            _, tr, rec, _ = run_fake(rules, [sig("A")], {"A": gap})
            self.assertEqual(list(tr["code"]), ["A"]); self.assertEqual(tr.iloc[0]["reason"], "손절")


class TestW4PartialOnly(unittest.TestCase):
    def test_partial_structural_stop_slot_sizing_no_regime(self):
        a = flat(N_PRE + 30)
        a.iloc[N_PRE + 1, a.columns.get_loc("h")] = 111.0                          # 절반 익절
        a.iloc[N_PRE + 3:, a.columns.get_loc("l")] = 90.0                           # 이후 본전 아래 → 본전손절
        eq, tr, rec, _ = run_fake(P2.W4, FIVE, {"A": a}, trend="down")
        self.assertNotIn("regime", rec); self.assertEqual(len(rec["picks"]), 5)    # 레짐 제한 없음
        self.assertTrue((tr["shares"] == slot_shares()).all())                      # 슬롯 20%
        self.assertTrue(tr["risk_frac"].isna().all())
        self.assertTrue((tr["stop"] == 95.0).all())                                 # 진입 손절 = 구조적
        ta = tr.set_index("code").loc["A"]
        self.assertTrue(ta["partial"]); self.assertEqual(ta["partial_shares"], slot_shares() // 2)
        self.assertEqual(ta["reason"], "본전손절")
        others = tr[tr["code"] != "A"]
        self.assertTrue((others["stop_final"] == 95.0).all()); self.assertTrue((others["reason"] == "시간청산").all())

    def test_loss_exits_at_structural_stop(self):
        a = flat(N_PRE + 30); a.iloc[N_PRE + 2, a.columns.get_loc("l")] = 94.0
        _, tr, _, _ = run_fake(P2.W4, [sig("A")], {"A": a})
        self.assertEqual(tr.iloc[0]["reason"], "손절"); self.assertEqual(tr.iloc[0]["exit_fill"], 95.0)


CORE = ["code", "signal_date", "entry_date", "exit_date", "entry_px", "exit_fill", "exit_px", "shares", "reason",
        "ret_pct", "pnl", "hold_days", "stop", "tgt1"]
HAVE = all(__import__("os").path.exists(__import__("os").path.join(D.CACHE_DIR, f"{c}.csv")) for c, _ in D.UNIVERSE)


class TestRealDataIsolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.uni = dict(list(universe().items())[:12])
        cal = SIM.trading_calendar(cls.uni)
        try:
            cls.idx = {"KOSPI": D.load_symbol("KOSPI"), "KOSDAQ": D.load_symbol("KOSDAQ")}
        except Exception:
            from _common import synthetic
            cls.idx = {"KOSPI": synthetic(len(cal), seed=11).set_axis(cal), "KOSDAQ": synthetic(len(cal), seed=12).set_axis(cal)}
        cls.cache = {}
        cls.base = SIM.run(cls.uni, scan_cache=cls.cache)

    def test_ext_path_noop_regime_equals_baseline(self):
        """상한이 전부 None 인 무효 레짐 = 기준선: 확장 청산 경로(_check_ext)가 기준선 청산과 동일함을 확인."""
        eq, tr, _ = SIM.run(self.uni, rules={"regime": True, "regime_cap": {"ON": None, "REDUCED": None, "CAUTION": None}},
                            index_data=self.idx, scan_cache=self.cache)
        pd.testing.assert_series_equal(eq["equity"], self.base[0]["equity"])
        pd.testing.assert_frame_equal(tr[CORE], self.base[1][CORE])

    def test_w2_no_caution_entries_and_caps(self):
        eq, tr, scans = SIM.run(self.uni, rules=P2.W2, index_data=self.idx, scan_cache=self.cache)
        caution = [s for s in scans if s["regime"] == "CAUTION"]
        self.assertGreater(len(caution), 0)
        self.assertTrue(all(s["picks"] == [] and s["cap"] == 0 for s in caution))
        self.assertFalse((tr["regime"] == "CAUTION").any())
        for s in scans:
            self.assertLessEqual(len(s["picks"]), s["cap"])
            if s["regime"] == "REDUCED": self.assertLessEqual(s["cap"], 3)

    def test_runtime_isolation_checks(self):
        for key, _, rules in P2.VARIANTS[1:]:
            eq, tr, scans = SIM.run(self.uni, rules=rules, index_data=self.idx, scan_cache=self.cache)
            chk = P2.isolation_check(key, rules, tr, scans)
            self.assertTrue(all(v is not False for k, v in chk.items() if k != "active_groups"), (key, chk))
            if key == "w3":
                self.assertTrue((tr["risk_frac"] == RL.RISK_FRAC).all())
                self.assertTrue((tr["cost"] <= SLOT + 1e-6).all())


if __name__ == "__main__":
    unittest.main()
