"""Phase 3 테스트: 사전등록 변형 정의(정확히 5개, W1 + 등록 축), 필터 단위(X1 경계·X2 정확 매칭), 엔진 필터 동작
(제외 후 다음 순위 대체·사유 집계), 단독성(X3 서킷·절반익절 없음, X4 트레일링 없음 등), 판정 기준, 앵커 회귀(저장 결과)."""
import os, json, unittest
import numpy as np
import pandas as pd
from _p3common import universe, BT, P3
import data as D
import simulate as SIM
import rules as RL
import run_phase1 as P1
import run_phase2 as P2
import run_phase3 as X
from test_phase2_isolation import run_fake, sig, flat, N_PRE, slot_shares, FIVE

RES3 = os.path.join(P3, "results")
RES2 = os.path.join(BT, "phase2", "results")


class TestRegisteredVariants(unittest.TestCase):
    def test_exactly_five_registered(self):
        self.assertEqual([k for k, *_ in X.VARIANTS], ["x1", "x2", "x3", "x4", "x5"])
        self.assertEqual([k for k, *_ in X.ANCHORS], ["w0", "w1"])

    def test_axes_on_top_of_w1(self):
        for k, _, r in X.VARIANTS:
            self.assertEqual(X.assert_axes(k, r), X.EXPECTED_AXES[k])
            self.assertIs(r["regime"], True); self.assertNotIn("regime_cap", r)
            for bad in ("stop_cap", "risk_frac", "skip_bad_stop", "partial", "weekly_cb", "mdd_cb"):
                self.assertNotIn(bad, r)
        self.assertNotIn("trailing", X.X4); self.assertNotIn("max_hold", X.X3)
        for r in (X.X1, X.X2, X.X5): self.assertNotIn("trailing", r); self.assertNotIn("max_hold", r)
        self.assertNotIn("drop_tags", X.X1); self.assertNotIn("drop_degenerate", X.X2)

    def test_fixed_params(self):
        self.assertEqual(RL.DROP_TAGS_P3, ("전환선>기준선", "볼린저 눌림목 구간", "히스토그램 확대"))
        self.assertEqual(X.X4["max_hold"], 15); self.assertEqual(RL.TRAIL_ATR_MULT, 2.0); self.assertEqual(SIM.MAX_HOLD, 20)
        self.assertEqual(RL.REGIME_CAP, {"ON": None, "REDUCED": 3, "CAUTION": 2})

    def test_assert_axes_rejects(self):
        with self.assertRaises(AssertionError): X.assert_axes("x1", {"regime": True, "drop_degenerate": True, "trailing": True})
        with self.assertRaises(AssertionError): X.assert_axes("x3", {"trailing": True})                       # W1 기반 아님
        with self.assertRaises(AssertionError): X.assert_axes("x3", {"regime": True, "regime_cap": RL.REGIME_CAP_HARDOFF, "trailing": True})
        with self.assertRaises(AssertionError): X.assert_axes("x2", {"regime": True, "foo": 1})


class TestFilterUnit(unittest.TestCase):
    f = staticmethod(RL.signal_filter_reasons)

    def test_x1_boundary(self):
        self.assertEqual(self.f({"price": 100.0, "tgt1": 100.0, "tags": []}, drop_degenerate=True), ["tgt1<=신호가"])   # 동률 → 제외
        self.assertEqual(self.f({"price": 100.0, "tgt1": 99.0, "tags": []}, drop_degenerate=True), ["tgt1<=신호가"])
        self.assertEqual(self.f({"price": 100.0, "tgt1": 100.01, "tags": []}, drop_degenerate=True), [])
        self.assertEqual(self.f({"price": 100.0, "tgt1": 100.0, "tags": []}), [])                                   # 꺼짐
        self.assertEqual(self.f({"price": 100.0, "tgt1": 100.0, "tags": ["히스토그램 확대"]}, drop_degenerate=True), ["tgt1<=신호가"])  # X1 은 태그 무관

    def test_x1_no_other_conditions(self):
        # RR·손절거리 무관: stop 이 아주 멀거나 RR 이 극히 낮아도 tgt1 > 신호가면 통과
        self.assertEqual(self.f({"price": 100.0, "tgt1": 100.5, "stop": 1.0, "atr14": 50.0, "tags": []}, drop_degenerate=True), [])

    def test_x2_exact_match(self):
        T = RL.DROP_TAGS_P3
        for t in T:
            self.assertEqual(self.f({"price": 1, "tgt1": 2, "tags": ["60일선 위", t]}, drop_tags=T), [f"태그:{t}"])
        near = ["MACD 히스토그램 확대(약)", "히스토그램 확대 ", "히스토그램", "볼린저 눌림목", "볼린저 눌림목 구간 이탈",
                "전환선>기준선 ", "전환선", "기준선>전환선", "MACD>시그널", "밴드 스퀴즈"]
        self.assertEqual(self.f({"price": 1, "tgt1": 2, "tags": near}, drop_tags=T), [])        # 부분 문자열 오탐 없음
        self.assertEqual(self.f({"price": 1, "tgt1": 2, "tags": []}, drop_tags=T), [])
        self.assertEqual(self.f({"price": 1, "tgt1": 2, "tags": "히스토그램 확대 아님"}, drop_tags=T), [])   # 문자열 tags 도 원소 매칭 아님 → 오탐 없음
        self.assertEqual(self.f({"price": 1, "tgt1": 2, "tags": list(T)}, drop_tags=T), [f"태그:{t}" for t in T])  # 태그별 중복 집계
        self.assertEqual(self.f({"price": 1, "tgt1": 1, "tags": list(T)}, drop_tags=T), [f"태그:{t}" for t in T])  # X2 는 tgt1 무관

    def test_x5_both(self):
        self.assertEqual(self.f({"price": 100, "tgt1": 100, "tags": ["전환선>기준선"]}, True, RL.DROP_TAGS_P3),
                         ["tgt1<=신호가", "태그:전환선>기준선"])

    def test_real_tag_vocabulary(self):
        """signals.analyze_asof 가 만드는 태그 중 등록 3종과 정확히 같은 문자열이 존재 (오타로 필터가 무효화되지 않음)."""
        src = open(os.path.join(BT, "signals.py"), encoding="utf-8").read()
        for t in RL.DROP_TAGS_P3: self.assertIn(f'tags.append("{t}")', src)


def sigs_mixed():
    return [sig("A", tgt1=100.0), sig("B", tgt1=99.0, tags=["MACD 히스토그램 확대(약)"]),
            sig("C", tags=["히스토그램 확대", "전환선>기준선"]), sig("D", tags=["볼린저 눌림목"]),
            sig("E", tgt1=100.0, tags=["볼린저 눌림목 구간"]), sig("F"), sig("G"), sig("H"), sig("I")]


class TestEngineFilter(unittest.TestCase):
    def test_x1_drop_and_next_rank_fills(self):
        _, tr, rec, _ = run_fake(X.X1, sigs_mixed(), trend="up")
        self.assertEqual(rec["regime"], "ON")
        self.assertEqual([(x["code"], x["rank"], x["why"]) for x in rec["sig_filtered"]],
                         [("A", 0, ["tgt1<=신호가"]), ("B", 1, ["tgt1<=신호가"]), ("E", 4, ["tgt1<=신호가"])])
        self.assertEqual([p["code"] for p in rec["picks"]], ["C", "D", "F", "G", "H"])
        self.assertTrue((tr["shares"] == slot_shares()).all())

    def test_x2_drop_and_counts(self):
        _, tr, rec, _ = run_fake(X.X2, sigs_mixed(), trend="down")                 # CAUTION 상한 2
        self.assertEqual(rec["cap"], 2)
        self.assertEqual([(x["code"], x["why"]) for x in rec["sig_filtered"]],
                         [("C", ["태그:전환선>기준선", "태그:히스토그램 확대"]), ("E", ["태그:볼린저 눌림목 구간"])])
        self.assertEqual([p["code"] for p in rec["picks"]], ["A", "B"])              # B 의 유사 태그는 오탐 안 함
        fs = X.filter_stats([rec])
        self.assertEqual(fs["net_dropped"], 2)
        self.assertEqual(fs["by_reason"], {"태그:볼린저 눌림목 구간": 1, "태그:전환선>기준선": 1, "태그:히스토그램 확대": 1})
        self.assertEqual(fs["net_dropped_top_cap"], 0); self.assertEqual(fs["n_multi_tag"], 1)

    def test_x5_overlap_counted_once(self):
        _, tr, rec, _ = run_fake(X.X5, sigs_mixed(), trend="up")
        fs = X.filter_stats([rec])
        self.assertEqual([x["code"] for x in rec["sig_filtered"]], ["A", "B", "C", "E"])
        self.assertEqual(fs["net_dropped"], 4)
        self.assertEqual(fs["by_reason"]["tgt1<=신호가"], 3); self.assertEqual(fs["by_reason"]["태그:볼린저 눌림목 구간"], 1)
        self.assertEqual(fs["n_degenerate_and_tag"], 1)                             # E: 양쪽 집계, 순 제외 1
        self.assertEqual(fs["net_dropped_top_cap"], 4)
        self.assertEqual([p["code"] for p in rec["picks"]], ["D", "F", "G", "H", "I"])

    def test_filter_off_is_w1(self):
        r1 = run_fake(P2.W1, sigs_mixed(), trend="up")
        r0 = run_fake({"regime": True, "drop_degenerate": False, "drop_tags": []}, sigs_mixed(), trend="up")
        self.assertNotIn("sig_filtered", r1[2]); self.assertNotIn("sig_filtered", r0[2])
        pd.testing.assert_frame_equal(r1[1], r0[1])
        self.assertEqual([p["code"] for p in r1[2]["picks"]], ["A", "B", "C", "D", "E"])  # W1 은 퇴화·태그 신호 그대로 진입

    def test_would_drop_matches_engine(self):
        _, tr, _, _ = run_fake(P2.W1, sigs_mixed(), trend="up")
        self.assertEqual(sorted(tr["code"][X.would_drop(tr, X.X5)]), ["A", "B", "C", "E"])   # trades 는 청산 순
        self.assertEqual(sorted(tr["code"][X.would_drop(tr, X.X2)]), ["C", "E"])


def trail_path():
    a = flat(N_PRE + 30)
    a.iloc[N_PRE + 1] = [103.0, 106.0, 102.0, 105.5, 1.0]     # 최고가 106 ≥ +1R(105.2) → 장 마감 후 손절 106 − 2×0.5 = 105
    a.iloc[N_PRE + 2] = [105.5, 106.0, 104.0, 104.5, 1.0]     # 다음 날 저가 104 ≤ 105 → 트레일링 청산 @105
    return a


class TestIsolation(unittest.TestCase):
    def test_x3_trailing_no_partial_no_circuit_hold20(self):
        A = sig("A", tgt1=200.0, tgt2=300.0)
        _, tr, rec, D_ = run_fake(X.X3, [A, sig("B", tgt1=200.0)], {"A": trail_path()})
        self.assertNotIn("weekly_cb", rec); self.assertNotIn("mdd_mode", rec); self.assertIn("regime", rec)
        t = tr.set_index("code")
        self.assertEqual(t.loc["A", "reason"], "트레일링"); self.assertEqual(t.loc["A", "exit_fill"], 105.0)
        self.assertTrue(t.loc["A", "trail_on"]); self.assertEqual(t.loc["A", "hold_days"], 3)
        self.assertEqual(t.loc["B", "reason"], "시간청산"); self.assertEqual(t.loc["B", "hold_days"], SIM.MAX_HOLD)   # 보유 상한 20 유지
        self.assertFalse(tr["partial"].any()); self.assertTrue(tr["risk_frac"].isna().all())
        self.assertTrue((tr["stop"] == 95.0).all())                                  # 진입 손절 = 구조적 (손절캡 없음)
        self.assertTrue((tr["shares"] == slot_shares()).all())
        # 같은 경로, W1 은 트레일링 없음 → 시간청산
        _, tr1, _, _ = run_fake(P2.W1, [A], {"A": trail_path()})
        self.assertEqual(tr1.iloc[0]["reason"], "시간청산"); self.assertFalse(tr1.iloc[0]["trail_on"])

    def test_x3_target_full_exit_no_partial(self):
        a = flat(N_PRE + 30); a.iloc[N_PRE + 1, a.columns.get_loc("h")] = 111.0
        _, tr, _, _ = run_fake(X.X3, [sig("A")], {"A": a})
        self.assertEqual(tr.iloc[0]["reason"], "목표"); self.assertFalse(tr.iloc[0]["partial"])
        self.assertEqual(tr.iloc[0]["final_shares"], tr.iloc[0]["shares"])

    def test_x4_hold15_no_trailing(self):
        _, tr, rec, _ = run_fake(X.X4, [sig("A", tgt1=200.0)], {"A": trail_path()})
        r = tr.iloc[0]
        self.assertEqual(r["reason"], "시간청산"); self.assertEqual(r["hold_days"], 15)
        self.assertFalse(r["trail_on"]); self.assertEqual(r["stop_final"], 95.0)
        self.assertNotIn("sig_filtered", rec)

    def test_filter_variants_no_trailing_hold20(self):
        for rules in (X.X1, X.X2, X.X5):
            _, tr, rec, _ = run_fake(rules, [sig("A", tgt1=200.0)], {"A": trail_path()})
            self.assertEqual(tr.iloc[0]["reason"], "시간청산"); self.assertEqual(tr.iloc[0]["hold_days"], SIM.MAX_HOLD)
            self.assertFalse(tr.iloc[0]["trail_on"]); self.assertFalse(tr.iloc[0]["partial"])
            self.assertEqual(rec["cap"], 5); self.assertIn("regime", rec)


def fake_res(exp, mdd, n, per):
    return {"equity": {"mdd": mdd}, "trades": {"expectancy_pct": exp, "n_trades": n},
            "periods": [{"key": "ALL", "expectancy_pct": exp}] + [{"key": k, "expectancy_pct": v} for k, v in zip("ABCD", per)]}


class TestJudge(unittest.TestCase):
    W = fake_res(0.15, -0.226, 525, [-0.1, 1.0, 0.9, -1.1])

    def test_pass_boundaries(self):
        j = X.judge(fake_res(0.16, -0.226, 200, [-0.1, 1.0, 0.9, -2.0]), self.W)   # MDD 동률·구간 동률·거래 200 → 통과
        self.assertTrue(j["pass"]); self.assertEqual(j["verdict"], "라이브 페이퍼 추적 후보")
        self.assertEqual(j["checks"]["periods_not_worse_ge3"]["n_not_worse"], 3)

    def test_each_fail(self):
        cases = {"expectancy_gt_w1": fake_res(0.15, -0.2, 300, [0, 2, 2, 0]),        # 기대값 동률 → 탈락
                 "mdd_not_worse": fake_res(0.2, -0.2261, 300, [0, 2, 2, 0]),
                 "periods_not_worse_ge3": fake_res(0.2, -0.2, 300, [-0.2, 2, 0.8, 0]),
                 "n_trades_ge_200": fake_res(0.2, -0.2, 199, [0, 2, 2, 0])}
        for k, v in cases.items():
            j = X.judge(v, self.W)
            self.assertFalse(j["pass"], k); self.assertEqual(j["verdict"], "탈락")
            self.assertEqual([c for c, x in j["checks"].items() if not x["ok"]], [k])
            self.assertEqual(len(j["fail_reasons"]), 1)


HAVE = all(os.path.exists(os.path.join(D.CACHE_DIR, f"{c}.csv")) for c, _ in D.UNIVERSE)


@unittest.skipUnless(os.path.exists(os.path.join(RES3, "phase3_summary.json")), "phase3 결과 없음 — run_phase3.py 먼저 실행")
class TestAnchorRegressionSaved(unittest.TestCase):
    """앵커 회귀: run_phase3 가 기록한 W0/W1 vs Phase 2 비교 결과 + 저장된 phase3 csv 를 phase2 csv 와 독립 재비교."""
    @classmethod
    def setUpClass(cls):
        cls.s = json.load(open(os.path.join(RES3, "phase3_summary.json")))

    def test_recorded_regression(self):
        rg = self.s["regression"]
        self.assertTrue(rg["all_match"], rg)
        for k in ("w0", "w1"):
            r = rg["anchors_vs_phase2"][k]
            self.assertTrue(r["summary_identical"] and r["trades_csv_identical"] and r["equity_csv_identical"], (k, r))
        self.assertTrue(rg["w0_vs_phase0"]["match"])

    def test_csv_identical_to_phase2(self):
        for k in ("w0", "w1"):
            new = pd.read_csv(os.path.join(RES3, f"trades_{k}.csv"), encoding="utf-8-sig", dtype={"code": str})
            old = pd.read_csv(os.path.join(RES2, f"trades_{k}.csv"), encoding="utf-8-sig", dtype={"code": str})
            self.assertEqual(P1.compare_trades(old, new), [], k)
            pd.testing.assert_frame_equal(pd.read_csv(os.path.join(RES3, f"equity_{k}.csv")), pd.read_csv(os.path.join(RES2, f"equity_{k}.csv")))

    def test_key_metrics_equal_phase2(self):
        p2 = json.load(open(os.path.join(RES2, "phase2_summary.json")))["variants"]
        for k in ("w0", "w1"):
            for grp in ("equity", "trades"):
                self.assertEqual(self.s["variants"][k][grp], p2[k][grp], (k, grp))
            self.assertEqual(self.s["variants"][k]["periods"], p2[k]["periods"])

    def test_saved_isolation_and_verdicts(self):
        V = self.s["variants"]
        for k, *_ in X.VARIANTS:
            self.assertTrue(V[k]["isolation"]["all_ok"], (k, V[k]["isolation"]))
            self.assertIn(self.s["verdicts"][k]["verdict"], ("탈락", "라이브 페이퍼 추적 후보"))
        self.assertEqual(self.s["n_registered_variants"], 5)
        self.assertEqual(set(V), {"w0", "w1", "x1", "x2", "x3", "x4", "x5"})
        for k in V: self.assertTrue(os.path.exists(os.path.join(RES3, f"trades_{k}.csv")) and os.path.exists(os.path.join(RES3, f"equity_{k}.csv")))


class TestPeriodTradeCompare(unittest.TestCase):
    """구간별 거래 대조·트레일링 집계 (진단): 진입일 기준 귀속, 키 = 종목+신호일+진입일, 청산 차이·수량 차이 구분."""
    @staticmethod
    def tr(rows):
        cols = ["code", "signal_date", "entry_date", "exit_date", "reason", "ret_pct", "shares", "trail_on"]
        return pd.DataFrame(rows, columns=cols)

    def test_compare_and_trailing(self):
        w = self.tr([("A1", "2023-12-28", "2023-12-29", "2024-01-05", "목표", 5.0, 10, False),
                     ("B1", "2024-03-01", "2024-03-04", "2024-03-20", "손절", -3.0, 10, False),
                     ("C1", "2025-02-03", "2025-02-04", "2025-02-20", "목표", 4.0, 10, False)])
        x = self.tr([("A1", "2023-12-28", "2023-12-29", "2024-01-05", "목표", 5.0, 10, True),     # A: 활성됐지만 청산 동일
                     ("B1", "2024-03-01", "2024-03-04", "2024-03-20", "손절", -3.0, 12, False),   # B: 수량만 다름 → 동일
                     ("C1", "2025-02-03", "2025-02-04", "2025-02-12", "트레일링", 2.0, 10, True),  # C: 청산 차이
                     ("D1", "2026-01-05", "2026-01-06", "2026-01-20", "목표", 1.0, 10, False)])   # D: 변형에만
        c = X.compare_trades_by_period(w, x)
        self.assertTrue(c["A"]["identical"]); self.assertTrue(c["B"]["identical"]); self.assertEqual(c["B"]["n_shares_diff"], 1)
        self.assertTrue(c["C"]["same_set"]); self.assertFalse(c["C"]["identical"]); self.assertEqual(c["C"]["n_exit_diff"], 1)
        self.assertFalse(c["D"]["same_set"]); self.assertEqual((c["D"]["only_w1"], c["D"]["only_var"]), (0, 1))
        t = X.trailing_by_period(x)
        self.assertEqual({k: (v["n_trail_on"], v["n_exit_trailing"]) for k, v in t.items()}, {"A": (1, 0), "B": (0, 0), "C": (1, 1), "D": (0, 0)})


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
        cls.w1 = SIM.run(cls.uni, rules=P2.W1, index_data=cls.idx, scan_cache=cls.cache)

    def test_runtime_isolation(self):
        for key, _, rules in X.VARIANTS:
            eq, tr, scans = SIM.run(self.uni, rules=rules, index_data=self.idx, scan_cache=self.cache)
            chk = X.isolation_check(key, rules, tr, scans)
            self.assertTrue(chk["all_ok"], (key, chk))
            for s in scans: self.assertLessEqual(len(s["picks"]), s["cap"])

    def test_filter_off_equals_w1(self):
        eq, tr, scans = SIM.run(self.uni, rules={"regime": True, "drop_degenerate": False, "drop_tags": []}, index_data=self.idx, scan_cache=self.cache)
        pd.testing.assert_frame_equal(tr, self.w1[1]); pd.testing.assert_frame_equal(eq, self.w1[0])
        self.assertTrue(all("sig_filtered" not in s for s in scans))

    def test_filtered_signals_never_traded(self):
        for rules in (X.X1, X.X2, X.X5):
            _, tr, scans = SIM.run(self.uni, rules=rules, index_data=self.idx, scan_cache=self.cache)
            self.assertFalse(X.would_drop(tr, rules).any())
            self.assertGreater(sum(len(s["sig_filtered"]) for s in scans if "sig_filtered" in s), 0)


if __name__ == "__main__":
    unittest.main()
