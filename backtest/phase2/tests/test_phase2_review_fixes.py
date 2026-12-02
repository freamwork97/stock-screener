"""Phase 2 리뷰 수정분 테스트: Phase 1 비회귀 검증 비교기(deep_diff/compare_equity)가 차이를 실제로 잡는지,
W3 손절거리 3분위 분해의 격차 항등식, 균일 축소 보조 실행의 슬롯 비율 원복, 결과 파일 부재 시 '미검증' 보고."""
import json
import os
import tempfile
import unittest
import numpy as np
import pandas as pd
from _p2common import P2  # noqa: F401  (path 설정)
import simulate as SIM
import run_phase2 as R2
import phase2_interp as I2
import verify_phase1_regression as VP
from test_phase2_isolation import run_fake, FIVE, slot_shares, BUY


class TestDeepDiff(unittest.TestCase):
    BASE = {"equity": {"cagr": 0.0222, "mdd": -0.2566, "calmar": float("inf")}, "trades": {"n": 566, "er": {"손절": 3}},
            "periods": [{"key": "A", "x": None}, {"key": "B", "x": float("nan")}], "label": "v0"}

    def norm(self, x):
        return json.loads(json.dumps(x))

    def test_identical_is_empty(self):
        self.assertEqual(VP.deep_diff(self.norm(self.BASE), self.norm(self.BASE)), [])

    def test_detects_each_kind(self):
        cases = [(("equity", "cagr"), 0.0223), (("equity", "calmar"), 1.0), (("trades", "n"), 565),
                 (("trades", "er", "손절"), 4), (("label",), "v1")]
        for path, val in cases:
            new = self.norm(self.BASE)
            d = new
            for k in path[:-1]: d = d[k]
            d[path[-1]] = val
            self.assertTrue(VP.deep_diff(new, self.norm(self.BASE)), path)

    def test_detects_missing_key_list_len_and_nan(self):
        new = self.norm(self.BASE); del new["trades"]["er"]
        self.assertTrue(VP.deep_diff(new, self.norm(self.BASE)))
        new = self.norm(self.BASE); new["periods"].append({})
        self.assertTrue(VP.deep_diff(new, self.norm(self.BASE)))
        new = self.norm(self.BASE); new["periods"][1]["x"] = 0.0
        self.assertTrue(VP.deep_diff(new, self.norm(self.BASE)))
        new = self.norm(self.BASE); new["periods"][0]["x"] = 0.0
        self.assertTrue(VP.deep_diff(new, self.norm(self.BASE)))

    def test_tolerance(self):
        new = self.norm(self.BASE); new["equity"]["cagr"] *= 1 + 1e-14
        self.assertEqual(VP.deep_diff(new, self.norm(self.BASE)), [])


class TestCompareEquity(unittest.TestCase):
    def frame(self):
        idx = pd.bdate_range("2024-01-01", periods=5)
        eq = pd.DataFrame({"equity": [1e7, 1.01e7, 1.02e7, 1.0e7, 1.03e7], "cash": [1e7, 5e6, 5e6, 6e6, 1.03e7],
                           "n_pos": [0, 1, 1, 1, 0], "n_pos_day": [0, 1, 1, 1, 1]}, index=idx)
        return eq, pd.Series(1e7, index=idx)

    def saved(self, eq, bench):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
            VP.equity_frame(eq, bench).to_csv(f.name, index=False)
        try: return pd.read_csv(f.name)
        finally: os.unlink(f.name)

    def test_roundtrip_identical_and_detects_change(self):
        eq, bench = self.frame()
        old = self.saved(eq, bench)
        self.assertEqual(VP.compare_equity(old, VP.equity_frame(eq, bench)), [])
        eq2 = eq.copy(); eq2.iloc[3, 0] += 1
        self.assertTrue(VP.compare_equity(old, VP.equity_frame(eq2, bench)))
        self.assertTrue(VP.compare_equity(old, VP.equity_frame(eq.iloc[:4], bench.iloc[:4])))


class TestStopTercile(unittest.TestCase):
    def trades(self, n=30, seed=0, with_cost=True):
        rng = np.random.default_rng(seed)
        days = pd.bdate_range("2024-01-02", periods=n)
        px = rng.uniform(5_000, 50_000, n)
        dist = rng.uniform(0.03, 0.3, n)
        sh = rng.integers(5, 200, n)
        ret = rng.normal(0, 8, n)
        cost = sh * px * (1 + SIM.BUY_FEE)
        t = pd.DataFrame({"entry_date": days.strftime("%Y-%m-%d"), "entry_px": px, "stop": px * (1 - dist), "shares": sh,
                          "ret_pct": ret, "pnl": cost * ret / 100})
        if with_cost: t["cost"] = cost
        eq = pd.DataFrame({"equity": np.linspace(1e7, 1.1e7, n + 5)}, index=pd.bdate_range("2023-12-25", periods=n + 5))
        return t, eq

    def test_gap_identity_and_counts(self):
        t3, e3 = self.trades(seed=1)
        t0, e0 = self.trades(seed=2, with_cost=False)
        st = R2.stop_tercile_decomp(t3, e3, t0, e0)
        g = st["w3_gap"]
        self.assertAlmostEqual(g["between_buckets_pct"] + g["within_buckets_pct"], g["gap_pct"], places=10)
        self.assertAlmostEqual(g["capital_weighted_pct"], t3["pnl"].sum() / t3["cost"].sum() * 100, places=10)
        self.assertEqual(sum(st["w3"][b]["n"] for b in st["w3"]), len(t3))
        self.assertEqual(sum(st["w0"][b]["n"] for b in st["w0"]), len(t0))
        self.assertAlmostEqual(sum(st["w3"][b]["cost_share"] for b in st["w3"]), 1.0, places=12)
        # 경계는 W3 기준 3분위 → W3 각 분위 거래수는 거의 같다
        self.assertLessEqual(max(st["w3"][b]["n"] for b in st["w3"]) - min(st["w3"][b]["n"] for b in st["w3"]), 1)

    def test_uniform_weights_have_no_gap(self):
        t3, e3 = self.trades(seed=3)
        t3["cost"] = 1_000_000.0; t3["pnl"] = t3["cost"] * t3["ret_pct"] / 100
        g = R2.stop_tercile_decomp(t3, e3, t3, e3)["w3_gap"]
        self.assertAlmostEqual(g["gap_pct"], 0.0, places=10)
        self.assertAlmostEqual(g["between_buckets_pct"], 0.0, places=10)


class TestScaledBaseline(unittest.TestCase):
    def test_slot_fraction_restored_even_on_error(self):
        old = SIM.SLOT_FRACTION
        with self.assertRaises(RuntimeError):
            with R2.slot_fraction(0.05):
                self.assertEqual(SIM.SLOT_FRACTION, 0.05)
                raise RuntimeError
        self.assertEqual(SIM.SLOT_FRACTION, old)

    def test_reduced_slot_sizes_baseline_positions(self):
        with R2.slot_fraction(0.05):
            _, tr, scan, _ = run_fake(None, FIVE)
        self.assertEqual(SIM.SLOT_FRACTION, 0.20)
        self.assertEqual(len(scan["picks"]), 5)
        self.assertTrue((tr["shares"] == slot_shares(BUY, SIM.INITIAL_CAPITAL * 0.05)).all())


class TestPhase1CheckReporting(unittest.TestCase):
    def test_missing_file_reported_as_unverified(self):
        old = R2.P1_CHECK
        R2.P1_CHECK = os.path.join(tempfile.gettempdir(), "nonexistent_phase1_regression_check.json")
        try:
            self.assertEqual(R2.load_phase1_check()["status"], "missing")
        finally:
            R2.P1_CHECK = old

    def test_mismatch_and_stale(self):
        eng = {f: pd.Timestamp(os.path.getmtime(os.path.join(R2.BT, f)), unit="s").isoformat(timespec="seconds") for f in ("simulate.py", "rules.py")}
        v = {"v1": {"summary_identical": True, "trades_csv_identical": False, "equity_csv_identical": True, "match": False, "n_trades": 1}}
        old = R2.P1_CHECK
        with tempfile.TemporaryDirectory() as d:
            R2.P1_CHECK = os.path.join(d, "c.json")
            try:
                with open(R2.P1_CHECK, "w") as f: json.dump({"generated": "x", "all_match": False, "engine_files": eng, "variants": v}, f)
                self.assertEqual(R2.load_phase1_check()["status"], "mismatch")
                with open(R2.P1_CHECK, "w") as f: json.dump({"generated": "x", "all_match": True, "engine_files": {"simulate.py": "old"}, "variants": v}, f)
                self.assertEqual(R2.load_phase1_check()["status"], "stale")
            finally:
                R2.P1_CHECK = old


class TestW3Verdict(unittest.TestCase):
    def test_branches(self):
        self.assertIn("단순 디레버리징 이상", I2.w3_vs_scaled_verdict(-1.0, True))
        self.assertIn("거의 재현", I2.w3_vs_scaled_verdict(-1.4, False))
        self.assertIn("일부 있으나", I2.w3_vs_scaled_verdict(3.0, False))
        self.assertIn("모두 낫다", I2.w3_vs_scaled_verdict(-3.0, False))


if __name__ == "__main__":
    unittest.main()
