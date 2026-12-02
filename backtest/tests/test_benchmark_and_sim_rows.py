"""벤치마크 산출(폴백 동일비중 지수·지수 커버리지)과 시뮬 equity 행 정합성(노출률·종료 청산 행)."""
import unittest
import numpy as np
import pandas as pd
from _common import synthetic
import data as D
import simulate as SIM
import metrics as M
import run_swing_baseline as R


def _flat(idx, px):
    return pd.DataFrame({"o": px, "h": px, "l": px, "c": px, "v": 1.0}, index=idx, dtype=float)


class TestEqualWeightFallback(unittest.TestCase):
    """폴백 = 시작일 거래 가능 종목 동일금액 매수 후 보유. 가치 = 주식수 × 마지막 확인 종가."""
    def setUp(self):
        self.cal = pd.bdate_range("2024-01-01", periods=6)
        self.a = _flat(self.cal, [100, 110, 110, 121, 121, 121])
        self.c = _flat(self.cal, [50, 50, 60, 60, 45, 90])
        self.orig = D.load_benchmark
        D.load_benchmark = lambda refresh=False, log=print, start=None, end=None: (None, None, [{"symbol": "KOSPI", "ok": False, "error": "x"}])

    def tearDown(self):
        D.load_benchmark = self.orig

    def _bh(self, *pxs):
        """기대값: 시작일 동일금액(초기자본/n) 매수 후 보유한 주식수 × 가격 경로 합."""
        n = len(pxs)
        return sum(np.asarray(p, float) / p[0] * SIM.INITIAL_CAPITAL / n for p in pxs)

    def test_no_jump_on_listing(self):
        b = _flat(self.cal[3:], [40, 20, 30])   # 4일째 신규 상장 → 자본이 없으므로 편입 안 됨
        bench, meta = R.build_benchmark(self.cal, {"AAA": ("A", self.a), "BBB": ("B", b)}, False)
        np.testing.assert_allclose(bench.values, self._bh([100, 110, 110, 121, 121, 121]))
        np.testing.assert_allclose(bench.pct_change().fillna(0.0).values, [0, 0.10, 0, 0.10, 0, 0], atol=1e-12)
        self.assertAlmostEqual(bench.iloc[0], SIM.INITIAL_CAPITAL)
        self.assertIn("buy-and-hold", meta["kind"])
        self.assertIn("신규 상장 종목은 편입하지 않음", meta["kind"])
        self.assertIsNone(meta["symbol"])

    def test_suspension_holds_last_close_no_reallocation(self):
        c = self.c.copy()
        for k in (2, 3):   # fchart 정지 형식: o=h=l=0, v=0, c=직전종가(여기선 일부러 엉뚱한 값)
            c.loc[self.cal[k], ["o", "h", "l", "v"]] = 0.0; c.loc[self.cal[k], "c"] = 999.0
        bench, _ = R.build_benchmark(self.cal, {"AAA": ("A", self.a), "CCC": ("C", c)}, False)
        half = SIM.INITIAL_CAPITAL / 2
        c_val = bench - half * self.a["c"] / 100          # 포트폴리오 = A 보유분 + C 보유분 (다른 자금 없음)
        # 정지일(2,3): C 가치는 마지막 종가 50 으로 고정, A 의 움직임(110→121)만 반영 — 재배분 없음
        np.testing.assert_allclose(c_val.iloc[1:4].values, [half] * 3)
        np.testing.assert_allclose(bench.values, self._bh([100, 110, 110, 121, 121, 121], [50, 50, 50, 50, 45, 90]))
        self.assertAlmostEqual(bench.iloc[3] / bench.iloc[2] - 1, (121 / 110 - 1) * (110 / 100) / (110 / 100 + 1))

    def test_resume_reflects_resumed_price(self):
        c = self.c.copy()
        c.loc[self.cal[2:4], ["o", "h", "l", "v"]] = 0.0; c.loc[self.cal[2:4], "c"] = 50.0
        bench = R.equal_weight_index(self.cal, {"AAA": ("A", self.a), "CCC": ("C", c)}, capital=2.0)
        shares_c = 1.0 / 50
        # 재개일(4): C 가치 = 주식수 × 재개 가격 45, 그 다음 90
        np.testing.assert_allclose((bench - 1.0 * self.a["c"] / 100).iloc[4:].values, [shares_c * 45, shares_c * 90])
        np.testing.assert_allclose(bench.values, self._bh([100, 110, 110, 121, 121, 121], [50, 50, 50, 50, 45, 90]) * 2.0 / SIM.INITIAL_CAPITAL)

    def test_not_tradable_at_start_excluded_and_ended_data_frozen(self):
        c = self.c.copy(); c.loc[self.cal[0], ["o", "h", "l"]] = 0.0   # 시작일 정지 → 편입 안 됨
        ended = _flat(self.cal[:3], [10, 20, 30])                       # 3일째 데이터 종료 → 30 에 고정
        bench = R.equal_weight_index(self.cal, {"AAA": ("A", self.a), "CCC": ("C", c), "DDD": ("D", ended)})
        np.testing.assert_allclose(bench.values, (np.array([100, 110, 110, 121, 121, 121]) / 100
                                                  + np.array([10, 20, 30, 30, 30, 30]) / 10) / 2)
        self.assertTrue((R.equal_weight_index(self.cal, {"CCC": ("C", c)}) == 1.0).all())


class TestIndexCoverage(unittest.TestCase):
    def setUp(self):
        self.cal = pd.bdate_range("2024-01-01", periods=150)
        self.orig = D.load_symbol

    def tearDown(self):
        D.load_symbol = self.orig

    def test_late_start_falls_through(self):
        late = synthetic(n=148).set_axis(self.cal[2:])          # KOSPI: 초반 2일 누락
        full = synthetic(n=150, seed=3).set_axis(self.cal)
        D.load_symbol = lambda sym, refresh=False: late if sym == "KOSPI" else full
        bench, meta = R.build_benchmark(self.cal, {}, False)
        self.assertEqual(meta["symbol"], "KS11")
        self.assertFalse(meta["attempts"][0]["ok"])
        self.assertIn("coverage", meta["attempts"][0]["error"])
        np.testing.assert_allclose(bench.values, (full["c"] / full["c"].iloc[0] * SIM.INITIAL_CAPITAL).values)

    def test_all_late_uses_fallback_and_mid_gap_ffill(self):
        late = synthetic(n=148).set_axis(self.cal[2:])
        uni = {"AAA": ("A", synthetic(n=150, seed=4).set_axis(self.cal))}
        D.load_symbol = lambda sym, refresh=False: late
        _, meta = R.build_benchmark(self.cal, uni, False)
        self.assertIsNone(meta["symbol"])
        self.assertTrue(all(not t["ok"] for t in meta["attempts"]))
        gap = synthetic(n=150).set_axis(self.cal).drop(self.cal[10])  # 시작일 일치, 중간 결측 → 직전값 유지
        D.load_symbol = lambda sym, refresh=False: gap
        bench, meta = R.build_benchmark(self.cal, uni, False)
        self.assertEqual(meta["symbol"], "KOSPI")
        self.assertFalse(bench.isna().any())
        self.assertEqual(bench.iloc[10], bench.iloc[9])

    def test_early_end_falls_through(self):
        early = synthetic(n=148).set_axis(self.cal[:-2])          # KOSPI: 종료 2일 전에 끝남
        full = synthetic(n=150, seed=3).set_axis(self.cal)
        D.load_symbol = lambda sym, refresh=False: early if sym == "KOSPI" else full
        bench, meta = R.build_benchmark(self.cal, {}, False)
        self.assertEqual(meta["symbol"], "KS11")
        self.assertFalse(meta["attempts"][0]["ok"])
        self.assertIn("coverage: last", meta["attempts"][0]["error"])
        np.testing.assert_allclose(bench.values, (full["c"] / full["c"].iloc[0] * SIM.INITIAL_CAPITAL).values)

    def test_all_early_end_uses_fallback(self):
        early = synthetic(n=149).set_axis(self.cal[:-1])
        uni = {"AAA": ("A", synthetic(n=150, seed=4).set_axis(self.cal))}
        D.load_symbol = lambda sym, refresh=False: early
        bench, meta = R.build_benchmark(self.cal, uni, False)
        self.assertIsNone(meta["symbol"])
        self.assertEqual(len(meta["attempts"]), len(D.INDEX_CANDIDATES))
        self.assertTrue(all(not t["ok"] and "sim end" in t["error"] for t in meta["attempts"]))
        a = uni["AAA"][1]["c"]
        np.testing.assert_allclose(bench.values, (a / a.iloc[0] * SIM.INITIAL_CAPITAL).values)


class TestSimRows(unittest.TestCase):
    def _run(self, entry_k, stop, tgt1, n=60):
        uni = {"AAA": ("A", synthetic(n=n, seed=1)), "BBB": ("B", synthetic(n=n, seed=2))}
        cal = SIM.trading_calendar(uni)
        entry, t_sig = SIM.week_first_days(cal)[entry_k]
        orig = SIM.scan_asof

        def fake_scan(universe_data, t, exclude=()):
            if t != t_sig: return []
            return [{"code": "AAA", "stop": stop, "tgt1": tgt1, "price": 0.0, "score": 1, "setup": ["돌파"], "tags": []}]
        SIM.scan_asof = fake_scan
        try:
            eq, tr, _ = SIM.run(uni)
        finally:
            SIM.scan_asof = orig
        return eq, tr, entry

    def test_same_day_exit_counts_as_exposed(self):
        eq, tr, entry = self._run(2, stop=1e12, tgt1=1e13)   # 진입 당일 손절
        self.assertEqual(len(tr), 1)
        self.assertEqual(tr.iloc[0]["exit_date"], entry.date())
        self.assertEqual(eq.at[entry, "n_pos"], 0)
        self.assertEqual(eq.at[entry, "n_pos_day"], 1)
        self.assertEqual(int((eq["n_pos_day"] > 0).sum()), 1)
        self.assertAlmostEqual(M.equity_stats(eq["equity"], eq["n_pos_day"])["exposure"], 1 / len(eq))
        self.assertEqual(M.equity_stats(eq["equity"], eq["n_pos"])["exposure"], 0.0)  # 구 기준이면 미노출

    def test_final_row_consistent_after_period_end_close(self):
        k = len(SIM.week_first_days(SIM.trading_calendar({"X": ("X", synthetic(n=60, seed=1))}))) - 1
        eq, tr, entry = self._run(k, stop=1.0, tgt1=1e12)    # 마지막 주 진입 → 기간종료 청산
        self.assertEqual(tr.iloc[-1]["reason"], "기간종료")
        last = eq.iloc[-1]
        self.assertAlmostEqual(last["equity"], last["cash"])
        self.assertEqual(last["n_pos"], 0)
        self.assertEqual(last["n_pos_day"], 1)
        self.assertAlmostEqual(last["cash"], SIM.INITIAL_CAPITAL + tr["pnl"].sum(), places=4)


if __name__ == "__main__":
    unittest.main()
