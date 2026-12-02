"""알려진 자본곡선으로 MDD/CAGR 등 수계산 대조 + 간단한 시뮬 체결 규칙 확인."""
import unittest
import math
import numpy as np
import pandas as pd
from _common import synthetic
import metrics as M
import simulate as SIM


class TestMetrics(unittest.TestCase):
    def test_mdd_hand(self):
        # 100 → 120 → 90 → 130 → 104 : MDD = 90/120-1 = -25%
        eq = pd.Series([100, 120, 90, 130, 104], index=pd.bdate_range("2024-01-01", periods=5), dtype=float)
        self.assertAlmostEqual(M.max_drawdown(eq), -0.25)

    def test_mdd_monotonic(self):
        eq = pd.Series(np.linspace(100, 200, 50), index=pd.bdate_range("2024-01-01", periods=50))
        self.assertEqual(M.max_drawdown(eq), 0.0)

    def test_cagr_hand(self):
        # 정확히 2년(730.5일=2*365.25) 동안 100 → 121 : CAGR = 10%
        idx = pd.DatetimeIndex([pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-01") + pd.Timedelta(days=730.5)])
        eq = pd.Series([100.0, 121.0], index=idx)
        self.assertAlmostEqual(M.cagr(eq), 0.10, places=10)

    def test_calmar_and_total(self):
        idx = pd.DatetimeIndex(["2020-01-01", "2020-07-01", pd.Timestamp("2020-01-01") + pd.Timedelta(days=365.25)])
        eq = pd.Series([100.0, 80.0, 110.0], index=idx)
        self.assertAlmostEqual(M.cagr(eq), 0.10, places=10)
        self.assertAlmostEqual(M.max_drawdown(eq), -0.20)
        self.assertAlmostEqual(M.calmar(eq), 0.5, places=10)
        self.assertAlmostEqual(M.equity_stats(eq)["total_return"], 0.10)

    def test_sharpe_hand(self):
        r = np.array([0.01, -0.005, 0.02, 0.0, -0.01])
        eq = pd.Series(100 * np.cumprod(np.r_[1, 1 + r]), index=pd.bdate_range("2024-01-01", periods=6))
        exp = r.mean() / r.std(ddof=1) * math.sqrt(252)
        self.assertAlmostEqual(M.sharpe(eq), exp, places=10)

    def test_trade_stats_hand(self):
        tr = pd.DataFrame({"ret_pct": [10.0, -5.0, -5.0, 20.0, -10.0, -1.0, -2.0],
                           "pnl": [100.0, -50.0, -50.0, 200.0, -100.0, -10.0, -20.0],
                           "hold_days": [1, 2, 3, 4, 5, 6, 7], "reason": ["목표"] * 7})
        s = M.trade_stats(tr)
        self.assertEqual(s["n_trades"], 7)
        self.assertAlmostEqual(s["win_rate"], 2 / 7)
        self.assertAlmostEqual(s["profit_factor"], 300 / 230)
        self.assertAlmostEqual(s["expectancy_pct"], 7 / 7)
        self.assertAlmostEqual(s["avg_win_pct"], 15.0)
        self.assertAlmostEqual(s["avg_loss_pct"], -23 / 5)
        self.assertEqual(s["max_consec_losses"], 3)
        self.assertAlmostEqual(s["avg_hold_days"], 4.0)

    def test_tag_normalize(self):
        self.assertEqual(M.normalize_tag("RSI 55 중립"), "RSI 중립")
        self.assertEqual(M.normalize_tag("RSI 80 과열"), "RSI 과열")
        self.assertEqual(M.normalize_tag("거래량 2.3배"), "거래량 N배")
        self.assertEqual(M.normalize_tag("피보 0.5 지지대 근접"), "피보 0.5 지지대 근접")


class TestPeriodBoundary(unittest.TestCase):
    """구간 수익률/MDD 는 구간 시작 직전 거래일 자본을 기준점으로 포함해야 한다."""
    def setUp(self):
        idx = pd.DatetimeIndex(["2023-12-28", "2023-12-29", "2024-01-02", "2024-01-03", "2024-12-31"])
        self.eq = pd.Series([100.0, 120.0, 90.0, 108.0, 117.0], index=idx)
        self.tr = pd.DataFrame({"entry_date": ["2023-12-29", "2024-01-02"], "ret_pct": [5.0, -3.0],
                                "pnl": [50.0, -30.0], "hold_days": [2, 3], "reason": ["목표", "손절"]})

    def _row(self, rows, key):
        return next(r for r in rows if r["key"] == key)

    def test_first_day_drop_counted(self):
        b = self._row(M.period_report(self.eq, self.tr), "B")
        self.assertEqual(b["base_date"], "2023-12-29")
        self.assertEqual(b["start"], "2024-01-02")
        self.assertAlmostEqual(b["return"], 117 / 120 - 1)   # 직전일 120 → 117 (구간 첫날 값 90 기준 아님)
        self.assertAlmostEqual(b["mdd"], 90 / 120 - 1)       # 첫날 -25% 하락이 구간 MDD 에 반영
        w = pd.Series([120.0, 90.0, 108.0, 117.0], index=self.eq.index[1:])
        self.assertAlmostEqual(b["cagr"], M.cagr(w))

    def test_bench_same_window_and_trade_attribution(self):
        rows = M.period_report(self.eq, self.tr, bench=self.eq)
        b, a = self._row(rows, "B"), self._row(rows, "A")
        self.assertAlmostEqual(b["bench_return"], 117 / 120 - 1)
        self.assertAlmostEqual(b["bench_mdd"], -0.25)
        self.assertEqual(b["n_trades"], 1)   # 진입일 기준 귀속 유지
        self.assertEqual(a["n_trades"], 1)
        self.assertEqual(a["base_date"], "2023-12-28")  # 첫 데이터 이전 값이 없으면 기준점 추가 없음
        self.assertAlmostEqual(a["return"], 0.20)


class TestDataEnd(unittest.TestCase):
    """데이터가 끝난 보유 종목은 소급 청산하지 않고 기간 종료일에 마지막 종가로 청산 (사유 데이터종료)."""
    def test_no_retroactive_exit(self):
        full = synthetic(n=120, seed=1)
        short = synthetic(n=120, seed=2).iloc[:60]
        uni = {"AAA": ("A", short), "BBB": ("B", full)}
        cal = SIM.trading_calendar(uni)
        entry = SIM.week_first_days(cal)[8][0]
        self.assertLess(entry, short.index[-1])
        orig = SIM.scan_asof

        def fake_scan(universe_data, t, exclude=()):
            if "AAA" in exclude or t >= short.index[-1] or t < cal[cal.get_loc(entry) - 1]: return []
            return [{"code": "AAA", "stop": 1.0, "tgt1": 1e12, "price": 0.0, "score": 1, "setup": ["돌파"], "tags": []}]
        SIM.scan_asof = fake_scan
        try:
            eq, tr, _ = SIM.run(uni)
        finally:
            SIM.scan_asof = orig
        self.assertEqual(len(tr), 1)
        t = tr.iloc[0]
        self.assertEqual(t["reason"], "데이터종료")
        self.assertEqual(t["exit_date"], cal[-1].date())                 # 청산일 = 실제 처리일(기간 종료일)
        self.assertAlmostEqual(t["exit_fill"], float(short["c"].iloc[-1]))
        self.assertLess(t["hold_days"], SIM.MAX_HOLD)
        after = eq[eq.index > short.index[-1]]
        self.assertTrue((after["n_pos"].iloc[:-1] == 1).all())           # 데이터 종료 후에도 보유 유지
        self.assertTrue((after["cash"].iloc[:-1] == after["cash"].iloc[0]).all())  # 현금 반영은 종료 시점에만
        mv = after["equity"].iloc[0] - after["cash"].iloc[0]
        self.assertAlmostEqual(mv, t["shares"] * float(short["c"].iloc[-1]))  # 보유 중 평가 = 마지막 종가


class TestFillRules(unittest.TestCase):
    """_close 비용 계산과 손절 우선/갭 체결 규칙."""
    def test_cost_roundtrip(self):
        trades = []
        p = {"code": "X", "name": "X", "signal_date": pd.Timestamp("2024-01-01"), "entry_date": pd.Timestamp("2024-01-02"),
             "entry_px": 10010.0, "shares": 10, "cost": 10 * 10010 * (1 + SIM.BUY_FEE), "stop": 9000.0, "tgt1": 11000.0,
             "signal_price": 10000.0, "score": 1, "setup": ["돌파"], "tags": ["a"], "held": 3}
        proceeds = SIM._close(p, pd.Timestamp("2024-01-05"), 11000.0, "목표", trades)
        exp = 10 * 11000 * (1 - SIM.SLIP_SELL) * (1 - SIM.SELL_FEE - SIM.SELL_TAX)
        self.assertAlmostEqual(proceeds, exp)
        self.assertAlmostEqual(trades[0]["ret_pct"], (exp / p["cost"] - 1) * 100)

    def test_tradable(self):
        df = pd.DataFrame({"o": [0.0, 100.0], "h": [0.0, 101.0], "l": [0.0, 99.0], "c": [100.0, 100.0], "v": [0.0, 5.0]},
                          index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"]))
        self.assertFalse(SIM.tradable(df, pd.Timestamp("2024-01-02")))  # fchart 거래정지 형식
        self.assertTrue(SIM.tradable(df, pd.Timestamp("2024-01-03")))
        self.assertFalse(SIM.tradable(df, pd.Timestamp("2024-01-04")))

    def test_week_first_days(self):
        cal = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-05", "2024-01-09", "2024-01-10", "2024-01-15"])
        w = SIM.week_first_days(cal)
        self.assertEqual([(str(d.date()), str(t.date())) for d, t in w],
                         [("2024-01-09", "2024-01-05"), ("2024-01-15", "2024-01-10")])


if __name__ == "__main__":
    unittest.main()
