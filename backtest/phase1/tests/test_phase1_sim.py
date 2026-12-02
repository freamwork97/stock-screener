"""Phase 1 시뮬 경로 테스트: V4 부분청산(절반·본전 이동·합산 pnl) / V5 트레일링 / 미래참조 (레짐·ATR·서킷 포함 prefix 불변)."""
import math
import unittest
import numpy as np
import pandas as pd
from _p1common import universe, synthetic
import data as D
import simulate as SIM
import signals as G
import rules as RL


def bars(path, n_pre=10, base=100.0):
    """월요일 시작 달력. n_pre 일 평탄(base) 후 path=[(o,h,l,c), ...]."""
    rows = [(base, base, base, base)] * n_pre + list(path) + [(path[-1][3],) * 4] * 5
    idx = pd.bdate_range("2024-01-01", periods=len(rows), name="dt")
    df = pd.DataFrame(rows, columns=["o", "h", "l", "c"], index=idx, dtype=float); df["v"] = 1.0
    return df


def run_fake(a_df, sig, rules):
    uni = {"AAA": ("A", a_df), "BBB": ("B", bars([(50, 50, 50, 50)], n_pre=len(a_df) - 6, base=50))}
    cal = SIM.trading_calendar(uni)
    D_, t_sig = [x for x in SIM.week_first_days(cal) if x[0] == a_df.index[10]][0]
    orig = SIM.scan_asof

    def fake_scan(universe_data, t, exclude=()):
        if t != t_sig: return []
        return [{"code": "AAA", "score": 1, "setup": ["돌파"], "tags": [], **sig}]
    SIM.scan_asof = fake_scan
    try:
        return SIM.run(uni, rules=rules)
    finally:
        SIM.scan_asof = orig


SIG = {"price": 100.0, "stop": 95.0, "tgt1": 110.0, "tgt2": 120.0, "atr14": 5.0}


class TestPartialExit(unittest.TestCase):
    def test_half_then_breakeven(self):
        # 진입일(idx10, 월) o=100 → D+1 고가 111 ≥ tgt1 → 절반 110 청산 → D+2 저가 99 ≤ 본전 → 본전손절
        a = bars([(100, 101, 99, 100), (105, 111, 104, 108), (100.5, 101, 99, 100)])
        eq, tr, _ = run_fake(a, SIG, {"stop_cap": True, "risk_frac": RL.RISK_FRAC, "partial": True})
        self.assertEqual(len(tr), 1)
        t = tr.iloc[0]
        buy = 100 * (1 + SIM.SLIP_BUY)
        budget = RL.risk_order_amount(SIM.INITIAL_CAPITAL, buy, 95.0, RL.RISK_FRAC, SIM.INITIAL_CAPITAL * SIM.SLOT_FRACTION, SIM.INITIAL_CAPITAL)
        sh = math.floor(budget / (buy * (1 + SIM.BUY_FEE)))
        cost = sh * buy * (1 + SIM.BUY_FEE)
        half = sh // 2
        be = cost / sh
        self.assertEqual(t["shares"], sh)
        self.assertEqual(t["partial_shares"], half); self.assertEqual(t["final_shares"], sh - half)
        self.assertTrue(t["partial"]); self.assertEqual(str(t["partial_date"]), str(a.index[11].date()))
        self.assertEqual(t["partial_fill"], 110.0)
        self.assertEqual(t["reason"], "본전손절"); self.assertAlmostEqual(t["exit_fill"], round(be, 2))
        self.assertAlmostEqual(t["stop_final"], round(be, 2))
        p1 = SIM._sell_proceeds(half, 110.0); p2 = SIM._sell_proceeds(sh - half, be)
        self.assertAlmostEqual(t["pnl"], p1 + p2 - cost, places=6)
        self.assertAlmostEqual(t["ret_pct"], ((p1 + p2) / cost - 1) * 100, places=9)
        self.assertEqual(t["hold_days"], 3)
        self.assertAlmostEqual(eq["equity"].iloc[-1], SIM.INITIAL_CAPITAL + t["pnl"], places=4)
        # 부분청산일 종가 평가: 현금(부분 회수 포함) + 잔량 × 종가
        d1 = a.index[11]
        self.assertAlmostEqual(eq.at[d1, "equity"], SIM.INITIAL_CAPITAL - cost + p1 + (sh - half) * 108, places=4)

    def test_remainder_hits_tgt2(self):
        a = bars([(100, 101, 99, 100), (105, 111, 104, 108), (115, 121, 114, 120)])
        _, tr, _ = run_fake(a, SIG, {"stop_cap": True, "partial": True})
        self.assertEqual(tr.iloc[0]["reason"], "목표2"); self.assertEqual(tr.iloc[0]["exit_fill"], 120.0)

    def test_single_share_full_exit(self):
        k = 1_500_000.0
        a = bars([(k, k * 1.01, k * 0.99, k), (k, k * 1.11, k, k * 1.05)], base=k)
        s = {"price": k, "stop": k * 0.95, "tgt1": k * 1.10, "tgt2": k * 1.2, "atr14": k * 0.05}
        _, tr, _ = run_fake(a, s, {"stop_cap": True, "partial": True})
        t = tr.iloc[0]
        self.assertEqual(t["shares"], 1); self.assertFalse(t["partial"]); self.assertEqual(t["reason"], "목표")

    def test_stop_priority_over_target_same_day(self):
        a = bars([(100, 101, 99, 100), (100, 111, 94, 100)])
        _, tr, _ = run_fake(a, SIG, {"stop_cap": True, "partial": True})
        self.assertEqual(tr.iloc[0]["reason"], "손절"); self.assertFalse(tr.iloc[0]["partial"])


class TestTrailing(unittest.TestCase):
    def test_trailing_after_1R_next_day(self):
        s = {**SIG, "tgt1": 130.0, "tgt2": 140.0}
        # r1 = 100.1 + 5.1 = 105.2. D+1 고가 106 → 트레일 96 (D+2부터). D+1 저가 95.5 는 기존 손절 95 위 → 유지
        a = bars([(100, 101, 99, 100), (101, 106, 95.5, 104), (104, 108, 97, 106), (99, 100, 97.5, 98)])
        _, tr, _ = run_fake(a, s, {"stop_cap": True, "trailing": True})
        t = tr.iloc[0]
        self.assertEqual(t["reason"], "트레일링")
        self.assertEqual(str(t["exit_date"]), str(a.index[13].date()))
        self.assertEqual(t["exit_fill"], 98.0)                 # 108 − 2×5
        self.assertTrue(t["trail_on"])

    def test_trailing_gap_fills_at_open(self):
        s = {**SIG, "tgt1": 130.0, "tgt2": 140.0}
        a = bars([(100, 101, 99, 100), (101, 108, 100, 107), (96, 97, 95.5, 96)])   # 트레일 98, 시가 96 갭
        _, tr, _ = run_fake(a, s, {"stop_cap": True, "trailing": True})
        self.assertEqual(tr.iloc[0]["reason"], "트레일링"); self.assertEqual(tr.iloc[0]["exit_fill"], 96.0)

    def test_max_hold_15(self):
        s = {**SIG, "tgt1": 130.0, "tgt2": 140.0}
        a = bars([(100, 101, 99, 100)] * 20)
        _, tr, _ = run_fake(a, s, {"stop_cap": True, "max_hold": 15})
        self.assertEqual(tr.iloc[0]["reason"], "시간청산"); self.assertEqual(tr.iloc[0]["hold_days"], 15)


V5 = {"stop_cap": True, "regime": True, "risk_frac": RL.RISK_FRAC, "partial": True, "max_hold": 15,
      "weekly_cb": RL.WEEKLY_CB, "mdd_cb": True, "trailing": True}


class TestNoLookaheadPhase1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.uni = dict(list(universe().items())[:15])
        cal = SIM.trading_calendar(cls.uni)
        try:
            cls.idx = {"KOSPI": D.load_symbol("KOSPI"), "KOSDAQ": D.load_symbol("KOSDAQ")}
        except Exception:
            cls.idx = {"KOSPI": synthetic(len(cal), seed=11).set_axis(cal), "KOSDAQ": synthetic(len(cal), seed=12).set_axis(cal)}

    def test_v5_prefix_invariant(self):
        """레짐·ATR·서킷·트레일링 포함 V5: T 까지 자른 데이터(종목·지수 모두) 시뮬 = 전체 시뮬 (T 이전)."""
        cal = SIM.trading_calendar(self.uni)
        T = cal[len(cal) // 2]
        trunc = {c: (n, df[df.index <= T]) for c, (n, df) in self.uni.items()}
        idx_t = {k: v[v.index <= T] for k, v in self.idx.items()}
        eq_f, tr_f, sc_f = SIM.run(self.uni, rules=V5, index_data=self.idx)
        eq_t, tr_t, sc_t = SIM.run(trunc, rules=V5, index_data=idx_t)
        pd.testing.assert_series_equal(eq_f.loc[eq_f.index < T, "equity"], eq_t.loc[eq_t.index < T, "equity"])
        key = ["code", "entry_date", "exit_date", "reason", "ret_pct", "partial", "trail_on"]
        ff = tr_f[pd.to_datetime(tr_f["exit_date"]) < T][key].reset_index(drop=True)
        tt = tr_t[(pd.to_datetime(tr_t["exit_date"]) < T) & (tr_t["reason"] != "기간종료")][key].reset_index(drop=True)
        self.assertGreater(len(ff), 0)
        pd.testing.assert_frame_equal(ff, tt)
        ks = ("regime", "cap", "prev_week_ret", "weekly_cb", "dd", "mdd_mode", "picks", "rejected")
        a = [{k: s.get(k) for k in ks} for s in sc_f if pd.Timestamp(s["scan_day"]) <= T]
        b = [{k: s.get(k) for k in ks} for s in sc_t if pd.Timestamp(s["scan_day"]) <= T]
        self.assertEqual(a, b)

    def test_regime_unchanged_by_future_index(self):
        cal = SIM.trading_calendar(self.uni)
        for t in cal[[100, 400, 900]]:
            bad = {k: v.assign(c=np.where(v.index > t, v["c"] * 0.3, v["c"])) for k, v in self.idx.items()}
            self.assertEqual(RL.regime(self.idx, t), RL.regime(bad, t))

    def test_scan_cache_equivalent(self):
        sub = dict(list(self.uni.items())[:8])
        cache = {}
        for rules in (None, V5):
            a = SIM.run(sub, rules=rules, index_data=self.idx)
            b = SIM.run(sub, rules=rules, index_data=self.idx, scan_cache=cache)
            pd.testing.assert_frame_equal(a[0], b[0]); pd.testing.assert_frame_equal(a[1], b[1])


if __name__ == "__main__":
    unittest.main()
