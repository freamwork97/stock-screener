"""Phase 1 룰 순수 함수 단위 테스트: atr14 / V1 필터 / V2 레짐 / V3 사이징 / V5 서킷 보조함수."""
import math
import unittest
import numpy as np
import pandas as pd
from _p1common import synthetic, universe
import screen_5m as S
import signals as G
import rules as RL


def supertrend_internal_atr(d, n=14, mult=3.0):
    """screen_5m.supertrend(d, n) 출력에서 내부 ATR 을 역산할 수 있는 봉만 추출.
    i=0: st = hl2 + mult·atr / 상향 전환(c[i-1]<st[i-1], c[i]>st[i-1]): st = up[i] = hl2 − mult·atr /
    하향 전환(c[i-1]>st[i-1], c[i]<st[i-1]): st = dn[i] = hl2 + mult·atr."""
    st, _ = S.supertrend(d, n=n, mult=mult)
    hl2 = ((d["h"] + d["l"]) / 2).values; c = d["c"].values; s = st.values
    out = {0: (s[0] - hl2[0]) / mult}
    for i in range(1, len(d)):
        if c[i-1] < s[i-1] and c[i] > s[i-1]: out[i] = (hl2[i] - s[i]) / mult
        elif c[i-1] > s[i-1] and c[i] < s[i-1]: out[i] = (s[i] - hl2[i]) / mult
    return out


class TestATR14(unittest.TestCase):
    def test_matches_supertrend_internal_atr(self):
        uni = universe(max_n=8)
        n_chk = 0
        for code, (name, df) in uni.items():
            for end in (120, 200, 500, len(df)):
                if end > len(df): continue
                upto = df.iloc[:end]
                r = G.analyze_asof(upto, code, name)
                if r is None: continue
                d = upto.iloc[-G.LIVE_WINDOW:]
                ref = supertrend_internal_atr(d)
                atr_series = G.atr_wilder(d)
                for i, v in ref.items():           # 슈퍼트렌드 내부 ATR 과 봉 단위 대조
                    self.assertAlmostEqual(atr_series.iloc[i], v, delta=1e-6 * max(1.0, abs(v)))
                    n_chk += 1
                self.assertEqual(r["atr14"], float(atr_series.iloc[-1]))
        self.assertGreater(n_chk, 50)

    def test_atr14_asof_window_and_future_invariance(self):
        df = synthetic(500, seed=7)
        t = df.index[300]
        a = G.analyze_asof(G.slice_asof(df, t))["atr14"]
        fut = df.copy(); fut.loc[fut.index > t, ["h", "l", "c", "o"]] *= 3.0
        self.assertEqual(a, G.analyze_asof(G.slice_asof(fut, t))["atr14"])
        # 최근 200봉 창 기준 (창 밖 과거를 바꿔도 창 내부 TR 의 첫 값만 다르므로 창 기준 계산과 일치해야 함)
        self.assertEqual(a, float(G.atr_wilder(G.slice_asof(df, t).iloc[-200:]).iloc[-1]))


def sig(price=100.0, stop=95.0, tgt1=110.0, atr=1.0, **kw):
    return {"code": "X", "price": price, "stop": stop, "tgt1": tgt1, "tgt2": tgt1 * 1.1, "atr14": atr, "score": 1, **kw}


class TestStopCapFilter(unittest.TestCase):
    def test_stop_eff_structural_closer(self):
        r, why = RL.stop_cap_filter(sig(stop=97.0, atr=2.0, tgt1=110))   # 2ATR=4 → 96 < 97 → 구조적 유지
        self.assertIsNone(why); self.assertEqual(r["stop"], 97.0); self.assertEqual(r["stop_struct"], 97.0)
        self.assertAlmostEqual(r["rr"], 10 / 3)

    def test_stop_eff_capped_by_2atr(self):
        r, why = RL.stop_cap_filter(sig(stop=80.0, atr=2.5, tgt1=110))   # 2ATR=5 → 95 > 80
        self.assertIsNone(why); self.assertEqual(r["stop"], 95.0); self.assertAlmostEqual(r["stop_dist"], 0.05)
        self.assertAlmostEqual(r["rr"], 2.0)

    def test_dist_over_7pct_excluded(self):
        self.assertEqual(RL.stop_cap_filter(sig(stop=92.0, atr=4.0, tgt1=200))[1], "손절거리>7%")  # 8%
        r, why = RL.stop_cap_filter(sig(stop=93.0, atr=4.0, tgt1=200))                              # 정확히 7% → 통과
        self.assertIsNone(why); self.assertAlmostEqual(r["stop_dist"], 0.07)

    def test_rr_below_15_excluded(self):
        self.assertEqual(RL.stop_cap_filter(sig(stop=96.0, atr=5, tgt1=105.9))[1], "RR<1.5")      # RR 1.475
        self.assertIsNone(RL.stop_cap_filter(sig(stop=96.0, atr=5, tgt1=106.0))[1])              # RR 1.5 통과
        self.assertEqual(RL.stop_cap_filter(sig(stop=96.0, atr=5, tgt1=99.0))[1], "RR<1.5")       # tgt1 ≤ 신호가

    def test_invalid_stops_excluded(self):
        self.assertEqual(RL.stop_cap_filter(sig(stop=0.0))[1], "stop<=0")
        self.assertEqual(RL.stop_cap_filter(sig(stop=-5.0))[1], "stop<=0")
        self.assertEqual(RL.stop_cap_filter(sig(stop=101.0, atr=1.0))[1], "stop>=신호가")
        self.assertEqual(RL.stop_cap_filter(sig(atr=float("nan")))[1], "atr없음")

    def test_input_not_mutated(self):
        s = sig(stop=80.0, atr=2.5); before = dict(s)
        RL.stop_cap_filter(s)
        self.assertEqual(s, before)


def idx_df(closes, start="2024-01-01"):
    idx = pd.bdate_range(start, periods=len(closes), name="dt")
    c = np.asarray(closes, float)
    return pd.DataFrame({"o": c, "h": c, "l": c, "c": c, "v": 1.0}, index=idx)


class TestRegime(unittest.TestCase):
    def setUp(self):
        self.up = idx_df(np.linspace(100, 200, 100))                       # 꾸준한 상승: c > MA20 > MA60
        self.t = self.up.index[-1]

    def test_on(self):
        reg, st = RL.regime({"KOSPI": self.up, "KOSDAQ": self.up}, self.t)
        self.assertEqual(reg, "ON")
        self.assertAlmostEqual(st["KOSPI"]["ma20"], self.up["c"].iloc[-20:].mean())

    def test_caution_one_below_ma60(self):
        down = idx_df(np.linspace(200, 100, 100))
        self.assertEqual(RL.regime({"KOSPI": self.up, "KOSDAQ": down}, self.t)[0], "CAUTION")

    def test_reduced_above_ma60_below_ma20(self):
        c = np.r_[np.linspace(100, 200, 90), np.linspace(198, 180, 10)]   # 최근 조정: MA20 아래, MA60 위
        dip = idx_df(c)
        s = RL.index_state(dip, self.t)
        self.assertTrue(s["c"] < s["ma20"] and s["c"] > s["ma60"])
        self.assertEqual(RL.regime({"KOSPI": self.up, "KOSDAQ": dip}, self.t)[0], "REDUCED")

    def test_insufficient_data_is_caution(self):
        short = idx_df(np.linspace(100, 200, 59), start=str((self.t - pd.tseries.offsets.BDay(58)).date()))
        self.assertIsNone(RL.index_state(short, self.t))
        self.assertEqual(RL.regime({"KOSPI": self.up, "KOSDAQ": short}, self.t)[0], "CAUTION")

    def test_uses_asof_only(self):
        t = self.up.index[70]
        a = RL.regime({"KOSPI": self.up, "KOSDAQ": self.up}, t)
        crash = self.up.copy(); crash.loc[crash.index > t, "c"] = 1.0  # t 이후 폭락 — 판정 불변이어야
        b = RL.regime({"KOSPI": crash, "KOSDAQ": crash}, t)
        self.assertEqual(a, b)
        self.assertEqual(a[1]["KOSPI"]["asof"], str(t.date()))

    def test_index_missing_t_uses_last_before(self):
        t = self.up.index[80]
        gap = self.up.drop(t)
        self.assertEqual(RL.index_state(gap, t)["asof"], str(self.up.index[79].date()))


class TestRiskSizing(unittest.TestCase):
    E = 10_000_000; CAP = 2_000_000

    def test_35pct_gives_20pct(self):
        amt = RL.risk_order_amount(self.E, 100.0, 96.5, 0.007, cap=math.inf, cash=math.inf)
        self.assertAlmostEqual(amt / self.E, 0.20)          # 0.7 / 3.5
        self.assertAlmostEqual(RL.risk_order_amount(self.E, 100.0, 96.5, 0.007, self.CAP, math.inf), self.CAP)

    def test_7pct_gives_10pct(self):
        self.assertAlmostEqual(RL.risk_order_amount(self.E, 100.0, 93.0, 0.007, self.CAP, math.inf) / self.E, 0.10)

    def test_cap_and_cash(self):
        self.assertEqual(RL.risk_order_amount(3 * self.E, 100.0, 96.5, 0.007, self.CAP, math.inf), self.CAP)  # 6M → 캡 2M
        self.assertEqual(RL.risk_order_amount(self.E, 100.0, 93.0, 0.007, self.CAP, 300_000.0), 300_000.0)
        self.assertAlmostEqual(RL.risk_order_amount(self.E, 100.0, 98.0, 0.0035, self.CAP, math.inf), 1_750_000)  # half 모드
        self.assertEqual(RL.risk_order_amount(self.E, 100.0, 101.0, 0.007, self.CAP, math.inf), self.CAP)  # 갭다운 → 상한


class TestCircuitHelpers(unittest.TestCase):
    def test_mdd_mode_hysteresis(self):
        seq = [(-0.02, "normal"), (-0.081, "half"), (-0.05, "half"), (-0.121, "halt"), (-0.10, "half"),
               (-0.04, "half"), (-0.039, "normal"), (-0.07, "normal"), (-0.08, "half")]
        m = "normal"
        for dd, want in seq:
            m = RL.next_mdd_mode(m, dd)
            self.assertEqual(m, want, dd)

    def test_prev_week_return(self):
        dates = list(pd.bdate_range("2024-01-01", "2024-01-12"))     # 1/1(월)~1/12(금)
        eqs = [100, 101, 102, 103, 104, 104, 103, 100, 99, 95]
        # 1/15(월) 스캔: 직전 주 = 1/8~1/12, 기준 = 1/5 종가 104 → 95/104 − 1
        self.assertAlmostEqual(RL.prev_week_return(dates, eqs, pd.Timestamp("2024-01-15"), 100), 95 / 104 - 1)
        # 1/8 스캔: 직전 주 = 첫 주 → 기준 = 초기자본
        self.assertAlmostEqual(RL.prev_week_return(dates[:5], eqs[:5], pd.Timestamp("2024-01-08"), 100), 0.04)
        # 직전 주에 거래일 없음 → 0
        self.assertEqual(RL.prev_week_return(dates, eqs, pd.Timestamp("2024-01-22"), 100), 0.0)


if __name__ == "__main__":
    unittest.main()
