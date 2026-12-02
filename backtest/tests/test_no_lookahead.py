"""미래참조 차단: t 이후 데이터를 늘리거나 바꿔도 t 시점 신호/시뮬 결과가 변하지 않아야 한다."""
import unittest
import numpy as np
import pandas as pd
from _common import universe, same_result
import signals as G
import simulate as SIM


def corrupt_after(df, t, seed=0):
    """t 이후 행을 무작위 값으로 오염 (+ 행을 더 붙임)."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    m = out.index > t
    for col in ("o", "h", "l", "c"):
        out.loc[m, col] = out.loc[m, col] * rng.uniform(0.3, 3.0, m.sum())
    out.loc[m, "v"] = out.loc[m, "v"] * rng.uniform(0, 10, m.sum())
    extra_idx = pd.bdate_range(out.index[-1] + pd.Timedelta(days=1), periods=30, name="dt")
    extra = pd.DataFrame({c: out[c].iloc[-1] * 5 for c in out.columns}, index=extra_idx)
    return pd.concat([out, extra])


class TestNoLookahead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.uni = universe()

    def test_slice_never_includes_future(self):
        for code, (_, df) in list(self.uni.items())[:10]:
            for t in df.index[[pos for pos in (70, 300, 900, len(df) - 1) if 0 <= pos < len(df)]]:
                s = G.slice_asof(df, t)
                self.assertEqual(s.index[-1], t)
                self.assertTrue((s.index <= t).all())

    def test_signal_unchanged_by_future_data(self):
        n = 0
        for k, (code, (name, df)) in enumerate(self.uni.items()):
            for pos in (80, 250, 600, len(df) - 40):
                if pos >= len(df): continue
                t = df.index[pos]
                base = G.analyze_asof(G.slice_asof(df, t), code, name)
                grown = G.analyze_asof(G.slice_asof(df.iloc[:pos + 1 + 20], t), code, name)
                bad = G.analyze_asof(G.slice_asof(corrupt_after(df, t, k), t), code, name)
                self.assertTrue(same_result(base, grown), f"{code} {t}")
                self.assertTrue(same_result(base, bad), f"{code} {t}")
                n += 1
        self.assertGreater(n, 100)

    def test_scan_unchanged_by_future_data(self):
        t = pd.Timestamp(list(self.uni.values())[0][1].index[500])
        a = G.scan_asof(self.uni, t)
        corrupted = {c: (n, corrupt_after(df, t, i)) for i, (c, (n, df)) in enumerate(self.uni.items())}
        b = G.scan_asof(corrupted, t)
        self.assertEqual([r["code"] for r in a], [r["code"] for r in b])
        for x, y in zip(a, b):
            self.assertTrue(same_result(x, y))

    def test_simulation_prefix_invariant(self):
        """T 까지 자른 데이터로 돌린 시뮬과 전체 데이터 시뮬은 T 이전 구간이 완전히 같아야 한다."""
        sub = dict(list(self.uni.items())[:15])
        cal = SIM.trading_calendar(sub)
        T = cal[len(cal) // 2]
        trunc = {c: (n, df[df.index <= T]) for c, (n, df) in sub.items()}
        eq_f, tr_f, _ = SIM.run(sub)
        eq_t, tr_t, _ = SIM.run(trunc)
        # 자본곡선: T 직전일까지 동일 (T 당일은 종료 청산 반영이라 제외)
        a = eq_f.loc[eq_f.index < T, "equity"]; b = eq_t.loc[eq_t.index < T, "equity"]
        pd.testing.assert_series_equal(a, b)
        key = ["code", "entry_date", "exit_date", "reason", "ret_pct"]
        ff = tr_f[pd.to_datetime(tr_f["exit_date"]) < T][key].reset_index(drop=True)
        tt = tr_t[(pd.to_datetime(tr_t["exit_date"]) < T) & (tr_t["reason"] != "기간종료")][key].reset_index(drop=True)
        self.assertGreater(len(ff), 0)
        pd.testing.assert_frame_equal(ff, tt)


if __name__ == "__main__":
    unittest.main()
