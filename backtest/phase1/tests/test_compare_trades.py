"""run_phase1.compare_trades: dtype 종류 불일치·inf 불일치 검출 (Codex Phase 1 2차 리뷰 minor 2건) + bool 값 불일치 시 크래시 없이 diff (3차 리뷰 minor)."""
import unittest
import numpy as np
import pandas as pd
import _p1common  # noqa: F401  (path 설정)
import run_phase1 as P


def _old(df):
    """old 는 실제와 같이 CSV 를 거친 형태로 만든다 (new_tr 쪽은 compare_trades 내부에서 직렬화)."""
    import io
    buf = io.StringIO(); df.to_csv(buf, index=False); buf.seek(0)
    return pd.read_csv(buf, dtype={"code": str})


class TestCompareTrades(unittest.TestCase):
    def base(self):
        return pd.DataFrame({"code": ["005930", "000660", "035420"], "hold_days": [3, 5, 7],
                             "pnl_pct": [1.5, -0.7, 2.25]})

    def test_identical(self):
        df = self.base()
        self.assertEqual(P.compare_trades(_old(df), df.copy()), [])

    def test_int_width_same_kind(self):
        df = self.base(); new = df.copy(); new["hold_days"] = new["hold_days"].astype("int32")
        old = _old(df); old["hold_days"] = old["hold_days"].astype("int64")
        self.assertEqual(P.compare_trades(old, new), [])

    def test_int_to_float_dtype_mismatch(self):
        df = self.base(); new = df.copy(); new["hold_days"] = new["hold_days"].astype(float)   # [3.0, 5.0, 7.0]
        d = P.compare_trades(_old(df), new)
        self.assertEqual([x[0] for x in d], ["trades.csv.hold_days dtype"])
        self.assertEqual(d[0][1:], ("float64", "int64"))

    def test_float_to_str_dtype_mismatch(self):
        df = self.base(); new = df.copy(); new["pnl_pct"] = ["a", "b", "c"]
        self.assertEqual([x[0] for x in P.compare_trades(_old(df), new)], ["trades.csv.pnl_pct dtype"])

    def test_inf_vs_finite(self):
        df = self.base(); df["pnl_pct"] = [1.5, np.inf, 2.25]
        new = df.copy(); new.loc[1, "pnl_pct"] = 3.0
        d = P.compare_trades(_old(df), new)
        self.assertEqual(len(d), 1); self.assertEqual(d[0][0], "trades.csv.pnl_pct")
        self.assertIn("max_rel_diff=inf", d[0][1]); self.assertIn("inf_mismatch=1", d[0][2])
        # 반대 방향 (old 유한, new inf)
        d = P.compare_trades(_old(new), df.copy())
        self.assertEqual(len(d), 1); self.assertIn("inf_mismatch=1", d[0][2])

    def test_inf_sign_mismatch(self):
        df = self.base(); df["pnl_pct"] = [1.5, np.inf, 2.25]
        new = df.copy(); new.loc[1, "pnl_pct"] = -np.inf
        d = P.compare_trades(_old(df), new)
        self.assertEqual(len(d), 1); self.assertIn("inf_mismatch=1", d[0][2])

    def test_same_inf_and_nan_positions_ok(self):
        df = self.base(); df["pnl_pct"] = [np.nan, np.inf, -np.inf]
        self.assertEqual(P.compare_trades(_old(df), df.copy()), [])

    def test_nan_position_mismatch(self):
        df = self.base(); new = df.copy(); new.loc[0, "pnl_pct"] = np.nan
        d = P.compare_trades(_old(df), new)
        self.assertEqual(len(d), 1); self.assertIn("nan_mismatch=1", d[0][2])

    def test_inf_diff_and_finite_diff_same_column(self):
        df = self.base(); df["pnl_pct"] = [1.5, np.inf, 2.25]
        new = df.copy(); new.loc[1, "pnl_pct"] = 3.0; new.loc[2, "pnl_pct"] = 2.5   # inf 차이 + 다른 행 유한 차이
        d = P.compare_trades(_old(df), new)
        self.assertEqual(len(d), 1); self.assertIn("inf_mismatch=1", d[0][2])
        self.assertIn("max_rel_diff=inf", d[0][1])
        # inf 차이를 없애면 유한 차이 단독으로도 잡혀야 함 (NaN 에 가려지지 않음)
        new.loc[1, "pnl_pct"] = np.inf
        d = P.compare_trades(_old(df), new)
        self.assertEqual(len(d), 1); self.assertIn("inf_mismatch=0", d[0][2])
        self.assertAlmostEqual(float(d[0][1].split("=")[1]), 0.25 / 2.25, places=3)

    def test_finite_within_rtol_ok(self):
        df = self.base(); new = df.copy(); new["pnl_pct"] = new["pnl_pct"] * (1 + 1e-12)
        self.assertEqual(P.compare_trades(_old(df), new), [])

    def test_bool_value_mismatch_no_crash(self):
        df = self.base(); df["flag"] = [True, True, False]
        new = df.copy(); new.loc[1, "flag"] = False
        d = P.compare_trades(_old(df), new)   # 예외 없이 diff 반환
        self.assertEqual(len(d), 1); self.assertEqual(d[0][0], "trades.csv.flag")
        self.assertEqual(d[0][1], "first_row=1: False != True"); self.assertEqual(d[0][2], "n_mismatch=1")

    def test_bool_single_true_vs_false(self):
        old = _old(pd.DataFrame({"flag": [True]})); new = pd.DataFrame({"flag": [False]})
        self.assertEqual(P._dtype_kind(old["flag"]), "bool")
        self.assertEqual(P.compare_trades(old, new), [("trades.csv.flag", "first_row=0: False != True", "n_mismatch=1")])

    def test_bool_identical_ok(self):
        df = self.base(); df["flag"] = [True, False, True]
        self.assertEqual(P.compare_trades(_old(df), df.copy()), [])


if __name__ == "__main__":
    unittest.main()
