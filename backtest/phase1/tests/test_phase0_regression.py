"""Phase 0 회귀: 무변형(rules=None, 스캔 캐시 없음) 실행 = 저장된 기준선(swing_baseline.json + trades.csv) 핵심 지표 일치."""
import os
import unittest
from _p1common import BT
import data as D
import simulate as SIM
import metrics as M
import run_phase1 as P

HAVE = all(os.path.exists(os.path.join(D.CACHE_DIR, f"{c}.csv")) for c, _ in D.UNIVERSE) \
    and os.path.exists(os.path.join(BT, "results", "swing_baseline.json"))


@unittest.skipUnless(HAVE, "데이터 캐시/기준선 결과 없음")
class TestPhase0Regression(unittest.TestCase):
    def test_default_run_matches_baseline(self):
        uni, _ = D.load_universe(False)
        eq, tr, _ = SIM.run(uni)
        es = M.equity_stats(eq["equity"], eq["n_pos_day"])
        bench = __import__("run_swing_baseline").build_benchmark(eq.index, uni, False)[0]
        res = P.regression_check(es, M.trade_stats(tr), M.period_report(eq["equity"], tr, bench), tr)
        self.assertTrue(res["match"], res["diffs"])
        self.assertTrue(res["trades_csv_identical"])


if __name__ == "__main__":
    unittest.main()
