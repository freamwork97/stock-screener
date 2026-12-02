"""원본 swing_daily.analyze 와 as-of 복제본(signals.analyze_asof)의 동등성."""
import unittest
import numpy as np
from _common import universe, same_result, synthetic
import swing_daily as SW
import screen_5m as S
import signals as G


class TestAnalyzeEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.uni = universe()

    def _check(self, fast):
        G.USE_FAST_SUPERTREND = fast
        n = 0
        for code, (name, df) in self.uni.items():
            for end in (70, 120, 199, 200, 201, 400, 777, len(df) - 1, len(df)):
                if end > len(df): continue
                upto = df.iloc[:end]
                orig = SW.analyze(code, name, upto.iloc[-200:])   # 라이브 입력 = 최근 200봉
                mine = G.analyze_asof(upto, code, name)
                # 원본 필드만 비교 (atr14 는 Phase 1 신규 필드 — phase1 tests 에서 슈퍼트렌드 내부 ATR 과 대조)
                self.assertTrue(same_result(orig, mine, keys=set(orig) if orig else None), f"{code} end={end} fast={fast}\n{orig}\n{mine}")
                n += 1
        self.assertGreater(n, 100)

    def test_equivalence_fast_supertrend(self):
        self._check(True)

    def test_equivalence_reference_supertrend(self):
        self._check(False)

    def tearDown(self):
        G.USE_FAST_SUPERTREND = True

    def test_supertrend_port_bit_identical(self):
        for code, (_, df) in list(self.uni.items())[:20]:
            for end in (70, 200, len(df)):
                d = df.iloc[max(0, end - 200):end]
                a, b = S.supertrend(d), G.supertrend_fast(d)
                self.assertTrue(np.array_equal(a[0].values, b[0].values, equal_nan=True), code)
                self.assertTrue((a[1].values == b[1].values).all(), code)

    def test_warmup(self):
        df = synthetic(100)
        self.assertIsNone(G.analyze_asof(df.iloc[:69]))
        self.assertIsNotNone(G.analyze_asof(df.iloc[:70]))


if __name__ == "__main__":
    unittest.main()
