"""phase3 테스트 공용: backtest/tests/_common 재사용 + phase1/, phase2/, phase2/tests(가짜 스캔 헬퍼), phase3/ 를 path 에 올림."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
P3 = os.path.dirname(HERE)
BT = os.path.dirname(P3)
for p in (os.path.join(BT, "tests"), os.path.join(BT, "phase1"), os.path.join(BT, "phase2"), os.path.join(BT, "phase2", "tests"), P3, BT):
    if p not in sys.path: sys.path.insert(0, p)
from _common import synthetic, universe  # noqa: E402,F401
__all__ = ["synthetic", "universe", "BT", "P3"]
