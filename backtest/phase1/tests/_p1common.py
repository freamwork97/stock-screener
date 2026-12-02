"""phase1 테스트 공용: backtest/tests/_common 재사용 + phase1/ 를 path 에 올림."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
P1 = os.path.dirname(HERE)
BT = os.path.dirname(P1)
for p in (os.path.join(BT, "tests"), P1, BT):
    if p not in sys.path: sys.path.insert(0, p)
from _common import synthetic, universe, same_result  # noqa: E402,F401
__all__ = ["synthetic", "universe", "same_result", "BT", "P1"]
