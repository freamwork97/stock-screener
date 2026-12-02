#!/usr/bin/env python3
"""shadow_x1 테스트 — 네트워크 없이 (run_all/fetch/get_regime 목), 임시 SHADOW_STATE_PATH.
실 shadow_state.json / swing_state.json 은 테스트 전후 md5(또는 부재)가 같아야 한다.
Usage: python3 tests_shadow/test_shadow_x1.py"""
import builtins, contextlib, hashlib, importlib, io, json, os, sys, tempfile, unittest
from datetime import datetime
from unittest import mock
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
REAL_FILES = [os.path.join(BASE, f) for f in ("shadow_state.json", "swing_state.json")]

_MD5_OPEN = builtins.open   # 가드 설치 전 원본 — 실 파일 md5 는 테스트 하네스 자신의 읽기

def md5s():
    out = {}
    for p in REAL_FILES:
        if os.path.exists(p):
            with _MD5_OPEN(p, "rb") as f:
                out[p] = hashlib.md5(f.read()).hexdigest()
        else:
            out[p] = None
    return out

BEFORE = md5s()   # 가드/shadow_x1 import 전에 찍는다

# --- 라이브 상태 접근 가드 (shadow_x1 import 전에 설치 → import 시점 접근도 잡는다) ---
LIVE = os.path.join(BASE, "swing_state.json")
LIVE_REAL = {os.path.realpath(LIVE), os.path.realpath(LIVE + ".tmp")}
ATTEMPTS = []   # 접근 시도 기록 — 예외가 어딘가에서 삼켜져도 tearDown 에서 잡힌다

class LiveStateAccess(BaseException):
    """except Exception 에 걸리지 않도록 BaseException 파생."""

def _is_live(file):
    if not isinstance(file, (str, bytes, os.PathLike)):
        return False   # fd 등
    f = os.fsdecode(os.fspath(file))
    return "swing_state" in os.path.basename(f) or os.path.realpath(f) in LIVE_REAL

_real_open, _real_io_open, _real_os_open = builtins.open, io.open, os.open
def _guard(real):
    def guarded(file, *a, **k):
        if _is_live(file):
            ATTEMPTS.append(os.fsdecode(os.fspath(file)))
            raise LiveStateAccess(f"live state access: {file}")
        return real(file, *a, **k)
    return guarded
builtins.open, io.open, os.open = _guard(_real_open), _guard(_real_io_open), _guard(_real_os_open)

X = importlib.import_module("shadow_x1")
IMPORT_ATTEMPTS = list(ATTEMPTS)
KST = X.KST

def reg(name, cap):
    return {"regime": name, "cap": cap, "asof": "2026-11-06", "data_ok": True,
            "indices": {k: {"close": 100.0, "ma20": 99.0, "ma60": 98.0} for k in ("KOSPI", "KOSDAQ")}}

def cand(code, score, price=10000.0, tgt1=11000.0, stop=9500.0):
    return {"code": code, "name": f"종목{code}", "price": price, "score": score,
            "tags": [f"t{i}" for i in range(8)], "setup": ["돌파"],
            "stop": stop, "tgt1": tgt1, "tgt2": tgt1 * 1.1}

def bars(day, highs, lows):
    idx = pd.date_range(f"{day} 09:00", periods=len(highs), freq="min")
    return pd.DataFrame({"o": lows, "h": highs, "l": lows, "c": lows, "v": [1] * len(highs)}, index=idx)


class ShadowBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "shadow_state.json")
        self.patches = [mock.patch.dict(os.environ, {"SHADOW_STATE_PATH": self.path})]
        for p in self.patches: p.start()
        self.assertEqual(X.state_path(), self.path)

    def tearDown(self):
        for p in reversed(self.patches): p.stop()
        self.tmp.cleanup()
        attempts = ATTEMPTS[:]; ATTEMPTS.clear()
        self.assertEqual(attempts, [], "live state access attempted")

    def write_state(self, st):
        with _real_open(self.path, "w") as f:
            json.dump(st, f, ensure_ascii=False)

    def read_state(self):
        with _real_open(self.path) as f:
            return json.load(f)

    def run_mode(self, fn, now, regime=None, results=None, fetch=None):
        out = io.StringIO()
        with mock.patch.object(X, "now_kst", return_value=now), \
             mock.patch.object(X.R, "get_regime", return_value=regime) as g, \
             mock.patch.object(X.SW, "run_all", return_value=results) as ra, \
             mock.patch.object(X.S, "fetch", side_effect=fetch) as f, \
             contextlib.redirect_stdout(out):
            fn()
        self.calls = {"get_regime": g.call_count, "run_all": ra.call_count, "fetch": f.call_count}
        return out.getvalue().splitlines()


MON = datetime(2026, 11, 9, 8, 30, tzinfo=KST)

class TestWeekly(ShadowBase):
    def test_x1_drops_degenerate_and_next_rank_fills(self):
        res = [cand("A", 20, tgt1=9000.0),      # tgt1 < price → 제외
               cand("B", 19),
               cand("C", 18, tgt1=10000.0),     # 경계 tgt1 == price → 제외
               cand("D", 17), cand("E", 16), cand("F", 15),
               cand("G", 14), cand("H", 13, tgt1=float("nan")),  # 픽 범위 밖 NaN (eligible 집계에만)
               cand("Z", 1, tgt1=5000.0)]       # 픽 범위 밖 퇴화 (eligible 집계에만)
        out = self.run_mode(X.weekly, MON, reg("ON", None), res)
        st = self.read_state()
        self.assertEqual([p["code"] for p in st["positions"]], ["B", "D", "E", "F", "G"])
        self.assertIn("SHADOW_WEEKLY_PICKS 5 (open slots now 5/5)", out)
        self.assertEqual(out[0].split()[0:2], ["REGIME", "ON"])
        self.assertIn("SHADOW_FILTER degenerate_in_pick_range=2 (eligible 4 / all candidates 4 of 9)", out)
        # 라이브와 같은 필드
        p = st["positions"][0]
        self.assertEqual(p["entry_ref"], 10000.0); self.assertEqual(p["tp"], 11000.0)
        self.assertEqual(p["sl"], 9500.0); self.assertEqual(p["tp_pct"], 10.0); self.assertEqual(p["sl_pct"], -5.0)
        self.assertEqual(len(p["tags"]), 6); self.assertEqual(p["status"], "open")
        self.assertEqual(p["picked_date"], "2026-11-09")
        self.assertTrue(any(l.startswith("- 종목B(B) 기준가 10,000원 | 익절 11,000원(+10.0%) | "
                                         "손절 9,500원(-5.0%) | 2차목표 12,100원 | 돌파") for l in out))

    def test_nan_inside_cap_excluded_and_next_rank_fills(self):
        res = [cand("A", 20), cand("B", 19, tgt1=float("nan")),   # 2위 NaN → 상한 경쟁 안쪽
               cand("C", 18), cand("D", 17), cand("E", 16), cand("F", 15), cand("G", 14)]
        out = self.run_mode(X.weekly, MON, reg("ON", None), res)
        self.assertEqual([p["code"] for p in self.read_state()["positions"]], ["A", "C", "D", "E", "F"])
        self.assertIn("SHADOW_FILTER degenerate_in_pick_range=1 (eligible 1 / all candidates 1 of 7)", out)

    def test_pick_range_underfilled(self):
        # 픽이 상한(5)을 못 채움: 마지막 픽(C) 뒤의 퇴화 D 는 범위 밖
        res = [cand("A", 9), cand("B", 8, tgt1=9000.0), cand("C", 7), cand("D", 6, tgt1=9000.0)]
        out = self.run_mode(X.weekly, MON, reg("ON", None), res)
        self.assertEqual([p["code"] for p in self.read_state()["positions"]], ["A", "C"])
        self.assertIn("SHADOW_FILTER degenerate_in_pick_range=1 (eligible 2 / all candidates 2 of 4)", out)

    def test_pick_range_excludes_held_degenerate(self):
        # 보유 중인 퇴화 H 는 E 에 없음 → eligible/범위 집계에서 빠지고 all 에만
        self.write_state({"positions": [{"code": "H", "status": "open"}], "history": []})
        res = [cand("H", 9, tgt1=9000.0), cand("A", 8), cand("B", 7, tgt1=9000.0), cand("C", 6)]
        out = self.run_mode(X.weekly, MON, reg("CAUTION", 2), res)
        self.assertIn("SHADOW_FILTER degenerate_in_pick_range=1 (eligible 1 / all candidates 2 of 4)", out)

    def test_regime_cap_reduced_and_caution(self):
        res = [cand("A", 9, tgt1=9000.0)] + [cand(c, 8 - i) for i, c in enumerate("BCDEF")]
        out = self.run_mode(X.weekly, MON, reg("REDUCED", 3), res)
        self.assertEqual([p["code"] for p in self.read_state()["positions"]], ["B", "C", "D"])
        self.assertIn("SHADOW_WEEKLY_PICKS 3 (open slots now 3/5)", out)
        self.assertIn("SHADOW_FILTER degenerate_in_pick_range=1 (eligible 1 / all candidates 1 of 6)", out)
        os.remove(self.path)
        out = self.run_mode(X.weekly, MON, reg("CAUTION", 2), res)
        self.assertEqual([p["code"] for p in self.read_state()["positions"]], ["B", "C"])
        self.assertIn("SHADOW_WEEKLY_PICKS 2 (open slots now 2/5)", out)

    def test_excludes_held_and_recent_closed_shadow_book(self):
        self.write_state({"positions": [{"code": "B", "name": "b", "status": "open"}],
                          "history": [{"code": "C", "closed_date": "2026-10-26"},   # 14일 → 제외
                                      {"code": "D", "closed_date": "2026-10-25"}]})  # 15일 → 허용
        res = [cand("B", 9), cand("C", 8), cand("D", 7), cand("E", 6)]
        out = self.run_mode(X.weekly, MON, reg("CAUTION", 2), res)
        codes = [p["code"] for p in self.read_state()["positions"]]
        self.assertEqual(codes, ["B", "D", "E"])
        self.assertIn("SHADOW_WEEKLY_PICKS 2 (open slots now 3/5)", out)

    def test_full_book_quiet(self):
        self.write_state({"positions": [{"code": c, "status": "open"} for c in "ABCDE"], "history": []})
        out = self.run_mode(X.weekly, MON, reg("ON", None), [cand("F", 1)])
        self.assertEqual(out, ["SHADOW_NO_NEW_PICKS (5 positions still open)"])
        self.assertEqual(self.calls["run_all"], 0); self.assertEqual(self.calls["get_regime"], 0)

    def test_all_degenerate(self):
        out = self.run_mode(X.weekly, MON, reg("ON", None), [cand("A", 1, tgt1=9000.0)])
        self.assertIn("SHADOW_NO_NEW_PICKS (no eligible candidates)", out)
        self.assertIn("SHADOW_FILTER degenerate_in_pick_range=1 (eligible 1 / all candidates 1 of 1)", out)
        self.assertFalse(os.path.exists(self.path))
        # 픽 없음: 범위 = E 의 앞 n_new(=2) 개
        res = [cand(c, 9 - i, tgt1=9000.0) for i, c in enumerate("ABCD")]
        out = self.run_mode(X.weekly, MON, reg("CAUTION", 2), res)
        self.assertIn("SHADOW_FILTER degenerate_in_pick_range=2 (eligible 4 / all candidates 4 of 4)", out)
        self.assertFalse(os.path.exists(self.path))

    def test_no_data(self):
        self.assertEqual(self.run_mode(X.weekly, MON, reg("ON", None), []), ["SHADOW_NO_DATA"])


OPEN_T = datetime(2026, 11, 10, 11, 0, tzinfo=KST)   # 화요일 장중

def pos(code, entry=10000.0, tp=11000.0, sl=9500.0):
    return {"code": code, "name": f"종목{code}", "status": "open", "picked_date": "2026-11-09",
            "entry_ref": entry, "tp": tp, "sl": sl, "tgt2": 12100.0, "tp_pct": 10.0, "sl_pct": -5.0,
            "setup": ["돌파"], "score": 9, "tags": []}

class TestMonitor(ShadowBase):
    def test_tp_sl_stop_first_and_history(self):
        self.write_state({"positions": [pos("TP"), pos("SL"), pos("BOTH"), pos("NONE"), pos("ERR"), pos("OLD")],
                          "history": [{"code": "X", "close_reason": "익절"}]})
        frames = {
            "TP":   bars("2026-11-10", [10500, 11000], [9800, 9900]),
            "SL":   bars("2026-11-10", [10200, 10100], [9600, 9500]),
            "BOTH": bars("2026-11-10", [11500], [9400]),           # 동시 → 손절 우선
            "NONE": bars("2026-11-10", [10900], [9501]),
            "OLD":  bars("2026-11-09", [20000], [1]),             # 전일 봉만 → 무시
        }
        def fetch(code):
            if code == "ERR": raise RuntimeError("boom")             # 해당 종목만 건너뜀
            return code, ("n", frames[code]), None
        out = self.run_mode(X.monitor, OPEN_T, fetch=fetch)
        self.assertEqual(out[0], "SHADOW_ALERTS 3")
        self.assertIn("- [익절] 종목TP(TP) 익절가 11,000원 도달 (기준가 10,000원 대비 +10.0%)", out)
        self.assertIn("- [손절] 종목SL(SL) 손절가 9,500원 도달 (기준가 10,000원 대비 -5.0%)", out)
        self.assertIn("- [손절] 종목BOTH(BOTH) 손절가 9,500원 도달 (기준가 10,000원 대비 -5.0%)", out)
        self.assertEqual(out[-1], "섀도우 누적 기록: 청산 4건 (익절 2 / 손절 2), 익절 비율 50.0%")
        st = self.read_state()
        status = {p["code"]: p["status"] for p in st["positions"]}
        self.assertEqual(status, {"TP": "closed", "SL": "closed", "BOTH": "closed",
                                  "NONE": "open", "ERR": "open", "OLD": "open"})
        h = st["history"][1:]
        self.assertEqual([x["code"] for x in h], ["TP", "SL", "BOTH"])
        self.assertEqual(h[0], {"code": "TP", "name": "종목TP", "picked_date": "2026-11-09",
                                "entry_ref": 10000.0, "tp": 11000.0, "sl": 9500.0, "close_reason": "익절",
                                "close_price": 11000.0, "ret_pct": 10.0, "closed_date": "2026-11-10"})
        # 이어서 재실행: 남은 3개 무알림
        frames["NONE"] = bars("2026-11-10", [10000], [9900])
        out = self.run_mode(X.monitor, OPEN_T, fetch=fetch)
        self.assertEqual(out, ["SHADOW_NO_ALERTS (3 open)"])

    def test_closed_and_empty(self):
        self.assertEqual(self.run_mode(X.monitor, datetime(2026, 11, 10, 15, 41, tzinfo=KST)), ["SHADOW_MARKET_CLOSED"])
        self.assertEqual(self.run_mode(X.monitor, datetime(2026, 11, 14, 11, 0, tzinfo=KST)), ["SHADOW_MARKET_CLOSED"])
        self.assertEqual(self.run_mode(X.monitor, OPEN_T), ["SHADOW_NO_POSITIONS"])
        self.assertEqual(self.calls["fetch"], 0)


class TestIsolation(ShadowBase):
    def test_guard_installed_before_import_and_not_swallowable(self):
        self.assertEqual(IMPORT_ATTEMPTS, [])
        self.assertIsNot(io.open, _real_io_open)   # 가드 설치 유지
        self.assertIsNot(builtins.open, _real_open)
        self.assertIsNot(os.open, _real_os_open)
        with self.assertRaises(LiveStateAccess):
            try:
                open(LIVE)
            except Exception:   # load_state / monitor 의 except 와 같은 형태
                self.fail("guard swallowed by except Exception")
        self.assertEqual(ATTEMPTS, [LIVE])
        ATTEMPTS.clear()

    def test_default_path_and_live_reference_only_in_guard(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SHADOW_STATE_PATH", None)
            self.assertEqual(X.state_path(), os.path.join(BASE, "shadow_state.json"))
            self.assertEqual(X.checked_state_path(), os.path.join(BASE, "shadow_state.json"))
        with _real_open(os.path.join(BASE, "shadow_x1.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertEqual([l for l in src.splitlines() if "swing_state" in l],
                         ['LIVE_STATE = os.path.join(BASE, "swing_state.json")'])
        self.assertEqual(src.count("LIVE_STATE"), 3)   # 정의 + checked_state_path 의 비교 2곳
        self.assertNotIn("swing_portfolio", src)

    def live_aliases(self):
        d = self.tmp.name
        sym = os.path.join(d, "alias.json"); os.symlink(LIVE, sym)
        dirsym = os.path.join(d, "basedir"); os.symlink(BASE, dirsym)
        return [LIVE, os.path.join(BASE, ".", "swing_state.json"),
                os.path.join(BASE, "tests_shadow", "..", "swing_state.json"),
                os.path.relpath(LIVE), sym, os.path.join(dirsym, "swing_state.json"), LIVE + ".tmp"]

    def test_env_pointing_at_live_rejected_weekly_monitor_save(self):
        live_md5 = md5s()[LIVE]
        for alias in self.live_aliases():
            with self.subTest(alias=alias), mock.patch.dict(os.environ, {"SHADOW_STATE_PATH": alias}):
                for fn, now in ((X.weekly, MON), (X.monitor, OPEN_T)):
                    with self.assertRaises(X.LiveStatePathError), \
                         mock.patch.object(X, "now_kst", return_value=now), \
                         mock.patch.object(X.R, "get_regime", side_effect=AssertionError) as g, \
                         mock.patch.object(X.SW, "run_all", side_effect=AssertionError) as ra, \
                         mock.patch.object(X.S, "fetch", side_effect=AssertionError) as f, \
                         contextlib.redirect_stdout(io.StringIO()):
                        fn()
                    self.assertEqual((g.call_count, ra.call_count, f.call_count), (0, 0, 0))
                with self.assertRaises(X.LiveStatePathError):
                    X.save_state({"positions": [], "history": []})
                with self.assertRaises(X.LiveStatePathError):
                    X.load_state()
        self.assertEqual(ATTEMPTS, [])   # 거부는 open 이전에 일어난다
        self.assertEqual(md5s()[LIVE], live_md5)

    def test_hardlink_to_live_rejected(self):
        # 실 라이브 파일엔 하드 링크를 만들 수 없으니 LIVE_STATE 를 임시 파일로 바꿔 검증
        fake = os.path.join(self.tmp.name, "live.json")
        with _real_open(fake, "w") as f: f.write("{}")
        hl = os.path.join(self.tmp.name, "hard.json"); os.link(fake, hl)
        with mock.patch.object(X, "LIVE_STATE", fake), \
             mock.patch.dict(os.environ, {"SHADOW_STATE_PATH": hl}):
            with self.assertRaises(X.LiveStatePathError): X.load_state()
            with self.assertRaises(X.LiveStatePathError): X.save_state({"positions": [], "history": []})
        with _real_open(fake) as f: self.assertEqual(f.read(), "{}")

    def test_tmp_symlink_to_live_rejected(self):
        # 허용된 SHADOW_STATE_PATH 인데 그 .tmp 가 라이브(실 파일 / 대체 파일)로의 심볼릭 링크
        live_md5 = md5s()[LIVE]
        os.symlink(LIVE, self.path + ".tmp")
        self.assertEqual(X.checked_state_path(), self.path)   # 본 경로 자체는 허용
        with self.assertRaises(X.LiveStatePathError):
            X.save_state({"positions": [], "history": ["x"]})
        self.assertEqual(ATTEMPTS, [])   # 가드 open 이전에 거부
        self.assertEqual(md5s()[LIVE], live_md5)
        self.assertFalse(os.path.exists(self.path))
        os.unlink(self.path + ".tmp")
        fake = os.path.join(self.tmp.name, "live.json")
        with _real_open(fake, "w") as f: f.write('{"live": 1}')
        for target in (fake, fake + ".tmp"):   # 라이브 tmp(부재) 로의 dangling 링크 포함
            with self.subTest(target=target), mock.patch.object(X, "LIVE_STATE", fake):
                os.symlink(target, self.path + ".tmp")
                with self.assertRaises(X.LiveStatePathError):
                    X.save_state({"positions": [], "history": ["x"]})
                os.unlink(self.path + ".tmp")
        with _real_open(fake) as f: self.assertEqual(f.read(), '{"live": 1}')
        self.assertFalse(os.path.exists(fake + ".tmp"))

    def test_tmp_hardlink_to_live_rejected(self):
        fake = os.path.join(self.tmp.name, "live.json")
        with _real_open(fake, "w") as f: f.write('{"live": 1}')
        os.link(fake, self.path + ".tmp")
        with mock.patch.object(X, "LIVE_STATE", fake):
            self.assertEqual(X.checked_state_path(), self.path)
            with self.assertRaises(X.LiveStatePathError):
                X.save_state({"positions": [], "history": ["x"]})
        with _real_open(fake) as f: self.assertEqual(f.read(), '{"live": 1}')
        self.assertFalse(os.path.exists(self.path))

    def test_nonlive_path_ok(self):
        X.save_state({"positions": [], "history": [1]})
        self.assertEqual(X.load_state(), {"positions": [], "history": [1]})


if __name__ == "__main__":
    prog = unittest.main(exit=False, verbosity=2)
    after = md5s()
    for p in REAL_FILES:
        print(f"md5 {os.path.basename(p)}: before={BEFORE[p]} after={after[p]} "
              f"{'OK' if BEFORE[p] == after[p] else 'CHANGED'}")
    ok = prog.result.wasSuccessful() and BEFORE == after
    print("REAL_FILES_UNCHANGED" if BEFORE == after else "REAL_FILES_CHANGED")
    sys.exit(0 if ok else 1)
