#!/usr/bin/env python3
"""Phase 1 비회귀 검증 — Phase 2 에서 엔진(simulate.py/rules.py)에 옵션(regime_cap, skip_bad_stop)을 추가한 뒤에도
Phase 1 변형 전부(V0~V5 + 보조 v5_nomdd)가 저장된 phase1 결과와 같은지 현재 엔진으로 재실행해 확인한다.
비교 대상 (phase1/results):
  - phase1_summary.json 의 변형별 항목 전체 (equity/trades/periods/by_setup/regime/circuit/filter/partial 등, 실수 rtol 1e-12)
  - trades_<key>.csv 전 컬럼 (Phase 1 강화 compare_trades 재사용)
  - equity_<key>.csv 전 컬럼 (저장 포맷과 같은 반올림으로 재직렬화 후 비교)
결과: phase2/results/phase1_regression_check.json (phase1 결과 파일은 건드리지 않음).
Usage: python3 backtest/phase2/verify_phase1_regression.py"""
import os, sys, io, json, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BT = os.path.dirname(HERE)
for p in (os.path.join(BT, "phase1"), BT):
    if p not in sys.path: sys.path.insert(0, p)
import data as D
import simulate as SIM
import run_swing_baseline as B
import run_phase1 as P1

P1RES = os.path.join(BT, "phase1", "results")
OUT = os.path.join(HERE, "results", "phase1_regression_check.json")


def deep_diff(a, b, path="", rtol=1e-12, out=None):
    """json 로 정규화된 두 값의 재귀 비교. 실수는 rtol(+atol 1e-12), NaN/inf 는 위치·부호 일치. 차이 목록 [(경로, 새값, 저장값)]."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append((f"{path}.{k}", "missing" if k not in a else "present", "missing" if k not in b else "present"))
            else:
                deep_diff(a[k], b[k], f"{path}.{k}", rtol, out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): out.append((f"{path}[len]", len(a), len(b)))
        else:
            for i, (x, y) in enumerate(zip(a, b)): deep_diff(x, y, f"{path}[{i}]", rtol, out)
    elif isinstance(a, bool) or isinstance(b, bool) or isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        if a != b: out.append((path, a, b))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        x, y = float(a), float(b)
        if np.isnan(x) or np.isnan(y) or np.isinf(x) or np.isinf(y):
            if not (x == y or (np.isnan(x) and np.isnan(y))): out.append((path, a, b))
        elif not np.isclose(x, y, rtol=rtol, atol=1e-12): out.append((path, a, b))
    elif a != b:
        out.append((path, a, b))
    return out


def _norm(x):
    """저장된 summary 와 같은 경로(B.jsonable → json.dumps(default=str) → loads)로 정규화."""
    return json.loads(json.dumps(B.jsonable(x), ensure_ascii=False, default=str))


def equity_frame(eq, bench):
    """run_phase1.main 의 equity_<key>.csv 저장 포맷과 동일."""
    return pd.DataFrame({"date": eq.index.date, "equity": eq["equity"].round(0).values, "benchmark": bench.round(0).values,
                         "cash": eq["cash"].round(0).values, "n_pos": eq["n_pos"].values, "n_pos_day": eq["n_pos_day"].values})


def compare_equity(old, new_df):
    """equity csv 비교: 재직렬화 후 컬럼·행 수 일치 + 값 정확히 일치 (저장값이 이미 정수 반올림이므로 허용오차 없음)."""
    buf = io.StringIO(); new_df.to_csv(buf, index=False); buf.seek(0)
    new = pd.read_csv(buf)
    if list(old.columns) != list(new.columns): return [("equity.csv columns", list(new.columns), list(old.columns))]
    if len(old) != len(new): return [("equity.csv rows", len(new), len(old))]
    out = []
    for c in old.columns:
        neq = ~((new[c] == old[c]) | (new[c].isna() & old[c].isna()))
        if neq.any():
            i = int(np.flatnonzero(neq.to_numpy())[0])
            out.append((f"equity.csv.{c}", f"first_row={i}: {new[c].iloc[i]!r} != {old[c].iloc[i]!r}", f"n_mismatch={int(neq.sum())}"))
    return out


def main():
    t0 = time.time()
    saved = json.load(open(os.path.join(P1RES, "phase1_summary.json")))
    uni, failed = D.load_universe(False)
    cal = SIM.trading_calendar(uni)
    kospi, _ = D.load_index("KOSPI", start=cal[0], end=cal[-1])
    kosdaq, _ = D.load_index("KOSDAQ", start=cal[0], end=cal[-1], count=P1.KOSDAQ_COUNT)
    idx = {"KOSPI": kospi, "KOSDAQ": kosdaq}
    bench, _ = B.build_benchmark(cal, uni, False)
    cache = {}
    rows = {}
    for key, label, rules in P1.VARIANTS + P1.SUPPLEMENT:
        res, eq, tr = P1.run_variant(uni, idx, cache, bench, key, label, rules)
        sv = saved["variants"].get(key)
        s_diff = deep_diff(_norm(res), sv, key) if sv is not None else [(key, "present", "missing in phase1_summary.json")]
        tp, ep = os.path.join(P1RES, f"trades_{key}.csv"), os.path.join(P1RES, f"equity_{key}.csv")
        t_diff = P1.compare_trades(pd.read_csv(tp, encoding="utf-8-sig", dtype={"code": str}), tr) if os.path.exists(tp) else [(tp, "missing", "")]
        e_diff = compare_equity(pd.read_csv(ep), equity_frame(eq, bench)) if os.path.exists(ep) else [(ep, "missing", "")]
        rows[key] = {"label": label, "summary_identical": not s_diff, "trades_csv_identical": not t_diff,
                     "equity_csv_identical": not e_diff, "match": not (s_diff or t_diff or e_diff),
                     "n_trades": int(len(tr)), "n_equity_rows": int(len(eq)),
                     "summary_diffs": [list(map(str, x)) for x in s_diff[:50]], "n_summary_diffs": len(s_diff),
                     "trades_diffs": [list(map(str, x)) for x in t_diff], "equity_diffs": [list(map(str, x)) for x in e_diff]}
        print(f"  {key}: summary={not s_diff} trades={not t_diff} equity={not e_diff}", flush=True)
    out = {"generated": pd.Timestamp.now().isoformat(timespec="seconds"),
           "purpose": "Phase 2 엔진 변경 후 Phase 1 변형 전부 재실행 vs 저장된 phase1 결과 비교",
           "engine_files": {f: pd.Timestamp(os.path.getmtime(os.path.join(BT, f)), unit="s").isoformat(timespec="seconds")
                            for f in ("simulate.py", "rules.py")},
           "phase1_results_generated": saved.get("generated"),
           "compared": {"summary": "phase1_summary.json variants[key] 전체 (실수 rtol 1e-12)",
                        "trades": "trades_<key>.csv 전 컬럼 (run_phase1.compare_trades, rtol 1e-9)",
                        "equity": "equity_<key>.csv 전 컬럼 (정확히 일치)"},
           "universe_loaded": len(uni), "variants": rows,
           "all_match": all(r["match"] for r in rows.values()), "n_variants": len(rows),
           "elapsed_s": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(f"all_match = {out['all_match']} → {OUT} ({out['elapsed_s']}s)")


if __name__ == "__main__":
    main()
