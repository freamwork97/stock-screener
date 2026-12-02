#!/usr/bin/env python3
"""Phase 2 비회귀 검증 — Phase 3 에서 엔진에 옵션(drop_degenerate, drop_tags)을 추가한 뒤에도 Phase 2 변형 전부(W0~W4)가
저장된 phase2 결과와 같은지 현재 엔진으로 재실행해 확인한다 (앵커 W0/W1 외 W2~W4 포함).
비교: phase2_summary.json variants[key] 전체 (W0 는 main 에서 추가되는 진단 by_signal_regime_dx 포함, W3 는 stop_tercile 진단 제외 —
W0 결과가 필요한 main 전용 진단이라 run_variant 산출물이 아님) + trades_<key>.csv 전 컬럼 + equity_<key>.csv 전 컬럼.
결과: phase3/results/phase2_regression_check.json (phase2 결과 파일은 건드리지 않음).
Usage: python3 backtest/phase3/verify_phase2_regression.py"""
import os, sys, json, time
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_phase3 as X   # path 설정 + 모듈 재사용
from run_phase3 import D, SIM, B, P1, P2, VR, P2RES

OUT = os.path.join(HERE, "results", "phase2_regression_check.json")


def main():
    t0 = time.time()
    saved = json.load(open(os.path.join(P2RES, "phase2_summary.json")))
    uni, _ = D.load_universe(False)
    cal = SIM.trading_calendar(uni)
    kospi, _ = D.load_index("KOSPI", start=cal[0], end=cal[-1])
    kosdaq, _ = D.load_index("KOSDAQ", start=cal[0], end=cal[-1], count=X.KOSDAQ_COUNT)
    idx = {"KOSPI": kospi, "KOSDAQ": kosdaq}
    bench, _ = B.build_benchmark(cal, uni, False)
    cache, rows = {}, {}
    for key, label, rules in P2.VARIANTS:
        res, eq, tr = P2.run_variant(uni, idx, cache, bench, key, label, rules)
        if key == "w0": res["by_signal_regime_dx"] = P1.by_col(P2.regime_at(tr, idx), "regime_dx")
        sv = json.loads(json.dumps(saved["variants"][key]))
        if key == "w3": sv["risk"].pop("stop_tercile", None)
        r = X.anchor_regression(key, res, eq, tr, bench, {"variants": {key: sv}})
        r["label"] = label
        rows[key] = r
        print(f"  {key}: summary={r['summary_identical']} trades={r['trades_csv_identical']} equity={r['equity_csv_identical']}", flush=True)
    out = {"generated": pd.Timestamp.now().isoformat(timespec="seconds"),
           "purpose": "Phase 3 엔진 변경 후 Phase 2 변형 전부 재실행 vs 저장된 phase2 결과 비교",
           "engine_files": {f: pd.Timestamp(os.path.getmtime(os.path.join(X.BT, f)), unit="s").isoformat(timespec="seconds") for f in ("simulate.py", "rules.py")},
           "phase2_results_generated": saved.get("generated"), "variants": rows,
           "all_match": all(r["match"] for r in rows.values()), "elapsed_s": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=1)
    print(f"all_match = {out['all_match']} → {OUT}")


if __name__ == "__main__":
    main()
