#!/usr/bin/env python3
"""Phase 3 — W1(레짐 단계형) 기반 사전등록 조합 5개 (X1~X5, SPEC_PHASE3.md). 결과를 본 뒤 변형 추가·정의 변경 금지.
각 변형 = W1 + 축 1개 (X5 만 필터 2개 결합). 엔진은 simulate.run(rules=...) 재사용 — Phase 3 추가 옵션
drop_degenerate / drop_tags (기본 꺼짐, rules.signal_filter_reasons). 트레일링·보유 상한은 Phase 1 옵션 그대로.
앵커 W0/W1 은 Phase 2 run_variant 로 재실행해 저장된 phase2 결과(summary 항목 전체 + trades/equity csv 전 컬럼)와 비교한다.
Usage: python3 backtest/phase3/run_phase3.py"""
import os, sys, json, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BT = os.path.dirname(HERE)
for p in (os.path.join(BT, "phase2"), os.path.join(BT, "phase1"), BT):
    if p not in sys.path: sys.path.insert(0, p)
import data as D
import simulate as SIM
import metrics as M
import rules as RL
import run_swing_baseline as B
import run_phase1 as P1
import run_phase2 as P2
import verify_phase1_regression as VR   # deep_diff / _norm / equity_frame / compare_equity 재사용

RES = os.path.join(HERE, "results")
P2RES = os.path.join(BT, "phase2", "results")
KOSDAQ_COUNT = P1.KOSDAQ_COUNT

# ---- 사전등록 변형 (SPEC_PHASE3.md 고정, 정확히 5개) ----
W1 = P2.W1
X1 = {**W1, "drop_degenerate": True}
X2 = {**W1, "drop_tags": list(RL.DROP_TAGS_P3)}
X3 = {**W1, "trailing": True}
X4 = {**W1, "max_hold": RL.MAX_HOLD_X4}
X5 = {**W1, "drop_degenerate": True, "drop_tags": list(RL.DROP_TAGS_P3)}
ANCHORS = [("w0", "W0 기준선 (= Phase 2 W0)", None), ("w1", "W1 레짐만 (= Phase 2 W1)", W1)]
VARIANTS = [
    ("x1", "X1 W1 + 퇴화 신호 제외 (tgt1 ≤ 신호가)", X1),
    ("x2", "X2 W1 + 음수 태그 3종 제외", X2),
    ("x3", "X3 W1 + 트레일링 (+1R 후 최고가−2ATR)", X3),
    ("x4", "X4 W1 + 보유 상한 15일", X4),
    ("x5", "X5 W1 + X1·X2 필터 결합", X5),
]
assert len(VARIANTS) == 5   # 다중비교 규율: 사전등록 5개 고정

# 룰 키 → 축. W1 위에 얹는 축 집합이 SPEC 과 정확히 같아야 한다 (assert_axes).
RULE_GROUP = {**P2.RULE_GROUP, "drop_degenerate": "filter_degenerate", "drop_tags": "filter_tags"}
EXPECTED_AXES = {"x1": ["filter_degenerate"], "x2": ["filter_tags"], "x3": ["trailing"], "x4": ["max_hold"],
                 "x5": ["filter_degenerate", "filter_tags"]}

# ---- 사전등록 판정 기준 (결과 확인 전 고정, W1 대비) ----
MIN_TRADES = 200
MIN_PERIODS_NOT_WORSE = 3
PER = [k for k, *_ in M.PERIODS[1:]]


def active_groups(rules):
    return sorted({RULE_GROUP[k] for k, v in (rules or {}).items() if v not in (None, False, [], ())})


def assert_axes(key, rules):
    unknown = set(rules or {}) - set(RULE_GROUP)
    assert not unknown, f"알 수 없는 룰 키 {unknown}"
    g = active_groups(rules)
    assert "regime" in g and rules.get("regime_cap") is None, f"{key}: W1 레짐(기본 상한표)이 기반이어야 함"
    axes = [x for x in g if x != "regime"]
    assert axes == EXPECTED_AXES[key], f"{key}: W1 위 축 {axes} ≠ 사전등록 {EXPECTED_AXES[key]}"
    return axes


def judge(v, w1):
    """사전등록 기준 판정. 기대값 > W1, MDD ≥ W1 (덜 나쁘거나 같음), 구간 A~D 중 ≥3 에서 기대값 ≥ W1, 거래수 ≥ 200."""
    e, t = v["equity"], v["trades"]
    vp, wp = {p["key"]: p for p in v["periods"]}, {p["key"]: p for p in w1["periods"]}
    per = {k: (vp[k].get("expectancy_pct"), wp[k].get("expectancy_pct")) for k in PER}
    n_ok = sum(1 for a, b in per.values() if a is not None and b is not None and a >= b)
    checks = {
        "expectancy_gt_w1": {"ok": bool(t["expectancy_pct"] > w1["trades"]["expectancy_pct"]),
                             "value": t["expectancy_pct"], "w1": w1["trades"]["expectancy_pct"]},
        "mdd_not_worse": {"ok": bool(e["mdd"] >= w1["equity"]["mdd"]), "value": e["mdd"], "w1": w1["equity"]["mdd"]},
        "periods_not_worse_ge3": {"ok": n_ok >= MIN_PERIODS_NOT_WORSE, "n_not_worse": n_ok,
                                  "by_period": {k: {"value": a, "w1": b, "ok": a is not None and b is not None and a >= b} for k, (a, b) in per.items()}},
        "n_trades_ge_200": {"ok": t["n_trades"] >= MIN_TRADES, "value": t["n_trades"]},
    }
    passed = all(c["ok"] for c in checks.values())
    names = {"expectancy_gt_w1": "기대값 ≤ W1", "mdd_not_worse": "MDD 가 W1 보다 나쁨",
             "periods_not_worse_ge3": f"구간 A~D 중 W1 이상 {n_ok}/4 (<3)", "n_trades_ge_200": f"거래수 {t['n_trades']} < 200"}
    return {"pass": passed, "verdict": "라이브 페이퍼 추적 후보" if passed else "탈락",
            "fail_reasons": [names[k] for k, c in checks.items() if not c["ok"]], "checks": checks}


def filter_stats(scans):
    """필터형 변형: 스캔별 제외 신호 (보유 제외 후 전 순위 대상, 신호 = (스캔, 종목) 단위). 사유별 건수는 중복 포함,
    net = 순 제외 신호 수. top_cap = 필터 전 순위가 그 스캔 진입 상한 안 (= 필터가 없었으면 진입 후보였던 신호)."""
    ev = [s for s in scans if "sig_filtered" in s]
    if not ev: return None
    rows = [dict(x, scan_day=s["scan_day"], cap=s["cap"]) for s in ev for x in s["sig_filtered"]]
    by_reason = {}
    for x in rows:
        for w in x["why"]: by_reason[w] = by_reason.get(w, 0) + 1
    combo = {}
    for x in rows:
        k = " + ".join(x["why"]); combo[k] = combo.get(k, 0) + 1
    deg = lambda x: "tgt1<=신호가" in x["why"]
    tag = lambda x: any(w.startswith("태그:") for w in x["why"])
    top = [x for x in rows if x["rank"] < x["cap"]]
    top_reason = {}
    for x in top:
        for w in x["why"]: top_reason[w] = top_reason.get(w, 0) + 1
    return {"scans_evaluated": len(ev), "net_dropped": len(rows), "by_reason": dict(sorted(by_reason.items())),
            "by_combo": dict(sorted(combo.items(), key=lambda kv: -kv[1])),
            "n_degenerate_and_tag": sum(1 for x in rows if deg(x) and tag(x)),
            "n_multi_tag": sum(1 for x in rows if sum(w.startswith("태그:") for w in x["why"]) > 1),
            "net_dropped_top_cap": len(top), "top_cap_by_reason": dict(sorted(top_reason.items())),
            "n_unique_codes": len({x["code"] for x in rows})}


def would_drop(tr, rules):
    """진단 (룰 아님): 어떤 거래가 이 변형 필터에 걸리는 신호였는지 (trades 의 tgt1/signal_price/tags 로 재판정)."""
    tags = tr["tags"].fillna("").astype(str).str.split("|")
    return np.array([bool(RL.signal_filter_reasons({"tgt1": a, "price": b, "tags": c}, rules.get("drop_degenerate", False), rules.get("drop_tags", ())))
                     for a, b, c in zip(tr["tgt1"], tr["signal_price"], tags)], dtype=bool)


TRADE_KEY = ["code", "signal_date", "entry_date"]   # 거래 동일성 키 (종목 + 신호일 + 진입일)
EXIT_COLS = ["exit_date", "reason", "ret_pct"]


def _period_mask(tr, key):
    """M.period_report 와 같은 귀속: 진입일 ∈ [구간 시작, 구간 끝]."""
    _, _, s, e = next(p for p in M.PERIODS if p[0] == key)
    ed = pd.to_datetime(tr["entry_date"])
    m = pd.Series(True, index=tr.index)
    if s: m &= ed >= pd.Timestamp(s)
    if e: m &= ed <= pd.Timestamp(e)
    return m


def compare_trades_by_period(w1_tr, tr):
    """진단 (룰 아님): 구간별(진입일 기준) W1 vs 변형 거래 집합 대조 (키 = 종목+신호일+진입일). 공통 거래는 청산일·사유·수익률까지,
    수량(shares, 계좌 크기에 따라 달라짐)은 별도로 비교. identical = 집합 동일 ∧ 공통 거래 청산 전부 동일."""
    norm = lambda d: d.assign(code=d["code"].astype(str), signal_date=pd.to_datetime(d["signal_date"]), entry_date=pd.to_datetime(d["entry_date"]),
                              exit_date=pd.to_datetime(d["exit_date"]))
    out = {}
    for k in PER:
        a, b = norm(w1_tr[_period_mask(w1_tr, k)]), norm(tr[_period_mask(tr, k)])
        ka, kb = set(map(tuple, a[TRADE_KEY].values)), set(map(tuple, b[TRADE_KEY].values))
        m = a.merge(b, on=TRADE_KEY, suffixes=("_w", "_x"))
        ex = ((m["exit_date_w"] != m["exit_date_x"]) | (m["reason_w"] != m["reason_x"])
              | ~np.isclose(m["ret_pct_w"], m["ret_pct_x"], rtol=0, atol=1e-9))
        out[k] = {"n_w1": int(len(a)), "n_var": int(len(b)), "only_w1": len(ka - kb), "only_var": len(kb - ka), "same_set": ka == kb,
                  "n_common": int(len(m)), "n_exit_diff": int(ex.sum()), "n_shares_diff": int((m["shares_w"] != m["shares_x"]).sum()),
                  "identical": ka == kb and not ex.any()}
    return out


def trailing_by_period(tr):
    """X3 진단: 구간별(진입일 기준) 트레일링 활성(+1R 도달) 거래 수와 트레일링 손절 청산 수."""
    return {k: {"n_trades": int(_period_mask(tr, k).sum()), "n_trail_on": int(tr.loc[_period_mask(tr, k), "trail_on"].sum()),
                "n_exit_trailing": int((tr.loc[_period_mask(tr, k), "reason"] == "트레일링").sum())} for k in PER}


def isolation_check(key, rules, tr, scans):
    """런타임 단독성 확인: W1 + 등록 축 외의 룰 흔적이 없는지."""
    axes = active_groups(rules)
    mh = rules.get("max_hold", SIM.MAX_HOLD)
    slot = SIM.INITIAL_CAPITAL * SIM.SLOT_FRACTION
    chk = {"active_groups": axes}
    chk["regime_every_scan"] = all("regime" in s for s in scans)
    chk["stop_is_structural"] = bool(np.allclose(tr["stop"], tr["stop_struct"]))      # 손절캡 없음 (진입 손절 = 구조적)
    chk["no_partial"] = bool(not tr["partial"].any())
    chk["no_circuit_in_scans"] = all("weekly_cb" not in s and "mdd_mode" not in s for s in scans)
    chk["slot_sizing"] = bool(tr["cost"].le(slot + 1e-6).all())
    chk["no_risk_frac"] = bool(tr["risk_frac"].isna().all())
    chk["max_hold_le"] = {"limit": mh, "ok": bool((tr["hold_days"] <= mh).all()), "max": int(tr["hold_days"].max())}
    if "trailing" in axes:
        chk["trail_used"] = bool(tr["trail_on"].any())
        chk["stop_final_ge_entry_stop"] = bool((tr["stop_final"] >= tr["stop"] - 1e-9).all())
    else:
        chk["no_trailing"] = bool(not tr["trail_on"].any() and (tr["reason"] != "트레일링").all()
                                  and np.allclose(tr["stop_final"], tr["stop"]))
    has_f = any(a.startswith("filter_") for a in axes)
    if has_f:
        chk["no_filtered_signal_traded"] = bool(not would_drop(tr, rules).any())
    else:
        chk["no_filter_in_scans"] = all("sig_filtered" not in s for s in scans)
    if "filter_degenerate" not in axes: chk["no_degenerate_filter"] = not rules.get("drop_degenerate")
    if "filter_tags" not in axes: chk["no_tag_filter"] = not rules.get("drop_tags")
    chk["all_ok"] = all((v["ok"] if isinstance(v, dict) and "ok" in v else v) is not False for k, v in chk.items() if k != "active_groups")
    return chk


def run_variant(uni, idx, cache, bench, key, label, rules, w1_tr=None):
    t0 = time.time()
    assert_axes(key, rules)
    eq, tr, scans = SIM.run(uni, rules=rules, index_data=idx, scan_cache=cache)
    es, ts = M.equity_stats(eq["equity"], eq["n_pos_day"]), M.trade_stats(tr)
    res = {"key": key, "label": label, "rules": rules, "equity": es, "trades": ts,
           "periods": M.period_report(eq["equity"], tr, bench), "by_setup": M.group_stats(tr, "setup"),
           "n_scans": len(scans), "n_scans_with_slots": sum(1 for s in scans if s["slots"] > 0),
           "n_scans_with_entries": sum(1 for s in scans if s["picks"]),
           "avg_picks_per_scan": float(np.mean([len(s["picks"]) for s in scans])),
           "avg_n_pos": float(eq["n_pos_day"].mean()),
           "avg_invested_frac": float(((eq["equity"] - eq["cash"]) / eq["equity"]).iloc[:-1].mean()),
           "capital_weighted_ret_pct": float(tr["pnl"].sum() / tr["cost"].sum() * 100) if len(tr) else None,
           "regime": P1.regime_stats(scans), "by_entry_regime": P1.by_col(tr, "regime"),
           "picks_by_regime": {r: sum(len(s["picks"]) for s in scans if s.get("regime") == r) for r in ("ON", "REDUCED", "CAUTION")},
           "isolation": isolation_check(key, rules, tr, scans)}
    if rules.get("drop_degenerate") or rules.get("drop_tags"):
        res["filter"] = filter_stats(scans)
        if w1_tr is not None and len(w1_tr):   # 진단: W1 거래 중 이 필터에 걸리는 신호였던 거래의 W1 성과 (룰 아님)
            m = would_drop(w1_tr, rules)
            keep = ("n_trades", "win_rate", "profit_factor", "expectancy_pct", "total_pnl", "exit_reasons")
            res["w1_trades_matching_filter"] = {"matched": {k: M.trade_stats(w1_tr[m]).get(k) for k in keep},
                                                "unmatched": {k: M.trade_stats(w1_tr[~m]).get(k) for k in keep}}
    if rules.get("trailing"):
        res["trailing"] = {"n_trail_on": int(tr["trail_on"].sum()), "n_exit_trailing": int((tr["reason"] == "트레일링").sum()),
                           "trail_exit_trades": {k: M.trade_stats(tr[tr["reason"] == "트레일링"]).get(k) for k in ("n_trades", "win_rate", "expectancy_pct", "total_pnl")},
                           "avg_stop_raise_pct": float(((tr.loc[tr["trail_on"], "stop_final"] / tr.loc[tr["trail_on"], "stop"]) - 1).mean() * 100) if tr["trail_on"].any() else None,
                           "by_period": trailing_by_period(tr)}
    if w1_tr is not None:
        res["vs_w1_by_period"] = compare_trades_by_period(w1_tr, tr)
    if rules.get("max_hold"):
        res["hold"] = {"max_hold": rules["max_hold"], "n_time_exit": int((tr["reason"] == "시간청산").sum()),
                       "time_exit_trades": {k: M.trade_stats(tr[tr["reason"] == "시간청산"]).get(k) for k in ("n_trades", "win_rate", "expectancy_pct", "total_pnl")}}
    print(f"  {key}: {time.time()-t0:.0f}s  CAGR {B.pct(es['cagr'])} MDD {B.pct(es['mdd'])} Calmar {B.num(es['calmar'])} "
          f"PF {B.num(ts.get('profit_factor'))} Exp {B.num(ts.get('expectancy_pct'))}% N {ts['n_trades']} iso={res['isolation']['all_ok']}", flush=True)
    return res, eq, tr


def anchor_regression(key, res, eq, tr, bench, saved):
    """앵커 재실행 vs Phase 2 저장 결과: phase2_summary.json variants[key] 전체 (rtol 1e-12) + trades_<key>.csv 전 컬럼
    (P1.compare_trades, rtol 1e-9) + equity_<key>.csv 전 컬럼 (정확 일치)."""
    sv = saved["variants"].get(key)
    s_diff = VR.deep_diff(VR._norm(res), sv, key) if sv is not None else [(key, "present", "missing")]
    tp, ep = os.path.join(P2RES, f"trades_{key}.csv"), os.path.join(P2RES, f"equity_{key}.csv")
    t_diff = P1.compare_trades(pd.read_csv(tp, encoding="utf-8-sig", dtype={"code": str}), tr)
    e_diff = VR.compare_equity(pd.read_csv(ep), VR.equity_frame(eq, bench))
    return {"summary_identical": not s_diff, "trades_csv_identical": not t_diff, "equity_csv_identical": not e_diff,
            "match": not (s_diff or t_diff or e_diff), "n_trades": int(len(tr)), "n_summary_diffs": len(s_diff),
            "summary_diffs": [list(map(str, x)) for x in s_diff[:50]], "trades_diffs": [list(map(str, x)) for x in t_diff],
            "equity_diffs": [list(map(str, x)) for x in e_diff]}


def load_phase2_check():
    """verify_phase2_regression.py 산출물 요약 (없거나 검증 이후 엔진이 수정됐으면 그 상태 그대로)."""
    f = os.path.join(RES, "phase2_regression_check.json")
    if not os.path.exists(f): return {"status": "missing"}
    c = json.load(open(f))
    eng = {x: pd.Timestamp(os.path.getmtime(os.path.join(BT, x)), unit="s").isoformat(timespec="seconds") for x in ("simulate.py", "rules.py")}
    st = "stale" if eng != c.get("engine_files") else ("match" if c["all_match"] else "mismatch")
    return {"status": st, "generated": c["generated"], "variants": {k: v["match"] for k, v in c["variants"].items()}}


def main():
    t0 = time.time()
    os.makedirs(RES, exist_ok=True)
    print("[1/4] data ...", flush=True)
    uni, failed = D.load_universe(False)
    cal = SIM.trading_calendar(uni)
    kospi, kospi_info = D.load_index("KOSPI", start=cal[0], end=cal[-1])
    kosdaq, kosdaq_info = D.load_index("KOSDAQ", start=cal[0], end=cal[-1], count=KOSDAQ_COUNT)
    idx = {"KOSPI": kospi, "KOSDAQ": kosdaq}
    bench, bmeta = B.build_benchmark(cal, uni, False)
    saved = json.load(open(os.path.join(P2RES, "phase2_summary.json")))

    print("[2/4] anchors W0/W1 (Phase 2 run_variant) + regression ...", flush=True)
    cache = {}
    results, eqs, trs, anchor_reg = {}, {}, {}, {}
    for key, label, rules in ANCHORS:
        lab2 = next(l for k, l, _ in P2.VARIANTS if k == key)   # Phase 2 와 같은 label 로 실행해야 summary 전체 비교 가능
        res, eq, tr = P2.run_variant(uni, idx, cache, bench, key, lab2, rules)
        if key == "w0": res["by_signal_regime_dx"] = P1.by_col(P2.regime_at(tr, idx), "regime_dx")
        anchor_reg[key] = anchor_regression(key, res, eq, tr, bench, saved)
        print(f"  {key} vs Phase 2: {anchor_reg[key]['match']} (summary={anchor_reg[key]['summary_identical']} "
              f"trades={anchor_reg[key]['trades_csv_identical']} equity={anchor_reg[key]['equity_csv_identical']})", flush=True)
        res["label"] = label
        results[key], eqs[key], trs[key] = res, eq, tr
    p0 = P1.regression_check(results["w0"]["equity"], results["w0"]["trades"], results["w0"]["periods"], trs["w0"])
    print(f"  w0 vs Phase 0 baseline: {p0['match']}", flush=True)

    print("[3/4] X1~X5 ...", flush=True)
    for key, label, rules in VARIANTS:
        results[key], eqs[key], trs[key] = run_variant(uni, idx, cache, bench, key, label, rules, w1_tr=trs["w1"])
    verdicts = {k: judge(results[k], results["w1"]) for k, *_ in VARIANTS}

    print("[4/4] write ...", flush=True)
    out = {"generated": pd.Timestamp.now().isoformat(timespec="seconds"), "spec": "backtest/SPEC_PHASE3.md",
           "calendar": {"start": str(cal[0].date()), "end": str(cal[-1].date()), "days": len(cal)},
           "universe": {"loaded": len(uni), "failed": failed},
           "index_data": {"KOSPI": kospi_info, "KOSDAQ": {**kosdaq_info, "count": KOSDAQ_COUNT}},
           "benchmark": {"kind": bmeta["kind"], **M.equity_stats(bench)},
           "params": {"REGIME_CAP": RL.REGIME_CAP, "DROP_TAGS_P3": list(RL.DROP_TAGS_P3), "TRAIL_ATR_MULT": RL.TRAIL_ATR_MULT,
                      "MAX_HOLD": SIM.MAX_HOLD, "MAX_HOLD_X4": RL.MAX_HOLD_X4, "SLOT_FRACTION": SIM.SLOT_FRACTION, "MAX_POS": SIM.MAX_POS},
           "criteria": {"expectancy": "> W1", "mdd": ">= W1 (덜 나쁘거나 같음)", "periods": f">= {MIN_PERIODS_NOT_WORSE} of A~D 기대값 >= W1",
                        "n_trades": f">= {MIN_TRADES}", "pass_label": "라이브 페이퍼 추적 후보 (확정 아님)"},
           "n_registered_variants": len(VARIANTS),
           "regression": {"anchors_vs_phase2": anchor_reg, "w0_vs_phase0": p0,
                          "all_match": all(r["match"] for r in anchor_reg.values()) and p0["match"]},
           "phase1_regression": P2.load_phase1_check(), "phase2_regression": load_phase2_check(), "evidence": evidence(), "variants": results, "verdicts": verdicts}
    json.dump(B.jsonable(out), open(os.path.join(RES, "phase3_summary.json"), "w"), ensure_ascii=False, indent=1, default=str)
    for key in results:
        VR.equity_frame(eqs[key], bench).to_csv(os.path.join(RES, f"equity_{key}.csv"), index=False)
        trs[key].to_csv(os.path.join(RES, f"trades_{key}.csv"), index=False, encoding="utf-8-sig")
    write_report(out)
    print(f"done in {time.time()-t0:.0f}s → {RES}")


def evidence():
    """각 가설의 근거 수치 (Phase 0/1/2 저장 결과에서 직접 읽음)."""
    b = json.load(open(os.path.join(BT, "results", "swing_baseline.json")))
    p1 = json.load(open(os.path.join(BT, "phase1", "results", "phase1_summary.json")))["variants"]
    p2 = json.load(open(os.path.join(P2RES, "phase2_summary.json")))["variants"]
    pick = lambda v: {"n_trades": v["trades"]["n_trades"], "expectancy_pct": v["trades"]["expectancy_pct"], "mdd": v["equity"]["mdd"],
                      "profit_factor": v["trades"]["profit_factor"], "exit_reasons": v["trades"]["exit_reasons"]}
    return {"phase0_tags": {t: b["by_tag"][t] for t in RL.DROP_TAGS_P3}, "phase0_n_trades": b["trades"]["n_trades"],
            "phase0_n_trades_tgt1_below_entry": b["n_trades_tgt1_below_entry"], "phase0_exit_reasons": b["trades"]["exit_reasons"],
            "phase1_v0": pick(p1["v0"]), "phase1_v5": pick(p1["v5"]), "phase1_v5_nomdd": pick(p1["v5_nomdd"]),
            "phase2_w0": pick(p2["w0"]), "phase2_w1": pick(p2["w1"])}


# ---------------- report ----------------
def _d(a, b, scale=100, unit="%p", nd=1):
    if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)): return "-"
    return f"{(a - b) * scale:+.{nd}f}{unit}"


def write_report(out):
    pct, num = B.pct, B.num
    V, J, EV = out["variants"], out["verdicts"], out["evidence"]
    KEYS = [k for k, *_ in ANCHORS + VARIANTS]
    XK = [k for k, *_ in VARIANTS]
    w = V["w1"]
    L = []; a = L.append
    a("# Phase 3 W1 기반 사전등록 조합 백테스트 리포트\n")
    a(f"- 생성: {out['generated']} / SPEC: `{out['spec']}` / 기간 {out['calendar']['start']} ~ {out['calendar']['end']} ({out['calendar']['days']} 거래일), 유니버스 {out['universe']['loaded']}종목")
    a("- 각 변형 = **W1 (레짐 단계형 ON/REDUCED≤3/CAUTION≤2) + 축 1개** (X5 만 X1·X2 필터 2개 결합). 체결·비용·익일 시가 진입·손절 우선·5슬롯·슬롯 20% 고정은 W1 과 동일. 튜닝 없음.")
    a(f"- ⚠ **다중비교 고지**: 이 Phase 에서 시도한 조합은 사전등록한 **정확히 {out['n_registered_variants']}개 (X1~X5)** 이고, 결과를 본 뒤 변형을 추가·변경하지 않았다. "
      "5개를 같은 데이터에서 비교하므로 가장 좋은 변형의 개선폭은 선택 편향만큼 과대평가돼 있을 수 있다. 모든 조합은 **이 데이터(Phase 0/1/2 결과)에서 나온 가설**이며, "
      "결과는 같은 데이터(in-sample)·단일 경로에서의 확인일 뿐 독립 검증이 아니다.")
    rg = out["regression"]
    ar = rg["anchors_vs_phase2"]
    a(f"- **앵커 회귀 (W0/W1 재실행 vs Phase 2 저장 결과): {'일치 ✅' if all(r['match'] for r in ar.values()) else '불일치 ❌'}** — "
      + "; ".join(f"{k}: summary 항목 전체(rtol 1e-12)={r['summary_identical']}, trades 전 컬럼={r['trades_csv_identical']}, equity 전 컬럼={r['equity_csv_identical']} ({r['n_trades']}건)" for k, r in ar.items())
      + f" / W0 vs Phase 0 기준선 (swing_baseline.json 핵심 지표 + trades.csv 전 컬럼) = {'일치' if rg['w0_vs_phase0']['match'] else '불일치'}")
    c = out["phase1_regression"]
    a(f"- **Phase 1 변형 비회귀 (`phase2/verify_phase1_regression.py`, {c.get('generated', '-')})**: "
      + {"match": "일치 ✅", "mismatch": "불일치 ❌", "stale": "검증 후 엔진 수정됨 — 재검증 필요 ⚠", "missing": "미검증 ❌"}[c["status"]]
      + (f" — 현재 엔진으로 {', '.join(c['variants'])} 재실행 → summary·trades·equity 3종 비교" if c["status"] != "missing" else ""))
    c2 = out["phase2_regression"]
    a(f"- **Phase 2 변형 비회귀 (`phase3/verify_phase2_regression.py`, {c2.get('generated', '-')})**: "
      + {"match": "일치 ✅", "mismatch": "불일치 ❌", "stale": "검증 후 엔진 수정됨 — 재검증 필요 ⚠", "missing": "미검증 ❌"}[c2["status"]]
      + (f" — 현재 엔진으로 {', '.join(c2['variants'])} 재실행 → summary·trades·equity 3종 비교" if c2["status"] != "missing" else ""))
    a("- 단독성 런타임 확인: " + "; ".join(f"{k} 축={','.join(x for x in V[k]['isolation']['active_groups'] if x != 'regime')}" for k in XK)
      + " — 손절=구조적, 부분청산·서킷·리스크사이징 없음, 원가 ≤ 슬롯 20%, 매 스캔 레짐 판정, 보유 ≤ 상한, (X3 외) 트레일링 없음, (필터형 외) 필터 없음, (필터형) 제외 신호 미체결 → "
      + ("전부 통과 ✅" if all(V[k]["isolation"]["all_ok"] for k in XK) else "실패 ❌ " + str({k: V[k]["isolation"] for k in XK if not V[k]["isolation"]["all_ok"]})))

    a("\n## 1. 사전등록 기준 판정 (W1 대비, 결과 확인 전 고정)\n")
    a(f"기준: 기대값 > W1 ({num(w['trades']['expectancy_pct'], 3)}%) / MDD ≥ W1 ({pct(w['equity']['mdd'])}, 덜 나쁘거나 같음) / 구간 A~D 중 ≥3 에서 기대값 ≥ W1 / 거래수 ≥ {MIN_TRADES}. "
      "전부 만족해도 '확정'이 아니라 **라이브 페이퍼 추적 후보**로만 표기 (단일 경로, 다중비교 5회).\n")
    a("| 변형 | 기대값 > W1 | MDD ≥ W1 | 구간 ≥ W1 (≥3/4) | 거래수 ≥ 200 | 판정 | 탈락 이유 |\n|---|---|---|---|---|---|---|")
    ok = lambda b: "✅" if b else "❌"
    for k in XK:
        ch = J[k]["checks"]
        a(f"| {k} | {ok(ch['expectancy_gt_w1']['ok'])} {num(ch['expectancy_gt_w1']['value'], 3)}% | {ok(ch['mdd_not_worse']['ok'])} {pct(ch['mdd_not_worse']['value'])} | "
          f"{ok(ch['periods_not_worse_ge3']['ok'])} {ch['periods_not_worse_ge3']['n_not_worse']}/4 | {ok(ch['n_trades_ge_200']['ok'])} {ch['n_trades_ge_200']['value']} | "
          f"**{J[k]['verdict']}** | {'; '.join(J[k]['fail_reasons']) or '-'} |")

    a("\n## 2. 변형별 핵심 지표 vs W1 (전체 기간)\n")
    a("| 변형 | CAGR | MDD | Calmar | Sharpe | PF | 기대값 | 승률 | 거래수 | 노출률 | 총수익률 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in KEYS:
        e, t = V[k]["equity"], V[k]["trades"]
        a(f"| {V[k]['label']} | {pct(e['cagr'])} | {pct(e['mdd'])} | {num(e['calmar'])} | {num(e['sharpe'])} | {num(t.get('profit_factor'))} | "
          f"{num(t.get('expectancy_pct'))}% | {pct(t.get('win_rate'))} | {t['n_trades']} | {pct(e['exposure'])} | {pct(e['total_return'])} |")
    a("\n**W1 대비 차이** (ΔMDD 양수 = 낙폭 축소)\n")
    a("| 변형 | ΔCAGR | ΔMDD | ΔCalmar | ΔSharpe | ΔPF | Δ기대값 | Δ승률 | Δ거래수 | Δ노출률 | Δ총수익률 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    we, wt = w["equity"], w["trades"]
    for k in ["w0"] + XK:
        e, t = V[k]["equity"], V[k]["trades"]
        a(f"| {k} | {_d(e['cagr'], we['cagr'])} | {_d(e['mdd'], we['mdd'])} | {_d(e['calmar'], we['calmar'], 1, '', 2)} | {_d(e['sharpe'], we['sharpe'], 1, '', 2)} | "
          f"{_d(t['profit_factor'], wt['profit_factor'], 1, '', 2)} | {_d(t['expectancy_pct'], wt['expectancy_pct'], 1, '%p', 3)} | {_d(t['win_rate'], wt['win_rate'])} | "
          f"{t['n_trades'] - wt['n_trades']:+d} | {_d(e['exposure'], we['exposure'])} | {_d(e['total_return'], we['total_return'])} |")
    a("\n| 변형 | 평균익 | 평균손 | 최대연속손실 | 평균보유 | 평균 보유종목수 | 평균 투입비율 | 자본가중 수익률 | 청산 사유 |\n|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for k in KEYS:
        t = V[k]["trades"]
        a(f"| {k} | {num(t.get('avg_win_pct'))}% | {num(t.get('avg_loss_pct'))}% | {t.get('max_consec_losses')} | {num(t.get('avg_hold_days'), 1)} | {num(V[k]['avg_n_pos'])} | "
          f"{pct(V[k]['avg_invested_frac'])} | {num(V[k]['capital_weighted_ret_pct'])}% | " + ", ".join(f"{x} {y}" for x, y in t.get("exit_reasons", {}).items()) + " |")

    a("\n## 3. 구간별 분해 (진입일 기준 거래 귀속, Phase 1/2 와 동일)\n")
    labels = {p["key"]: p["label"] for p in w["periods"]}
    a("### 기대값 (거래당 %, 괄호 = 거래수)\n")
    a("| 변형 | " + " | ".join(labels[x] for x in ["ALL"] + PER) + " |\n|---|" + "---:|" * (1 + len(PER)))
    for k in KEYS:
        ps = {p["key"]: p for p in V[k]["periods"]}
        a(f"| {k} | " + " | ".join(f"{num(ps[x].get('expectancy_pct'))}% ({ps[x]['n_trades']})" for x in ["ALL"] + PER) + " |")
    a("\n### Δ기대값 vs W1 (%p)\n")
    a("| 변형 | " + " | ".join(labels[x] for x in PER) + " | W1 이상 구간 수 |\n|---|" + "---:|" * (len(PER) + 1))
    for k in XK:
        bp = J[k]["checks"]["periods_not_worse_ge3"]["by_period"]
        a(f"| {k} | " + " | ".join(_d(bp[x]["value"], bp[x]["w1"], 1, "", 2) for x in PER) + f" | {J[k]['checks']['periods_not_worse_ge3']['n_not_worse']}/4 |")
    a("\n### 구간 MDD / 구간 수익률\n")
    a("| 변형 | " + " | ".join(f"{labels[x]}" for x in PER) + " |\n|---|" + "---:|" * len(PER))
    for k in KEYS:
        ps = {p["key"]: p for p in V[k]["periods"]}
        a(f"| {k} | " + " | ".join(f"{pct(ps[x].get('mdd'))} / {pct(ps[x].get('return'))}" for x in PER) + " |")
    a("\n### 구간 PF\n")
    a("| 변형 | " + " | ".join(labels[x] for x in PER) + " |\n|---|" + "---:|" * len(PER))
    for k in KEYS:
        ps = {p["key"]: p for p in V[k]["periods"]}
        a(f"| {k} | " + " | ".join(num(ps[x].get('profit_factor')) for x in PER) + " |")

    a("\n## 4. 필터 제외 통계 (X1 / X2 / X5)\n")
    a("신호 단위 = (스캔, 종목). 대상 = 진입 슬롯이 있던 스캔에서 보유 종목 제외 후 전 순위. 사유별 건수는 중복 포함, '순 제외' 는 신호 1건당 1. "
      "'상한 내' = 필터 전 순위가 그 스캔의 진입 상한(레짐 상한·빈 슬롯) 안 — 필터가 없었으면 진입 후보였던 신호 (진입일 거래정지 등으로 실제 미진입 가능).\n")
    a("| 변형 | 평가 스캔 | 순 제외 | 상한 내 순 제외 | 사유별 (중복 포함) | 상한 내 사유별 | X1∩X2 중복 | 태그 2개 이상 |\n|---|---:|---:|---:|---|---|---:|---:|")
    for k in ("x1", "x2", "x5"):
        f = V[k]["filter"]
        a(f"| {k} | {f['scans_evaluated']} | {f['net_dropped']} | {f['net_dropped_top_cap']} | " + ", ".join(f"{x} {y}" for x, y in f["by_reason"].items())
          + " | " + ", ".join(f"{x} {y}" for x, y in f["top_cap_by_reason"].items()) + f" | {f['n_degenerate_and_tag']} | {f['n_multi_tag']} |")
    a("\n**진단 (룰 아님): W1 거래 중 해당 필터에 걸리는 신호였던 거래의 W1 성과** — 필터가 직접 빼는 거래의 질. 대체 진입된 다음 순위 신호의 성과는 변형 결과에 반영된다.\n")
    a("| 변형 | 해당 W1 거래 | 기대값 | PF | 승률 | 손익 합 | 비해당 W1 거래 기대값 |\n|---|---:|---:|---:|---:|---:|---:|")
    for k in ("x1", "x2", "x5"):
        m, u = V[k]["w1_trades_matching_filter"]["matched"], V[k]["w1_trades_matching_filter"]["unmatched"]
        a(f"| {k} | {m['n_trades']} | {num(m.get('expectancy_pct'))}% | {num(m.get('profit_factor'))} | {pct(m.get('win_rate'))} | {(m.get('total_pnl') or 0):,.0f} | {num(u.get('expectancy_pct'))}% ({u['n_trades']}) |")

    a("\n## 5. 축별 진단\n")
    tr3 = V["x3"]["trailing"]
    a(f"- X3 트레일링: 트레일링 활성(+1R 도달) {tr3['n_trail_on']}건, 트레일링 손절 청산 {tr3['n_exit_trailing']}건 "
      f"(기대값 {num(tr3['trail_exit_trades'].get('expectancy_pct'))}%, 승률 {pct(tr3['trail_exit_trades'].get('win_rate'))}, 손익 합 {(tr3['trail_exit_trades'].get('total_pnl') or 0):,.0f}원), "
      f"활성 거래의 최종 손절 평균 상향폭 {num(tr3['avg_stop_raise_pct'])}%")
    a("\n**X3 구간별 트레일링 발동 + W1 대비 거래 대조 (진입일 기준 귀속)** — 거래 키 = 종목+신호일+진입일. '청산 차이' = 공통 거래 중 청산일·사유·수익률이 하나라도 다른 건수. "
      "'수량 차이' = 공통 거래 중 주식 수가 다른 건수 (슬롯 = 계좌의 20% 라 이전 구간 손익 차이로 달라질 수 있음, 수익률·기대값에는 영향 없음).\n")
    a("| 구간 | X3 거래 | 트레일링 활성 | 트레일링 청산 | W1 거래 | 거래 집합 | W1 에만 / X3 에만 | 청산 차이 | 수량 차이 |\n|---|---:|---:|---:|---:|---|---:|---:|---:|")
    for x in PER:
        tb, cp = tr3["by_period"][x], V["x3"]["vs_w1_by_period"][x]
        a(f"| {labels[x]} | {tb['n_trades']} | {tb['n_trail_on']} | {tb['n_exit_trailing']} | {cp['n_w1']} | {'동일' if cp['same_set'] else '상이'} | "
          f"{cp['only_w1']} / {cp['only_var']} | {cp['n_exit_diff']} | {cp['n_shares_diff']} |")
    a("\n" + x3_period_note(V["x3"]))
    a("\n**구간별 W1 대비 거래 대조 (전 변형)** — 칸 = '동일' (거래 집합·공통 거래 청산 모두 W1 과 같음) 또는 'W1 에만 a / 변형에만 b, 청산 차이 c'.\n")
    a("| 변형 | " + " | ".join(labels[x] for x in PER) + " |\n|---|" + "---|" * len(PER))
    for k in XK:
        a(f"| {k} | " + " | ".join(_cmp_cell(V[k]["vs_w1_by_period"][x]) for x in PER) + " |")
    h4 = V["x4"]["hold"]
    a(f"- X4 보유 15일: 시간청산 {h4['n_time_exit']}건 (기대값 {num(h4['time_exit_trades'].get('expectancy_pct'))}%, 손익 합 {(h4['time_exit_trades'].get('total_pnl') or 0):,.0f}원) / "
      f"W1 시간청산 {w['trades']['exit_reasons'].get('시간청산', 0)}건")
    a("\n**진입 시점 레짐별 거래 통계**\n")
    a("| 변형 | ON | REDUCED | CAUTION |\n|---|---|---|---|")
    fmt = lambda s: f"{s['n_trades']}건 / 기대값 {num(s['expectancy_pct'])}% / PF {num(s['profit_factor'])}" if s else "0건"
    for k in ["w1"] + XK:
        er = V[k].get("by_entry_regime") or {}
        a(f"| {k} | " + " | ".join(fmt(er.get(r)) for r in ("ON", "REDUCED", "CAUTION")) + " |")

    a("\n## 6. 각 가설의 근거 (Phase 0/1/2 수치)\n")
    a(f"- **X1 퇴화 신호 제외**: Phase 0 기준선 {EV['phase0_n_trades']}건 중 tgt1 ≤ 진입가 거래 {EV['phase0_n_trades_tgt1_below_entry']}건 "
      f"(swing_baseline_report: 원본 룰상 목표 tgt1 = 직전 스윙 고점이 현재가 이하일 수 있음). 이런 신호는 진입 당일 시가에 '목표' 청산되는 퇴화 거래가 되어 "
      f"Phase 0 청산 사유의 '목표' {EV['phase0_exit_reasons'].get('목표')}건 일부를 차지한다. 가설: 이런 슬롯 낭비를 다음 순위 신호로 대체하면 기대값이 오른다. "
      "(X1 판정은 SPEC 대로 신호가 기준 — 진입가 기준 146건과 집합이 다를 수 있다.)")
    tg = EV["phase0_tags"]
    a("- **X2 음수 태그 3종 제외**: Phase 0 태그 통계 — " + "; ".join(f"'{t}' {v['n_trades']}건 기대값 {v['expectancy_pct']:+.2f}% PF {v['profit_factor']:.2f}" for t, v in tg.items())
      + ". 같은 데이터의 사후 태그 통계에서 고른 것이므로 in-sample 선택 편향이 가장 큰 가설이다 (태그 간 상관·중복 미고려).")
    v5, v5n = EV["phase1_v5"], EV["phase1_v5_nomdd"]
    a(f"- **X3 트레일링**: Phase 1 V5 의 트레일링 정의만 차용. Phase 1 에서는 V1~V4 누적 위에 서킷·15일과 함께 들어가 단독 효과가 분리되지 않았다 "
      f"(V5 {v5['n_trades']}건 기대값 {v5['expectancy_pct']:+.2f}% MDD {v5['mdd']*100:.1f}%, 서킷 뺀 v5_nomdd {v5n['n_trades']}건 기대값 {v5n['expectancy_pct']:+.2f}%, "
      f"청산 중 트레일링 {v5n['exit_reasons'].get('트레일링', 0)}건). 가설: +1R 이후 이익 보호가 W1 의 손실 꼬리를 줄인다.")
    p2w1 = EV["phase2_w1"]
    a(f"- **X4 보유 15일**: Phase 1 V5 의 15일 상한만 차용 (역시 Phase 1 에서 단독 효과 미분리). Phase 2 W1 청산 사유: "
      + ", ".join(f"{x} {y}" for x, y in p2w1["exit_reasons"].items()) + " — 시간청산 거래의 비중이 큰 만큼 보유 단축 효과를 확인. 가설: 정체 포지션의 슬롯 회전이 기대값을 높인다.")
    a(f"- **X5 X1+X2**: 두 필터가 독립적으로 유효하다면 결합이 더 낫다는 가설. 공통 기반 W1 = Phase 2 유일한 기준선 개선 변형 "
      f"(W1 {p2w1['n_trades']}건 기대값 {p2w1['expectancy_pct']:+.3f}% MDD {p2w1['mdd']*100:.1f}% vs W0 {EV['phase2_w0']['expectancy_pct']:+.3f}% / {EV['phase2_w0']['mdd']*100:.1f}%).")

    a("\n## 7. 해석\n")
    a(interpretation(out))

    a("\n## 8. 구현 메모\n")
    a("- 엔진 추가 옵션 (기본 꺼짐): `drop_degenerate` (X1), `drop_tags` (X2) → `rules.signal_filter_reasons`. 스캔 단계에서 신호를 빼고 남은 순위가 진입 상한까지 슬롯을 채운다 (Phase 1 V1 필터와 같은 위치·방식). "
      "스캔 기록에 `sig_filtered` (종목·필터 전 순위·사유) 를 남긴다. 옵션이 없으면 경로·기록 모두 이전과 동일 (앵커 회귀 + Phase 1 비회귀 검사로 확인).")
    a("- X1: `tgt1 ≤ price` (price = 신호일 t 종가) 이면 제외, 동률도 제외. 그 외 RR/거리 조건 없음. X2: 태그 목록 원소와의 **정확한 문자열 일치**만 (부분 문자열 매칭 아님). "
      "X5: 두 조건 중 하나라도 걸리면 제외, 사유는 양쪽에 집계, 순 제외는 1건.")
    a("- X3: Phase 1 `trailing` 옵션 그대로 — 진입 이후 최고가(진입일 포함)가 +1R (진입체결가 + (진입체결가 − 구조적 손절)) 에 처음 도달한 뒤, 손절 = max(현재 손절, 최고가 − 2.0×ATR14(신호 시점 값 고정)), "
      "장 마감 후 갱신해 다음 거래일부터 적용. 사유 '트레일링' = 상향된 손절에 걸린 청산. 서킷·절반익절 없음, 보유 상한 20일.")
    a("- X4: `max_hold = 15` (보유일 = 진입일 1일째, 15일째 종가 시간청산). 그 외 W1 동일.")
    a("- 모든 X 변형은 W1 과 같은 확장 청산 경로(`_check_ext`)를 탄다. 앵커 W0/W1 은 Phase 2 `run_variant` 로 실행해 summary 항목 구조까지 Phase 2 와 같게 만든 뒤 비교했다.")
    a("- 데이터 한계: 단일 유니버스(71종목)·단일 경로·in-sample. 구간 B~D 는 1년 단위라 구간 기대값의 표본오차가 크다.")
    open(os.path.join(RES, "phase3_report.md"), "w").write("\n".join(L) + "\n")


def _cmp_cell(c):
    return "동일" if c["identical"] else f"W1 에만 {c['only_w1']} / 변형에만 {c['only_var']}, 청산 차이 {c['n_exit_diff']}"


def x3_period_note(v):
    """X3 구간별 실측 서술 (추론 없이 집계값만)."""
    out = []
    for x in PER:
        tb, cp = v["trailing"]["by_period"][x], v["vs_w1_by_period"][x]
        s = f"구간 {x}: 트레일링 활성 {tb['n_trail_on']}건, 트레일링 청산 {tb['n_exit_trailing']}건"
        if cp["identical"]:
            s += f" — W1 과 거래 집합 동일({cp['n_w1']}건), 공통 거래의 청산일·사유·수익률 전부 동일"
            if tb["n_trail_on"] and not tb["n_exit_trailing"]: s += " (활성된 거래도 상향 손절에 걸리지 않아 W1 과 같은 청산)"
            if cp["n_shares_diff"]: s += f"; 수량만 {cp['n_shares_diff']}건 다름 (계좌 크기 차이 → 원화 손익은 다르나 수익률 동일)"
        else:
            s += (f" — W1 과 다름: 거래 집합 {'동일' if cp['same_set'] else '상이'} (W1 에만 {cp['only_w1']}, X3 에만 {cp['only_var']}), "
                  f"공통 {cp['n_common']}건 중 청산 차이 {cp['n_exit_diff']}건")
        out.append(s)
    return "- " + "\n- ".join(out)


def interpretation(out):
    """판정 결과 서술 — 수치는 결과에서 직접 인용 (결과로 기준·정의를 바꾸지 않음)."""
    V, J = out["variants"], out["verdicts"]
    w = V["w1"]
    XK = [k for k, *_ in VARIANTS]
    L = []
    passed = [k for k in XK if J[k]["pass"]]
    for k in XK:
        e, t = V[k]["equity"], V[k]["trades"]
        L.append(f"- **{k}** ({V[k]['label']}): 기대값 {t['expectancy_pct']:+.3f}% (W1 {w['trades']['expectancy_pct']:+.3f}%), MDD {e['mdd']*100:.1f}% (W1 {w['equity']['mdd']*100:.1f}%), "
                 f"CAGR {e['cagr']*100:.2f}% (W1 {w['equity']['cagr']*100:.2f}%), 거래 {t['n_trades']}건, 구간 W1 이상 {J[k]['checks']['periods_not_worse_ge3']['n_not_worse']}/4 → "
                 f"**{J[k]['verdict']}**" + (f" ({'; '.join(J[k]['fail_reasons'])})" if J[k]["fail_reasons"] else ""))
        bp = J[k]["checks"]["periods_not_worse_ge3"]["by_period"]
        tie = [x for x, v in bp.items() if v["value"] is not None and v["value"] == v["w1"]]
        for x in tie:   # 같은 평균만으로 거래 동일성을 추론하지 않고 구간별 대조 실측을 인용
            cp = V[k]["vs_w1_by_period"][x]
            tb = V[k].get("trailing", {}).get("by_period", {}).get(x)
            trail = f"트레일링 활성 {tb['n_trail_on']}건·트레일링 청산 {tb['n_exit_trailing']}건, " if tb else ""
            fact = (f"{trail}W1 과 거래 집합(종목+신호일+진입일) {cp['n_w1']}건 동일·공통 거래의 청산일·사유·수익률 전부 동일 (실측)"
                    + (f", 수량만 {cp['n_shares_diff']}건 다름 (계좌 크기 차이, 수익률 무관)" if cp["n_shares_diff"] else "")
                    + (" — 트레일링은 활성됐으나 상향 손절에 걸린 청산이 없어 청산·수익률이 W1 과 같다" if tb and tb["n_trail_on"] and not tb["n_exit_trailing"] else "")
                    if cp["identical"] else
                    f"{trail}W1 과 거래가 다름 (W1 에만 {cp['only_w1']}, 변형에만 {cp['only_var']}, 청산 차이 {cp['n_exit_diff']}) — 평균만 같음 (실측)")
            L.append(f"  - 구간 {x} 는 기대값이 W1 과 정확히 같은 값: {fact}. 사전등록 기준 '나쁘지 않음(≥)' 에 따라 W1 이상으로 집계")
    if passed:
        L.append(f"\n- 기준 통과: {', '.join(passed)} — **라이브 페이퍼 추적 후보**일 뿐 확정이 아니다. 같은 데이터에서 5개를 비교한 결과이며(다중비교), 가설 자체가 이 데이터에서 나왔다. "
                 "채택 전 라이브 페이퍼 추적(향후 데이터)으로 W1 대비 우위가 유지되는지 확인해야 한다.")
    else:
        L.append("\n- 사전등록 기준을 모두 통과한 변형은 없다. W1 이 현재 최선 변형으로 유지되며, 기준은 결과를 본 뒤 바꾸지 않는다.")
    return "\n".join(L)


if __name__ == "__main__":
    main()
