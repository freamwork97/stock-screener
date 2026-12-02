#!/usr/bin/env python3
"""Phase 2 — 방어 룰 단독 적용 백테스트 (W0~W4, SPEC_PHASE2.md). 각 변형 = 기준선(V0) + 룰 1개. 설계 고정값만, 튜닝 없음.
엔진은 Phase 0/1 의 simulate.run(rules=...) 옵션을 그대로 재사용한다 (Phase 2 추가 옵션: regime_cap, skip_bad_stop).
Usage: python3 backtest/phase2/run_phase2.py"""
import os, sys, json, time, contextlib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BT = os.path.dirname(HERE)
for p in (os.path.join(BT, "phase1"), BT):
    if p not in sys.path: sys.path.insert(0, p)
import data as D
import simulate as SIM
import metrics as M
import rules as RL
import run_swing_baseline as B
import run_phase1 as P1   # compare_trades / regression_check / regime_stats / by_col 재사용

RES = os.path.join(HERE, "results")
KOSDAQ_COUNT = P1.KOSDAQ_COUNT

# 단독 룰 정의 (각 dict 에 활성 룰 1개만). W2 는 W1 의 레짐 상한표만 바꾼 레짐 변형.
W1 = {"regime": True}
W2 = {"regime": True, "regime_cap": RL.REGIME_CAP_HARDOFF}
W3 = {"risk_frac": RL.RISK_FRAC, "skip_bad_stop": True}
W4 = {"partial": True}
VARIANTS = [
    ("w0", "W0 기준선 (= Phase 1 V0)", None),
    ("w1", "W1 레짐만 (단계형 ON/REDUCED≤3/CAUTION≤2)", W1),
    ("w2", "W2 레짐 하드오프 (CAUTION 신규 0) — 사후 가설", W2),
    ("w3", "W3 리스크 사이징만 (0.7%, 구조적 손절)", W3),
    ("w4", "W4 절반 익절만 (tgt1 절반 → 본전·tgt2)", W4),
]
# 룰 키 → 룰 이름. 한 변형에서 활성화되는 룰 '그룹'은 정확히 1개여야 한다 (assert_single_rule).
RULE_GROUP = {"stop_cap": "stop_cap", "regime": "regime", "regime_cap": "regime", "risk_frac": "risk",
              "skip_bad_stop": "risk", "partial": "partial", "max_hold": "max_hold", "weekly_cb": "weekly_cb",
              "mdd_cb": "mdd_cb", "trailing": "trailing"}


def active_groups(rules):
    return sorted({RULE_GROUP[k] for k, v in (rules or {}).items() if v not in (None, False)})


def assert_single_rule(rules):
    unknown = set(rules or {}) - set(RULE_GROUP)
    assert not unknown, f"알 수 없는 룰 키 {unknown}"
    g = active_groups(rules)
    assert len(g) == 1, f"단독 변형은 룰 그룹 1개만 활성화해야 함: {g}"
    return g[0]


def prev_equity(eq, dates):
    """각 진입일의 직전 거래일 종가 평가액 (첫 거래일이면 초기자본) — W3 사이징 기준값 재구성용."""
    s = eq["equity"]
    pos = s.index.searchsorted(pd.to_datetime(dates))
    return np.array([float(s.iloc[k - 1]) if k > 0 else float(SIM.INITIAL_CAPITAL) for k in pos])


def risk_stats(tr, eq, scans):
    """W3: 비정상 손절 건너뜀 건수 + 포지션별 실제 리스크액 분포 + 상한(20%) 구속 비율."""
    skipped = [dict(x, scan_day=s["scan_day"]) for s in scans for x in s.get("skipped_bad_stop", [])]
    out = {"skipped_bad_stop": len(skipped),
           "skipped_by_reason": {k: sum(1 for x in skipped if x["reason"] == k) for k in sorted({x["reason"] for x in skipped})},
           "skipped_list": skipped}
    if not len(tr): return out
    ep = prev_equity(eq, tr["entry_date"])
    risk = tr["shares"] * (tr["entry_px"] - tr["stop"])            # 명목 리스크 (진입체결가 − 구조적 손절가) × 수량, 비용 제외
    dist = (tr["entry_px"] - tr["stop"]) / tr["entry_px"]
    desired = ep * RL.RISK_FRAC / dist
    slot = SIM.INITIAL_CAPITAL * SIM.SLOT_FRACTION
    q = lambda s, x: float(np.quantile(s, x))
    out.update({
        "risk_amt": {"median": q(risk, .5), "p10": q(risk, .1), "p25": q(risk, .25), "p75": q(risk, .75), "p90": q(risk, .9),
                     "mean": float(risk.mean()), "min": float(risk.min()), "max": float(risk.max())},
        "risk_pct_of_equity": {"median": q(risk / ep * 100, .5), "p10": q(risk / ep * 100, .1), "p90": q(risk / ep * 100, .9),
                               "max": float((risk / ep * 100).max())},
        "stop_dist_pct": {"median": q(dist * 100, .5), "p10": q(dist * 100, .1), "p90": q(dist * 100, .9)},
        "position_cost": {"median": q(tr["cost"], .5), "mean": float(tr["cost"].mean()), "min": float(tr["cost"].min()),
                          "max": float(tr["cost"].max())},
        "n_cap_bound": int((desired >= slot).sum()),          # 리스크 산식 금액 ≥ 초기자본 20% → 상한 구속 (= 기준선과 같은 금액)
        "n_risk_bound": int((desired < slot).sum()),
        "cap_bound_share": float((desired >= slot).mean()),
    })
    return out


def _bucket_stats(g, tot_cost):
    r = g["ret_pct"].astype(float)
    return {"n": int(len(g)), "stop_dist_median_pct": float(g["dist"].median() * 100),
            "stop_dist_range_pct": [float(g["dist"].min() * 100), float(g["dist"].max() * 100)],
            "avg_weight_pct": float(g["w"].mean() * 100), "avg_cost": float(g["cost"].mean()),
            "cost_share": float(g["cost"].sum() / tot_cost), "win_rate": float((r > 0).mean()),
            "expectancy_pct": float(r.mean()), "expectancy_se_pct": float(r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else None,
            "capital_weighted_ret_pct": float(g["pnl"].sum() / g["cost"].sum() * 100), "pnl": float(g["pnl"].sum())}


def stop_tercile_decomp(tr3, eq3, tr0, eq0):
    """W3 원인 분해 (진단, 룰 아님): 손절거리율 3분위(W3 거래 기준 경계)별 평균 포지션 비중(원가/진입 직전 평가액)·
    동일가중 기대값·자본가중 수익률. 같은 경계를 균일 사이징인 W0 거래에도 적용해, 손절거리와 성과의 관계가 사이징과 무관하게
    신호 자체에 있는지 본다. 또 W3 의 (자본가중 − 동일가중) 격차를 분위 간(between: 비중 쏠림 × 분위 기대값) /
    분위 내(within: 같은 분위 안에서 큰 포지션의 성과 차) 성분으로 정확히 분해한다."""
    def prep(tr, eq):
        t = tr.assign(cost=_cost(tr).astype(float))
        t["dist"] = (t["entry_px"] - t["stop"]) / t["entry_px"]
        t["w"] = t["cost"] / prev_equity(eq, t["entry_date"])
        return t
    t3, t0 = prep(tr3, eq3), prep(tr0, eq0)
    cuts = [float(x) for x in np.quantile(t3["dist"], [1 / 3, 2 / 3])]
    names = ("near", "mid", "far")
    out = {"cuts_pct": [c * 100 for c in cuts], "buckets": list(names)}
    for nm, t in (("w3", t3), ("w0", t0)):
        b = np.digitize(t["dist"], cuts)
        out[nm] = {names[i]: _bucket_stats(t[b == i], t["cost"].sum()) for i in range(3) if (b == i).any()}
        out[nm + "_n_dist_ge_100"] = int((t["dist"] >= 1).sum())   # stop ≤ 0 (정지일 저가 0 아티팩트) → far 분위에 들어감
        out[nm + "_spearman"] = {"weight_vs_ret": float(t["w"].corr(t["ret_pct"], method="spearman")),
                                 "dist_vs_ret": float(t["dist"].corr(t["ret_pct"], method="spearman"))}
    # 격차 분해 (ret_pct = pnl/cost 이므로 자본가중 = Σ(ret·cost)/Σcost):
    #   cw − ew = Σ_k s_k·(cw_k − ew_k)  [within]  +  Σ_k (s_k − n_k/N)·ew_k  [between],  s_k = 분위 원가 비중
    bs, n3 = out["w3"], len(t3)
    ew = float(t3["ret_pct"].mean())
    cw = float(t3["pnl"].sum() / t3["cost"].sum() * 100)
    within = sum(bs[k]["cost_share"] * (bs[k]["capital_weighted_ret_pct"] - bs[k]["expectancy_pct"]) for k in bs)
    between = sum((bs[k]["cost_share"] - bs[k]["n"] / n3) * bs[k]["expectancy_pct"] for k in bs)
    out["w3_gap"] = {"equal_weighted_pct": ew, "capital_weighted_pct": cw, "gap_pct": cw - ew,
                     "between_buckets_pct": between, "within_buckets_pct": within}
    return out


@contextlib.contextmanager
def slot_fraction(frac):
    """보조 분석용: 엔진의 슬롯 비율을 일시적으로 바꾼다 (rules=None 기준선 경로 그대로, 슬롯 금액만 변경). 끝나면 원복."""
    old = SIM.SLOT_FRACTION
    SIM.SLOT_FRACTION = frac
    try: yield
    finally: SIM.SLOT_FRACTION = old


def run_scaled_baseline(uni, cache, bench, inv_target, inv_w0):
    """해석 보조 (정식 변형 아님): 기준선의 슬롯 비율을 W3 평균 투입비율/W0 평균 투입비율 배로 균일 축소한 반사실.
    축소 비율은 W0·W3 결과에서 기계적으로 한 번 정하고, 맞추기 위한 반복 조정은 하지 않는다."""
    frac = SIM.SLOT_FRACTION * inv_target / inv_w0
    with slot_fraction(frac):
        eq, tr, scans = SIM.run(uni, rules=None, scan_cache=cache)
    es, ts = M.equity_stats(eq["equity"], eq["n_pos_day"]), M.trade_stats(tr)
    res = {"slot_fraction": frac, "scale": inv_target / inv_w0, "equity": es, "trades": ts,
           "periods": M.period_report(eq["equity"], tr, bench), "avg_n_pos": float(eq["n_pos_day"].mean()),
           "avg_invested_frac": float(((eq["equity"] - eq["cash"]) / eq["equity"]).iloc[:-1].mean()),
           "capital_weighted_ret_pct": float(tr["pnl"].sum() / _cost(tr).sum() * 100) if len(tr) else None}
    print(f"  aux w0_scaled (slot {frac*100:.2f}%): CAGR {B.pct(es['cagr'])} MDD {B.pct(es['mdd'])} Sharpe {B.num(es['sharpe'])} "
          f"inv {B.pct(res['avg_invested_frac'])} N {ts['n_trades']}", flush=True)
    return res, eq, tr


def partial_stats(tr):
    """W4: 부분청산 건수와 부분청산 거래(부분+잔량 합산 1건)의 성과, 비부분청산 거래 성과."""
    if not len(tr): return {"n_partial": 0}
    pt, npt = tr[tr["partial"]], tr[~tr["partial"]]
    keep = ("n_trades", "win_rate", "profit_factor", "expectancy_pct", "avg_hold_days", "total_pnl", "exit_reasons")
    sp, sn = M.trade_stats(pt), M.trade_stats(npt)
    return {"n_partial": int(len(pt)), "partial_trades": {k: sp.get(k) for k in keep},
            "non_partial_trades": {k: sn.get(k) for k in keep},
            "partial_leg_pnl": float((pt["partial_shares"] * pt["partial_fill"] * (1 - SIM.SLIP_SELL) * (1 - SIM.SELL_FEE - SIM.SELL_TAX)
                                      - pt["cost"] * pt["partial_shares"] / pt["shares"]).sum()) if len(pt) else 0.0,
            "n_single_share_full_exit": int(((tr["shares"] == 1) & (tr["reason"] == "목표")).sum())}


def regime_at(tr, idx):
    """진단용 분류 (룰 아님): 거래의 신호일 레짐. W0 거래를 레짐별로 쪼개 W1/W2 해석 보조."""
    if not len(tr): return tr.assign(regime_dx=[])
    return tr.assign(regime_dx=[RL.regime(idx, pd.Timestamp(t))[0] for t in tr["signal_date"]])


def isolation_check(key, rules, tr, scans):
    """런타임 단독성 확인: 다른 룰의 흔적이 결과에 없는지."""
    slot = SIM.INITIAL_CAPITAL * SIM.SLOT_FRACTION
    g = active_groups(rules)
    chk = {"active_groups": g}
    if not len(tr): return chk
    ext = "stop_struct" in tr
    if ext:
        chk["stop_is_structural"] = bool(np.allclose(tr["stop"], tr["stop_struct"]))     # 손절캡 미적용
    chk["max_hold_le_20"] = bool((tr["hold_days"] <= SIM.MAX_HOLD).all())
    chk["no_trailing"] = bool(not ext or not tr["trail_on"].any())
    chk["no_partial"] = bool(not ext or not tr["partial"].any()) if "partial" not in g else None
    chk["no_regime_tag"] = bool(not ext or tr["regime"].isna().all()) if "regime" not in g else None
    chk["no_regime_in_scans"] = all("regime" not in s for s in scans) if "regime" not in g else None
    chk["no_circuit_in_scans"] = all("weekly_cb" not in s and "mdd_mode" not in s for s in scans)
    if "risk" not in g:   # 슬롯 20% 고정: 원가 ≤ 슬롯, 한 주 더 사면 슬롯 초과 (현금 부족 시는 현금 구속)
        chk["slot_sizing"] = bool((tr["cost"] if ext else tr["shares"] * tr["entry_px"] * (1 + SIM.BUY_FEE)).le(slot + 1e-6).all())
        chk["no_risk_frac"] = bool(not ext or tr["risk_frac"].isna().all())
    return chk


def _cost(tr):
    return tr["cost"] if "cost" in tr else tr["shares"] * tr["entry_px"] * (1 + SIM.BUY_FEE)   # 기준선 trades 엔 cost 컬럼 없음 (entry_px 반올림 오차 무시)


def run_variant(uni, idx, cache, bench, key, label, rules):
    t0 = time.time()
    if rules: assert_single_rule(rules)
    eq, tr, scans = SIM.run(uni, rules=rules, index_data=idx, scan_cache=cache)
    es = M.equity_stats(eq["equity"], eq["n_pos_day"])
    ts = M.trade_stats(tr)
    periods = M.period_report(eq["equity"], tr, bench)
    res = {"key": key, "label": label, "rules": rules or {}, "equity": es, "trades": ts, "periods": periods,
           "by_setup": M.group_stats(tr, "setup"), "n_scans": len(scans),
           "n_scans_with_slots": sum(1 for s in scans if s["slots"] > 0),
           "n_scans_with_entries": sum(1 for s in scans if s["picks"]),
           "avg_picks_per_scan": float(np.mean([len(s["picks"]) for s in scans])),
           "avg_n_pos": float(eq["n_pos_day"].mean()),
           "avg_invested_frac": float(((eq["equity"] - eq["cash"]) / eq["equity"]).iloc[:-1].mean()),   # 종가 기준 투입비율 (마지막 날 = 종료청산 후 제외)
           "capital_weighted_ret_pct": float(tr["pnl"].sum() / _cost(tr).sum() * 100) if len(tr) else None,
           "isolation": isolation_check(key, rules, tr, scans)}
    if rules and rules.get("regime"):
        res["regime"] = P1.regime_stats(scans)
        res["by_entry_regime"] = P1.by_col(tr, "regime")
        caps = rules.get("regime_cap", RL.REGIME_CAP)
        res["regime_caps"] = caps
        res["caution_scans"] = {"n": sum(1 for s in scans if s.get("regime") == "CAUTION"),
                                "n_with_entries": sum(1 for s in scans if s.get("regime") == "CAUTION" and s["picks"]),
                                "n_entries": sum(len(s["picks"]) for s in scans if s.get("regime") == "CAUTION")}
        res["picks_by_regime"] = {r: sum(len(s["picks"]) for s in scans if s.get("regime") == r) for r in ("ON", "REDUCED", "CAUTION")}
    if rules and rules.get("risk_frac"):
        res["risk"] = risk_stats(tr, eq, scans)
    if rules and rules.get("partial"):
        res["partial"] = partial_stats(tr)
    print(f"  {key}: {time.time()-t0:.0f}s  CAGR {B.pct(es['cagr'])} MDD {B.pct(es['mdd'])} Calmar {B.num(es['calmar'])} "
          f"PF {B.num(ts.get('profit_factor'))} Exp {B.num(ts.get('expectancy_pct'))}% N {ts['n_trades']}", flush=True)
    return res, eq, tr


P1_CHECK = os.path.join(RES, "phase1_regression_check.json")


def load_phase1_check():
    """verify_phase1_regression.py 산출물 요약. 파일이 없거나 엔진이 검증 이후 수정됐으면 그 상태를 그대로 보고한다 (주장 생성 안 함)."""
    if not os.path.exists(P1_CHECK):
        return {"status": "missing", "file": os.path.relpath(P1_CHECK, BT)}
    with open(P1_CHECK) as f: c = json.load(f)
    eng = {f: pd.Timestamp(os.path.getmtime(os.path.join(BT, f)), unit="s").isoformat(timespec="seconds") for f in ("simulate.py", "rules.py")}
    stale = eng != c.get("engine_files")
    return {"status": "stale" if stale else ("match" if c["all_match"] else "mismatch"), "file": os.path.relpath(P1_CHECK, BT),
            "generated": c["generated"], "all_match": c["all_match"], "engine_files_at_check": c.get("engine_files"), "engine_files_now": eng,
            "variants": {k: {x: v[x] for x in ("summary_identical", "trades_csv_identical", "equity_csv_identical", "match", "n_trades")}
                         for k, v in c["variants"].items()}}


def main():
    t0 = time.time()
    os.makedirs(RES, exist_ok=True)
    print("[1/4] data ...", flush=True)
    uni, failed = D.load_universe(False)
    cal = SIM.trading_calendar(uni)
    kospi, kospi_info = D.load_index("KOSPI", start=cal[0], end=cal[-1])
    kosdaq, kosdaq_info = D.load_index("KOSDAQ", start=cal[0], end=cal[-1], count=KOSDAQ_COUNT)
    idx = {"KOSPI": kospi, "KOSDAQ": kosdaq}
    print(f"  universe {len(uni)}, KOSPI {kospi_info}, KOSDAQ {kosdaq_info}", flush=True)
    bench, bmeta = B.build_benchmark(cal, uni, False)

    print("[2/4] variants ...", flush=True)
    cache = {}
    results, eqs, trs = {}, {}, {}
    for key, label, rules in VARIANTS:
        results[key], eqs[key], trs[key] = run_variant(uni, idx, cache, bench, key, label, rules)

    print("[3/4] regression W0 vs Phase 0 baseline / Phase 1 V0 ...", flush=True)
    w0 = results["w0"]
    reg = P1.regression_check(w0["equity"], w0["trades"], w0["periods"], trs["w0"])
    p1v0 = os.path.join(BT, "phase1", "results", "trades_v0.csv")
    p1_diffs = P1.compare_trades(pd.read_csv(p1v0, encoding="utf-8-sig", dtype={"code": str}), trs["w0"]) if os.path.exists(p1v0) else ["phase1 trades_v0.csv 없음"]
    reg["phase1_v0_trades_identical"] = not p1_diffs
    reg["phase1_v0_diffs"] = [list(map(str, x)) for x in p1_diffs]
    print(f"  regression match = {reg['match']} {reg['diffs'][:5]} / Phase1 V0 trades identical = {not p1_diffs}", flush=True)
    # 진단: W0 거래를 신호일 레짐으로 분류 (룰 적용 아님)
    dx = regime_at(trs["w0"], idx)
    w0["by_signal_regime_dx"] = P1.by_col(dx, "regime_dx")
    # 진단: W3 손절거리 3분위 분해 + 해석 보조 반사실 (균일 축소 기준선, 정식 변형 아님 — variants 표에 넣지 않음)
    results["w3"]["risk"]["stop_tercile"] = stop_tercile_decomp(trs["w3"], eqs["w3"], trs["w0"], eqs["w0"])
    aux_res, aux_eq, aux_tr = run_scaled_baseline(uni, cache, bench, results["w3"]["avg_invested_frac"], w0["avg_invested_frac"])
    p1chk = load_phase1_check()
    print(f"  Phase 1 regression check file: {p1chk.get('status')}", flush=True)

    print("[4/4] write ...", flush=True)
    out = {"generated": pd.Timestamp.now().isoformat(timespec="seconds"),
           "spec": "backtest/SPEC_PHASE2.md", "calendar": {"start": str(cal[0].date()), "end": str(cal[-1].date()), "days": len(cal)},
           "universe": {"loaded": len(uni), "failed": failed},
           "index_data": {"KOSPI": kospi_info, "KOSDAQ": {**kosdaq_info, "count": KOSDAQ_COUNT}},
           "benchmark": {"kind": bmeta["kind"], **M.equity_stats(bench)},
           "params": {"REGIME_CAP": RL.REGIME_CAP, "REGIME_CAP_HARDOFF": RL.REGIME_CAP_HARDOFF, "RISK_FRAC": RL.RISK_FRAC,
                      "SLOT_FRACTION": SIM.SLOT_FRACTION, "MAX_HOLD": SIM.MAX_HOLD, "MAX_POS": SIM.MAX_POS},
           "regression_w0": reg, "phase1_regression": p1chk, "variants": results,
           "aux": {"w0_scaled": {"label": "보조: 기준선 슬롯 균일 축소 (W3 평균 투입비율에 맞춤, 해석 보조용 — 정식 변형 아님)", **aux_res}}}
    json.dump(B.jsonable(out), open(os.path.join(RES, "phase2_summary.json"), "w"), ensure_ascii=False, indent=1, default=str)
    for key in results:
        e = eqs[key]
        pd.DataFrame({"date": e.index.date, "equity": e["equity"].round(0).values, "benchmark": bench.round(0).values,
                      "cash": e["cash"].round(0).values, "n_pos": e["n_pos"].values, "n_pos_day": e["n_pos_day"].values}
                     ).to_csv(os.path.join(RES, f"equity_{key}.csv"), index=False)
        trs[key].to_csv(os.path.join(RES, f"trades_{key}.csv"), index=False, encoding="utf-8-sig")
    pd.DataFrame({"date": aux_eq.index.date, "equity": aux_eq["equity"].round(0).values, "cash": aux_eq["cash"].round(0).values,
                  "n_pos": aux_eq["n_pos"].values, "n_pos_day": aux_eq["n_pos_day"].values}).to_csv(os.path.join(RES, "aux_equity_w0_scaled.csv"), index=False)
    aux_tr.to_csv(os.path.join(RES, "aux_trades_w0_scaled.csv"), index=False, encoding="utf-8-sig")
    write_report(out)
    print(f"done in {time.time()-t0:.0f}s → {RES}")


# ---------------- report ----------------
PER = [k for k, *_ in M.PERIODS[1:]]
KEYS = [k for k, *_ in VARIANTS]


def _d(a, b, scale=100, unit="%p", nd=1):
    if a is None or b is None or not (np.isfinite(a) and np.isfinite(b)): return "-"
    return f"{(a - b) * scale:+.{nd}f}{unit}"


def write_report(out):
    pct, num = B.pct, B.num
    V = out["variants"]
    z = V["w0"]
    L = []; a = L.append
    a("# Phase 2 방어 룰 단독 적용 백테스트 리포트\n")
    a(f"- 생성: {out['generated']} / SPEC: `{out['spec']}` / 기간 {out['calendar']['start']} ~ {out['calendar']['end']} ({out['calendar']['days']} 거래일), 유니버스 {out['universe']['loaded']}종목")
    a("- 각 변형 = **V0 기준선 + 룰 1개** (W2 는 W1 의 레짐 상한표만 바꾼 레짐 변형). V1(2ATR 손절캡·7% 제외·RR 1.5)은 쓰지 않는다. "
      "체결·비용·익일 시가 진입·손절 우선·보유 20일·5슬롯은 전부 기준선과 동일. 파라미터는 Phase 1 설계 고정값, **튜닝 없음**.")
    ki, kd = out["index_data"]["KOSPI"], out["index_data"]["KOSDAQ"]
    a(f"- 지수 (W1/W2 레짐): KOSPI {ki['bars']} bars {ki['first']}~{ki['last']}, KOSDAQ count={kd['count']} {kd['bars']} bars {kd['first']}~{kd['last']} (Phase 1 과 동일 캐시)")
    a(f"- 벤치마크: {out['benchmark']['kind']} — CAGR {pct(out['benchmark']['cagr'])}, MDD {pct(out['benchmark']['mdd'])}")
    r = out["regression_w0"]
    a(f"- **W0 회귀 검사: {'일치 ✅' if r['match'] else '불일치 ❌'}** — swing_baseline.json 핵심 지표 {r['n_compared_keys']}개 항목 + Phase 0 trades.csv 전 컬럼 "
      f"(Phase 1 강화 compare_trades: 컬럼·순서·행 수·dtype 종류·NaN/inf 위치, 실수 rtol 1e-9) 일치={r['trades_csv_identical']} / "
      f"Phase 1 trades_v0.csv 전 컬럼 일치={r['phase1_v0_trades_identical']}" + ("" if r["match"] else f" / 차이: {r['diffs']}"))
    c = out.get("phase1_regression") or {"status": "missing"}
    if c["status"] == "missing":
        a("- **Phase 1 변형 비회귀: 미검증** — `phase2/verify_phase1_regression.py` 결과 파일이 없다. Phase 2 엔진 변경 후 Phase 1 V1~V5·v5_nomdd 가 그대로인지는 확인되지 않았다.")
    else:
        bad = [k for k, v in c["variants"].items() if not v["match"]]
        a(f"- **Phase 1 변형 비회귀 ({c['file']}, {c['generated']}): "
          + ({"match": "일치 ✅", "mismatch": "불일치 ❌", "stale": "검증 후 엔진 수정됨 — 재검증 필요 ⚠"}[c["status"]]) + "** — "
          f"현재 엔진으로 Phase 1 변형 {len(c['variants'])}개 ({', '.join(c['variants'])}) 재실행 → 저장된 phase1_summary.json 변형 항목 전체(실수 rtol 1e-12) + "
          f"trades_<key>.csv 전 컬럼(compare_trades) + equity_<key>.csv 전 컬럼(정확 일치) 비교"
          + (f" / 불일치 변형: {', '.join(bad)}" if bad else " / 전 변형 3종 비교 모두 일치")
          + (f" / 검증 시점 엔진 mtime {c['engine_files_at_check']} ≠ 현재 {c['engine_files_now']}" if c["status"] == "stale" else ""))
    iso = {k: V[k]["isolation"] for k in KEYS[1:]}
    a("- 단독성 런타임 확인: " + "; ".join(f"{k} 활성 룰={','.join(v['active_groups'])}" for k, v in iso.items())
      + " — 각 변형에서 손절=구조적 손절, 보유 ≤20일, 트레일링·서킷 없음, (사이징 룰 아닌 변형) 원가 ≤ 슬롯 20%, (레짐 룰 아닌 변형) 레짐 판정 없음 → "
      + ("전부 통과 ✅" if all(all(x is not False for x in v.values()) for v in iso.values()) else f"실패 ❌ {iso}"))

    a("\n## 1. 변형별 핵심 지표 vs V0 (전체 기간)\n")
    a("| 변형 | CAGR | MDD | Calmar | Sharpe | PF | 기대값 | 승률 | 거래수 | 노출률 | 총수익률 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in KEYS:
        e, t = V[k]["equity"], V[k]["trades"]
        a(f"| {V[k]['label']} | {pct(e['cagr'])} | {pct(e['mdd'])} | {num(e['calmar'])} | {num(e['sharpe'])} | {num(t.get('profit_factor'))} | "
          f"{num(t.get('expectancy_pct'))}% | {pct(t.get('win_rate'))} | {t['n_trades']} | {pct(e['exposure'])} | {pct(e['total_return'])} |")
    a("\n**V0 대비 차이** (ΔMDD 양수 = 낙폭 축소)\n")
    a("| 변형 | ΔCAGR | ΔMDD | ΔCalmar | ΔSharpe | ΔPF | Δ기대값 | Δ승률 | Δ거래수 | Δ노출률 | Δ총수익률 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in KEYS[1:]:
        e, t, ze, zt = V[k]["equity"], V[k]["trades"], z["equity"], z["trades"]
        a(f"| {k} | {_d(e['cagr'], ze['cagr'])} | {_d(e['mdd'], ze['mdd'])} | {_d(e['calmar'], ze['calmar'], 1, '', 2)} | {_d(e['sharpe'], ze['sharpe'], 1, '', 2)} | "
          f"{_d(t['profit_factor'], zt['profit_factor'], 1, '', 2)} | {_d(t['expectancy_pct'], zt['expectancy_pct'], 1, '%p', 2)} | {_d(t['win_rate'], zt['win_rate'])} | "
          f"{t['n_trades'] - zt['n_trades']:+d} | {_d(e['exposure'], ze['exposure'])} | {_d(e['total_return'], ze['total_return'])} |")
    a("\n| 변형 | 평균익 | 평균손 | 최대연속손실 | 평균보유 | 평균 보유종목수 | 평균 투입비율 | 자본가중 수익률 | 청산 사유 |\n|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for k in KEYS:
        t = V[k]["trades"]
        a(f"| {k} | {num(t.get('avg_win_pct'))}% | {num(t.get('avg_loss_pct'))}% | {t.get('max_consec_losses')} | {num(t.get('avg_hold_days'), 1)} | {num(V[k]['avg_n_pos'])} | {pct(V[k]['avg_invested_frac'])} | {num(V[k]['capital_weighted_ret_pct'])}% | "
          + ", ".join(f"{x} {y}" for x, y in t.get("exit_reasons", {}).items()) + " |")

    a("\n- 평균 투입비율 = 매일 종가 기준 (평가액 − 현금)/평가액 의 평균. 자본가중 수익률 = Σ손익 / Σ매입원가 (기대값은 거래당 단순평균 — 사이징이 다른 W3 는 둘이 갈린다).")
    a("\n## 2. 구간별 분해 (진입일 기준 거래 귀속, Phase 1 과 동일 방식)\n")
    labels = {p["key"]: p["label"] for p in z["periods"]}
    a("### 기대값 (거래당 %, 괄호 = 거래수)\n")
    a("| 변형 | " + " | ".join(labels[x] for x in ["ALL"] + PER) + " |\n|---|" + "---:|" * (1 + len(PER)))
    for k in KEYS:
        ps = {p["key"]: p for p in V[k]["periods"]}
        a(f"| {k} | " + " | ".join(f"{num(ps[x].get('expectancy_pct'))}% ({ps[x]['n_trades']})" for x in ["ALL"] + PER) + " |")
    a("\n### Δ기대값 vs V0 (%p)\n")
    a("| 변형 | " + " | ".join(labels[x] for x in PER) + " | 개선 구간 수 |\n|---|" + "---:|" * (len(PER) + 1))
    zp = {p["key"]: p for p in z["periods"]}
    for k in KEYS[1:]:
        ps = {p["key"]: p for p in V[k]["periods"]}
        ds = [(ps[x].get("expectancy_pct"), zp[x].get("expectancy_pct")) for x in PER]
        a(f"| {k} | " + " | ".join(_d(x, y, 1, "", 2) for x, y in ds) + f" | {sum(1 for x, y in ds if x is not None and y is not None and x > y)}/4 |")
    a("\n### 구간 MDD / 구간 수익률\n")
    a("| 변형 | " + " | ".join(f"{labels[x]} MDD / 수익률" for x in PER) + " |\n|---|" + "---:|" * len(PER))
    for k in KEYS:
        ps = {p["key"]: p for p in V[k]["periods"]}
        a(f"| {k} | " + " | ".join(f"{pct(ps[x].get('mdd'))} / {pct(ps[x].get('return'))}" for x in PER) + " |")
    a("| 벤치 | " + " | ".join(f"{pct(zp[x].get('bench_mdd'))} / {pct(zp[x].get('bench_return'))}" for x in PER) + " |")
    a("\n### 구간 PF\n")
    a("| 변형 | " + " | ".join(labels[x] for x in PER) + " |\n|---|" + "---:|" * len(PER))
    for k in KEYS:
        ps = {p["key"]: p for p in V[k]["periods"]}
        a(f"| {k} | " + " | ".join(num(ps[x].get('profit_factor')) for x in PER) + " |")

    a("\n## 3. 룰별 진단 통계\n")
    a("### W1 / W2 — 레짐\n")
    rg = V["w1"]["regime"]
    a("| 스캔 레짐 분포 | ON | REDUCED | CAUTION |\n|---|---:|---:|---:|")
    a(f"| 전체 | {rg['total'].get('ON',0)} | {rg['total'].get('REDUCED',0)} | {rg['total'].get('CAUTION',0)} |")
    for x in PER:
        b = rg["by_period"].get(x, {})
        a(f"| {labels[x]} | {b.get('ON',0)} | {b.get('REDUCED',0)} | {b.get('CAUTION',0)} |")
    a("\n**진입 시점 레짐별 거래 통계**\n")
    a("| 변형 | ON | REDUCED | CAUTION |\n|---|---|---|---|")
    fmt = lambda s: f"{s['n_trades']}건 / 기대값 {num(s['expectancy_pct'])}% / PF {num(s['profit_factor'])}" if s else "0건"
    for k in ("w1", "w2"):
        er = V[k]["by_entry_regime"] or {}
        a(f"| {k} | " + " | ".join(fmt(er.get(r)) for r in ("ON", "REDUCED", "CAUTION")) + " |")
    dx = z.get("by_signal_regime_dx") or {}
    a("| (진단) W0 거래를 신호일 레짐으로 분류 | " + " | ".join(fmt(dx.get(r)) for r in ("ON", "REDUCED", "CAUTION")) + " |")
    for k in ("w1", "w2"):
        cs, pr = V[k]["caution_scans"], V[k]["picks_by_regime"]
        a(f"\n- {k}: 레짐 상한 {V[k]['regime_caps']} / CAUTION 스캔 {cs['n']}회 중 신규 진입 있는 스캔 {cs['n_with_entries']}회 (진입 {cs['n_entries']}건) / "
          f"레짐별 신규 진입: ON {pr['ON']}, REDUCED {pr['REDUCED']}, CAUTION {pr['CAUTION']}")
    a("- W2 는 **사후 가설**이다: Phase 1 의 V2(= V1 손절캡·필터 위에 레짐) 에서 CAUTION 진입 거래 기대값 −0.58% (PF 0.84) 를 보고 만든 변형이므로, "
      "같은 데이터에서의 W2 성과는 in-sample 확인일 뿐 독립 검증이 아니다. 또한 그 관찰은 V1 필터를 통과한 신호 집합 기준이고, Phase 2 W1/W2 의 신호 집합(필터 없음)과 다르다.")

    rk = V["w3"]["risk"]
    a("\n### W3 — 리스크 사이징\n")
    a(f"- 비정상 손절거리로 건너뛴 신호: **{rk['skipped_bad_stop']}건** " + (str(rk["skipped_by_reason"]) if rk["skipped_bad_stop"] else "")
      + ("" if not rk["skipped_list"] else " — " + ", ".join(f"{x['scan_day']} {x['code']} ({x['reason']}, stop {x['stop']:.0f})" for x in rk["skipped_list"])))
    if "risk_amt" in rk:
        ra, rp, sd, pc = rk["risk_amt"], rk["risk_pct_of_equity"], rk["stop_dist_pct"], rk["position_cost"]
        a(f"- 포지션별 실제 리스크액 (수량 × (진입체결가 − 구조적 손절가), 비용 제외): 중앙값 {ra['median']:,.0f}원, P10 {ra['p10']:,.0f}, P25 {ra['p25']:,.0f}, "
          f"P75 {ra['p75']:,.0f}, P90 {ra['p90']:,.0f}, 평균 {ra['mean']:,.0f}, 최소 {ra['min']:,.0f}, 최대 {ra['max']:,.0f}")
        a(f"- 진입 직전 평가액 대비 리스크: 중앙값 {rp['median']:.3f}%, P10 {rp['p10']:.3f}%, P90 {rp['p90']:.3f}%, 최대 {rp['max']:.3f}% (목표 0.7%; 상한 구속 시 0.7% 미만)")
        a(f"- 손절거리율 (진입체결가 기준): 중앙값 {sd['median']:.2f}%, P10 {sd['p10']:.2f}%, P90 {sd['p90']:.2f}% / "
          f"포지션 원가 중앙값 {pc['median']:,.0f}원, 평균 {pc['mean']:,.0f}원 (기준선 슬롯 {SIM.INITIAL_CAPITAL*SIM.SLOT_FRACTION:,.0f}원)")
        a(f"- 리스크 산식 금액 ≥ 초기자본 20% (상한 구속, 기준선과 동일 금액): {rk['n_cap_bound']}건 ({rk['cap_bound_share']*100:.1f}%), 산식 구속 {rk['n_risk_bound']}건")
        st = rk["stop_tercile"]
        a(f"\n**손절거리율 3분위 분해 (진단, 룰 아님)** — 경계는 W3 거래의 손절거리율 3분위 ({st['cuts_pct'][0]:.2f}% / {st['cuts_pct'][1]:.2f}%), 같은 경계를 W0 거래에도 적용. "
          "포지션 비중 = 원가 / 진입 직전 거래일 종가 평가액. ±SE = 거래당 수익률 표준오차. "
          f"W0 far 에는 stop ≤ 0 (손절거리 ≥ 100%) 거래 {st['w0_n_dist_ge_100']}건 포함 (W3 는 이 신호를 건너뜀: {st['w3_n_dist_ge_100']}건).\n")
        a("| 변형 | 분위 | 거래수 | 손절거리 중앙값 | 평균 포지션 비중 | 원가 비중 | 승률 | 기대값 (±SE) | 자본가중 수익률 | 손익 합 |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for v in ("w3", "w0"):
            for b in st["buckets"]:
                x = st[v].get(b)
                if not x: continue
                a(f"| {v} | {b} | {x['n']} | {x['stop_dist_median_pct']:.1f}% | {x['avg_weight_pct']:.1f}% | {x['cost_share']*100:.1f}% | {pct(x['win_rate'])} | "
                  f"{x['expectancy_pct']:+.2f}% (±{x['expectancy_se_pct']:.2f}) | {x['capital_weighted_ret_pct']:+.2f}% | {x['pnl']:,.0f} |")
        gp = st["w3_gap"]
        a(f"\n- W3 자본가중 − 동일가중 = {gp['capital_weighted_pct']:+.3f}% − {gp['equal_weighted_pct']:+.3f}% = **{gp['gap_pct']:+.3f}%p** "
          f"= 분위 간(비중 쏠림 × 분위 기대값) {gp['between_buckets_pct']:+.3f}%p + 분위 내(같은 분위 안 큰 포지션의 성과 차) {gp['within_buckets_pct']:+.3f}%p")
        a(f"- 거래 단위 스피어만 상관: W3 포지션 비중 vs 수익률 {st['w3_spearman']['weight_vs_ret']:+.3f}, 손절거리 vs 수익률 W3 {st['w3_spearman']['dist_vs_ret']:+.3f} / W0 {st['w0_spearman']['dist_vs_ret']:+.3f}")
        ax = out["aux"]["w0_scaled"]
        a(f"\n**해석 보조 반사실: 기준선 균일 축소 (정식 변형 아님 — §1 표에 넣지 않음)** — 기준선(rules 없음)의 슬롯 비율만 "
          f"{SIM.SLOT_FRACTION*100:.0f}% × (W3 평균 투입비율 / W0 평균 투입비율) = **{ax['slot_fraction']*100:.2f}%** 로 줄여 1회 실행 (비율은 W0·W3 결과로 기계적으로 정함, 반복 조정 없음). "
          "W3 와 달리 비정상 손절 신호를 건너뛰지 않는다 (기준선 그대로).\n")
        a("| | CAGR | MDD | Calmar | Sharpe | PF | 기대값 | 자본가중 수익률 | 거래수 | 평균 투입비율 | 총수익률 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for nm, e, t, inv, cw in (("w0 기준선", z["equity"], z["trades"], z["avg_invested_frac"], z["capital_weighted_ret_pct"]),
                                  ("보조: w0 균일 축소", ax["equity"], ax["trades"], ax["avg_invested_frac"], ax["capital_weighted_ret_pct"]),
                                  ("w3 리스크 사이징", V["w3"]["equity"], V["w3"]["trades"], V["w3"]["avg_invested_frac"], V["w3"]["capital_weighted_ret_pct"])):
            a(f"| {nm} | {pct(e['cagr'])} | {pct(e['mdd'])} | {num(e['calmar'])} | {num(e['sharpe'])} | {num(t.get('profit_factor'))} | {num(t.get('expectancy_pct'))}% | "
              f"{num(cw)}% | {t['n_trades']} | {pct(inv)} | {pct(e['total_return'])} |")
        axp, w3p_ = {p["key"]: p for p in ax["periods"]}, {p["key"]: p for p in V["w3"]["periods"]}
        a("\n| 구간 MDD / 수익률 | " + " | ".join(labels[x] for x in PER) + " |\n|---|" + "---:|" * len(PER))
        for nm, ps in (("보조: w0 균일 축소", axp), ("w3", w3p_)):
            a(f"| {nm} | " + " | ".join(f"{pct(ps[x].get('mdd'))} / {pct(ps[x].get('return'))}" for x in PER) + " |")

    pt = V["w4"]["partial"]
    a("\n### W4 — 절반 익절\n")
    a(f"- 부분청산 발생 **{pt['n_partial']}건** / 1주 보유로 전량 목표 청산 {pt['n_single_share_full_exit']}건")
    for nm, k in (("부분청산 거래 (부분+잔량 합산)", "partial_trades"), ("부분청산 없는 거래", "non_partial_trades")):
        s = pt[k]
        if s["n_trades"]:
            a(f"- {nm}: {s['n_trades']}건, 승률 {pct(s['win_rate'])}, PF {num(s['profit_factor'])}, 기대값 {num(s['expectancy_pct'])}%, "
              f"평균보유 {num(s['avg_hold_days'],1)}일, 합산 손익 {s['total_pnl']:,.0f}원, 최종 청산 사유 " + ", ".join(f"{x} {y}" for x, y in s["exit_reasons"].items()))
    a(f"- 부분청산 레그(절반 tgt1 매도)만의 손익 합: {pt['partial_leg_pnl']:,.0f}원 (원가 안분)")

    a("\n## 4. 셋업별 (거래수 / 기대값)\n")
    setups = sorted({s for k in KEYS for s in V[k]["by_setup"]})
    a("| 셋업 | " + " | ".join(KEYS) + " |\n|---|" + "---:|" * len(KEYS))
    for s in setups:
        a(f"| {s} | " + " | ".join((f"{V[k]['by_setup'][s]['n_trades']} / {num(V[k]['by_setup'][s]['expectancy_pct'])}%" if s in V[k]["by_setup"] else "-") for k in KEYS) + " |")

    a("\n## 5. 룰별 단독 기여 해석 및 채택/폐기 판단\n")
    a(interpretation(out))

    a("\n## 6. 구현 메모 (SPEC 에 없던 처리 명시)")
    a("- 엔진: Phase 1 `simulate.run(rules=...)` 재사용. Phase 2 에서 추가한 옵션 2개 (기본값 꺼짐; Phase 0 경로 불변은 W0 회귀 검사, "
      "Phase 1 경로 불변은 `verify_phase1_regression.py` 재실행 비교로 확인 — 상단 검증 줄 참조): "
      "`regime_cap` (W2 레짐 상한표 덮어쓰기, `rules.REGIME_CAP_HARDOFF = {ON: 전부, REDUCED: 3, CAUTION: 0}`), `skip_bad_stop` (W3 비정상 손절 건너뜀, `rules.bad_stop_reason`).")
    a("- W1/W3/W4 는 rules 가 비어있지 않아 Phase 1 확장 청산 경로(`_check_ext`)를 탄다. 부분청산·트레일링·손절캡이 꺼져 있으면 기준선 청산 로직과 동일함을 테스트로 확인 "
      "(레짐 상한이 전부 None 인 무효 레짐 변형 = W0 와 거래 핵심 컬럼 일치). 그래서 W1~W4 trades csv 는 Phase 1 확장 컬럼(stop_struct, partial, regime 등)을 포함한다.")
    a("- W1 레짐 판정은 Phase 1 V2 그대로: MA60 산출 불가 초기 구간은 CAUTION, 종가 = MA 동률은 '아래' 아님. CAUTION 판정이 SPEC 의 'ON 조건'보다 우선 (하나라도 < MA60 이면 CAUTION).")
    a("- W2: CAUTION 상한 0 이면 그 스캔은 순위 조회 자체를 하지 않는다 (진입 0). REDUCED 는 최대 3, ON 은 빈 슬롯 전부 (W1 과 동일).")
    a("- W3 사이징: 주문금액 = 진입 직전 거래일 종가 평가액 × 0.7% / ((진입체결가 − 구조적 손절가)/진입체결가), 상한 = min(초기자본 20%, 보유 현금) — "
      "SPEC 의 '상한 = 초기자본 20% + 보유 현금' 은 Phase 1 V3 정의 그대로 두 상한의 min 으로 해석 (합이 아님). 진입체결가 = 시가 × (1 + 0.1%).")
    a("- W3 비정상 손절거리 (SPEC '기준선에는 없던 케이스'): stop 결측/비유한, **stop ≤ 0**, stop ≥ 진입체결가 를 비정상으로 보고 그 신호를 건너뛴다. "
      "stop ≤ 0 은 fchart 거래정지일(o=h=l=0) 저가가 구조적 손절의 '최근 20봉 최저가' 창에 들어가 생기는 데이터 아티팩트로, 거리율이 ≥ 100% 가 되어 사이징이 무의미해진다 "
      "(기준선에서는 손절이 사실상 없는 포지션으로 진입했음 — 기준선 trades 중 stop ≤ 0 은 3건). "
      "건너뛴 신호의 슬롯은 같은 스캔의 다음 순위로 대체하지 않는다 (기준선의 진입일 거래정지 처리와 동일 — 진입 시점에야 아는 정보이므로).")
    a("- W3 의 Phase 1 V3 와의 차이: V3 는 진입체결가 ≤ stop 이면 '거리→0 극한'으로 보고 상한 금액으로 진입했으나, W3 는 SPEC 대로 건너뛴다.")
    a("- W4: Phase 1 V4 와 동일 (부분청산 당일 잔량의 새 손절/목표는 다음 거래일부터, 같은 날 손절·목표 동시 터치는 손절 우선, 1주면 전량 '목표'). "
      "본전 = 수수료 포함 매입단가 (cost/shares). 구조적 손절이 본전보다 높으면 유지. 거래 통계는 부분+최종을 1건으로 합산.")
    a("- 리스크 분포의 '평가액'은 equity 곡선의 진입일 직전 거래일 값으로 재구성 (엔진이 사이징에 쓴 값과 동일).")
    a("- 해석 보조 산출물 (정식 변형 아님): W3 손절거리 3분위 분해 (`variants.w3.risk.stop_tercile`), 기준선 균일 축소 반사실 (`aux.w0_scaled`, "
      "`aux_equity_w0_scaled.csv`, `aux_trades_w0_scaled.csv`). 균일 축소는 엔진의 SLOT_FRACTION 을 실행 중에만 바꾸는 방식이라 엔진 코드는 그대로다.")
    a("- 데이터 한계: 단일 유니버스·단일 경로·in-sample. 구간 B~D 는 1년 단위라 구간 기대값의 표본오차가 크다 (구간당 100~200건 수준).")
    open(os.path.join(RES, "phase2_report.md"), "w").write("\n".join(L) + "\n")


def interpretation(out):
    """룰별 해석 — 근거 수치는 결과에서 직접 인용 (결과로 정의를 바꾸지 않음; 판단은 서술)."""
    from phase2_interp import interpretation as f
    return f(out)


if __name__ == "__main__":
    main()
