#!/usr/bin/env python3
"""Phase 1 — 스윙 룰 개선 단계별 변형 비교 (V0~V5, SPEC_PHASE1.md). 설계 고정값만 사용, 튜닝 없음.
Usage: python3 backtest/phase1/run_phase1.py"""
import os, sys, json, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BT = os.path.dirname(HERE)
sys.path.insert(0, BT)
import data as D
import simulate as SIM
import metrics as M
import rules as RL
import run_swing_baseline as B

RES = os.path.join(HERE, "results")
KOSDAQ_COUNT = 1300   # count=1250 이면 오늘(롤링 창) 기준 첫 봉이 2021-09-29 로 시뮬 시작일(2021-09-28)보다 늦어 커버리지 실패

V1 = {"stop_cap": True}
V2 = {**V1, "regime": True}
V3 = {**V2, "risk_frac": RL.RISK_FRAC}
V4 = {**V3, "partial": True}
V5 = {**V4, "max_hold": RL.MAX_HOLD_V5, "weekly_cb": RL.WEEKLY_CB, "mdd_cb": True, "trailing": True}
VARIANTS = [
    ("v0", "V0 기준선 (Phase 0)", None),
    ("v1", "V1 손절캡(2ATR)+거리7%·RR1.5 필터", V1),
    ("v2", "V2 V1+레짐 필터(KOSPI·KOSDAQ MA20/60)", V2),
    ("v3", "V3 V2+리스크 사이징 0.7%", V3),
    ("v4", "V4 V3+tgt1 절반 익절·본전 이동", V4),
    ("v5", "V5 V4+서킷(주간-3%/MDD-8·-12%)+15일+트레일링", V5),
]
# 보조 분해 (SPEC 변형 아님, 새 파라미터 없음): V5 구성요소 중 MDD 서킷만 뺀 것 — MDD 서킷의 기여 분리용
SUPPLEMENT = [("v5_nomdd", "보조: V5 − MDD 서킷 (분해용)", {k: v for k, v in V5.items() if k != "mdd_cb"})]

REG_KEYS = ["cagr", "mdd", "sharpe", "calmar", "exposure", "total_return", "end_equity"]
TR_KEYS = ["n_trades", "win_rate", "profit_factor", "expectancy_pct", "avg_win_pct", "avg_loss_pct",
           "max_consec_losses", "avg_hold_days", "total_pnl", "exit_reasons"]


def _dtype_kind(s):
    """비교용 dtype 종류: int 계열(폭 무관) / float / bool / 문자열(object·string) / 그 외는 dtype 이름 그대로."""
    if pd.api.types.is_bool_dtype(s): return "bool"
    if pd.api.types.is_integer_dtype(s): return "int"
    if pd.api.types.is_float_dtype(s): return "float"
    if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s): return "str"
    return str(s.dtype)


def compare_trades(old, new_tr, rtol=1e-9):
    """trades 전 컬럼 비교. new_tr 는 실제 저장 포맷(to_csv)으로 직렬화 후 old 와 같은 방식으로 재파싱해 비교.
    컬럼 집합·순서·행 수 일치, dtype 종류(int/float/bool/str) 일치(다르면 값과 무관하게 불일치), 실수 컬럼은 NaN 위치·inf 위치/부호 일치
    + 양쪽 유한한 쌍은 상대오차 rtol 이내(유한/무한 혼재 쌍은 상대오차 inf), 그 외(문자열·정수·bool) 컬럼은 정확히 일치. 불일치 목록 반환."""
    import io
    buf = io.StringIO(); new_tr.to_csv(buf, index=False); buf.seek(0)
    new = pd.read_csv(buf, dtype={"code": str})
    if list(old.columns) != list(new.columns):
        return [("trades.csv columns", list(new.columns), list(old.columns))]
    if len(old) != len(new):
        return [("trades.csv rows", len(new), len(old))]
    out = []
    for c in old.columns:
        a, b = new[c], old[c]
        if _dtype_kind(a) != _dtype_kind(b):
            out.append((f"trades.csv.{c} dtype", str(a.dtype), str(b.dtype))); continue
        if _dtype_kind(a) == "float":
            x, y = a.to_numpy(float), b.to_numpy(float)
            nan_bad = int((np.isnan(x) != np.isnan(y)).sum())
            ok = ~(np.isnan(x) | np.isnan(y))
            x, y = x[ok], y[ok]
            fin = np.isfinite(x) & np.isfinite(y)
            inf_bad = int((~fin & (x != y)).sum())   # inf 위치/부호 불일치 (유한 vs ±inf, +inf vs -inf)
            rel = np.where(fin | (x == y), 0.0, np.inf)
            xf, yf = x[fin], y[fin]
            r = np.abs(xf - yf) / np.maximum(np.abs(yf), 1e-300)
            rel[fin] = np.where(xf == yf, 0.0, r)
            mx = float(rel.max()) if rel.size else 0.0
            if nan_bad or inf_bad or mx > rtol:
                out.append((f"trades.csv.{c}", f"max_rel_diff={mx:.3e}", f"nan_mismatch={nan_bad}, inf_mismatch={inf_bad}"))
        else:
            if str(a.dtype) != str(b.dtype) and _dtype_kind(a) != "int":
                out.append((f"trades.csv.{c} dtype", str(a.dtype), str(b.dtype))); continue
            neq = ~((a == b) | (a.isna() & b.isna()))
            if neq.any():
                if pd.api.types.is_numeric_dtype(a) and _dtype_kind(a) != "bool":   # bool 은 is_numeric_dtype 이지만 뺄셈 불가 → 문자열처럼 첫 불일치 행 기록
                    mx = f"max_abs_diff={float((a[neq] - b[neq]).abs().max())}"
                else:
                    i = int(np.flatnonzero(neq.to_numpy())[0]); mx = f"first_row={i}: {a.iloc[i]!r} != {b.iloc[i]!r}"
                out.append((f"trades.csv.{c}", mx, f"n_mismatch={int(neq.sum())}"))
    return out


def regression_check(es, ts, periods, tr):
    """V0 재실행 결과 vs 저장된 Phase 0 기준선(swing_baseline.json, trades.csv)."""
    base = json.load(open(os.path.join(BT, "results", "swing_baseline.json")))
    diffs = []
    def cmp(name, a, b):
        if isinstance(b, dict):
            if a != b: diffs.append((name, a, b))
        elif b is None or a is None:
            if not (a is None or (isinstance(a, float) and not np.isfinite(a))) or b is not None: diffs.append((name, a, b))
        elif not np.isclose(a, b, rtol=1e-12, atol=1e-12): diffs.append((name, a, b))
    for k in REG_KEYS: cmp(f"equity.{k}", es[k], base["equity"][k])
    for k in TR_KEYS: cmp(f"trades.{k}", ts[k], base["trades"][k])
    for p, q in zip(periods, base["periods"]):
        for k in ("n_trades", "win_rate", "expectancy_pct", "profit_factor", "return", "mdd", "cagr"):
            cmp(f"periods.{p['key']}.{k}", p.get(k), q.get(k))
    old = pd.read_csv(os.path.join(BT, "results", "trades.csv"), encoding="utf-8-sig", dtype={"code": str})
    tr_diffs = compare_trades(old, tr)
    diffs += tr_diffs
    same_rows = not tr_diffs
    return {"match": not diffs, "n_compared_keys": len(REG_KEYS) + len(TR_KEYS) + 7 * len(periods) + 1,
            "trades_csv_identical": bool(same_rows), "diffs": [list(map(str, x)) for x in diffs]}


def regime_stats(scans):
    rows = [(pd.Timestamp(s["signal_asof"]), s["regime"]) for s in scans if "regime" in s]
    if not rows: return None
    df = pd.DataFrame(rows, columns=["t", "regime"])
    out = {"total": {k: int(v) for k, v in df["regime"].value_counts().items()}, "by_period": {}, "by_year": {}}
    for key, label, s, e in M.PERIODS[1:]:
        m = pd.Series(True, index=df.index)
        if s: m &= df["t"] >= pd.Timestamp(s)
        if e: m &= df["t"] <= pd.Timestamp(e)
        out["by_period"][key] = {k: int(v) for k, v in df.loc[m, "regime"].value_counts().items()}
    for y, g in df.groupby(df["t"].dt.year):
        out["by_year"][int(y)] = {k: int(v) for k, v in g["regime"].value_counts().items()}
    # 레짐 구간(연속 run) 분포
    runs, cur, n = [], None, 0
    for r in df["regime"]:
        if r == cur: n += 1
        else:
            if cur: runs.append((cur, n))
            cur, n = r, 1
    runs.append((cur, n))
    out["runs_weeks"] = {k: {"n_runs": sum(1 for a, _ in runs if a == k),
                             "avg_weeks": float(np.mean([b for a, b in runs if a == k])),
                             "max_weeks": int(max(b for a, b in runs if a == k))}
                         for k in sorted({a for a, _ in runs})}
    return out


def circuit_stats(scans):
    out = {}
    if any("weekly_cb" in s for s in scans):
        trig = [s["scan_day"] for s in scans if s.get("weekly_cb")]
        out["weekly_cb_triggered"] = len(trig); out["weekly_cb_dates"] = trig
    if any("mdd_mode" in s for s in scans):
        modes = [s["mdd_mode"] for s in scans if "mdd_mode" in s]
        out["mdd_mode_counts"] = {k: modes.count(k) for k in ("normal", "half", "halt")}
        halts = [s["scan_day"] for s in scans if s.get("mdd_mode") == "halt"]
        out["first_halt"] = halts[0] if halts else None
        out["halt_until_end"] = bool(halts) and scans[-1].get("mdd_mode") == "halt"
        out["min_dd_at_scan"] = float(min(s["dd"] for s in scans if "dd" in s))
        trans = []
        prev = "normal"
        for s in scans:
            if "mdd_mode" in s and s["mdd_mode"] != prev:
                trans.append({"scan_day": s["scan_day"], "from": prev, "to": s["mdd_mode"], "dd": s["dd"]}); prev = s["mdd_mode"]
        out["mdd_transitions"] = trans
    return out


def filter_stats(scans):
    rej = {}
    n = 0
    for s in scans:
        if "rejected" in s:
            n += 1
            for k, v in s["rejected"].items(): rej[k] = rej.get(k, 0) + v
    if not n: return None
    caps = [s["cap"] for s in scans]
    return {"scans_evaluated": n, "rejected_total": rej,
            "scans_with_new_entries": sum(1 for s in scans if s["picks"]),
            "avg_picks_per_scan": float(np.mean([len(s["picks"]) for s in scans])),
            "scans_cap0": sum(1 for c in caps if c == 0)}


def by_col(tr, col):
    if col not in tr or len(tr) == 0: return None
    out = {}
    for k, g in tr.groupby(tr[col].astype(str)):
        s = M.trade_stats(g)
        out[k] = {kk: s[kk] for kk in ("n_trades", "win_rate", "profit_factor", "expectancy_pct")}
    return out


def run_variant(uni, idx, cache, bench, key, label, rules):
    t0 = time.time()
    eq, tr, scans = SIM.run(uni, rules=rules, index_data=idx, scan_cache=cache)
    es = M.equity_stats(eq["equity"], eq["n_pos_day"])
    ts = M.trade_stats(tr)
    periods = M.period_report(eq["equity"], tr, bench)
    res = {"key": key, "label": label, "rules": rules or {}, "equity": es, "trades": ts, "periods": periods,
           "by_setup": M.group_stats(tr, "setup"), "regime": regime_stats(scans), "circuit": circuit_stats(scans),
           "filter": filter_stats(scans), "n_scans": len(scans),
           "n_scans_with_slots": sum(1 for s in scans if s["slots"] > 0)}
    if rules:
        res["by_entry_regime"] = by_col(tr, "regime") if rules.get("regime") else None
        res["partial"] = {"n_partial": int(tr["partial"].sum()) if len(tr) else 0,
                          "n_trail_on": int(tr["trail_on"].sum()) if len(tr) else 0,
                          "avg_position_cost": float(tr["cost"].mean()) if len(tr) else None,
                          "avg_rr": float(tr["rr"].mean()) if len(tr) and tr["rr"].notna().any() else None,
                          "avg_stop_dist_pct": float(((tr["entry_px"] - tr["stop"]) / tr["entry_px"]).mean() * 100) if len(tr) else None}
    print(f"  {key}: {time.time()-t0:.0f}s  CAGR {B.pct(es['cagr'])} MDD {B.pct(es['mdd'])} Calmar {B.num(es['calmar'])} "
          f"PF {B.num(ts.get('profit_factor'))} Exp {B.num(ts.get('expectancy_pct'))}% N {ts['n_trades']}", flush=True)
    return res, eq, tr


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
    for key, label, rules in VARIANTS + SUPPLEMENT:
        results[key], eqs[key], trs[key] = run_variant(uni, idx, cache, bench, key, label, rules)

    print("[3/4] regression V0 vs Phase 0 baseline ...", flush=True)
    v0 = results["v0"]
    reg = regression_check(v0["equity"], v0["trades"], v0["periods"], trs["v0"])
    print(f"  regression match = {reg['match']} {reg['diffs'][:5]}", flush=True)

    print("[4/4] write ...", flush=True)
    out = {"generated": pd.Timestamp.now().isoformat(timespec="seconds"),
           "spec": "backtest/SPEC_PHASE1.md", "calendar": {"start": str(cal[0].date()), "end": str(cal[-1].date()), "days": len(cal)},
           "universe": {"loaded": len(uni), "failed": failed},
           "index_data": {"KOSPI": kospi_info, "KOSDAQ": {**kosdaq_info, "count": KOSDAQ_COUNT}},
           "benchmark": {"kind": bmeta["kind"], **M.equity_stats(bench)},
           "params": {k: getattr(RL, k) for k in ("ATR_STOP_MULT", "MAX_STOP_DIST", "MIN_RR", "REGIME_CAP", "RISK_FRAC",
                      "WEEKLY_CB", "MDD_HALF", "MDD_HALT", "MDD_RECOVER", "HALF_RISK_FRAC", "HALF_MAX_NEW",
                      "TRAIL_ATR_MULT", "MAX_HOLD_V5")},
           "regression_v0": reg, "variants": results}
    json.dump(B.jsonable(out), open(os.path.join(RES, "phase1_summary.json"), "w"), ensure_ascii=False, indent=1, default=str)
    for key in results:
        e = eqs[key]
        pd.DataFrame({"date": e.index.date, "equity": e["equity"].round(0).values, "benchmark": bench.round(0).values,
                      "cash": e["cash"].round(0).values, "n_pos": e["n_pos"].values, "n_pos_day": e["n_pos_day"].values}
                     ).to_csv(os.path.join(RES, f"equity_{key}.csv"), index=False)
        trs[key].to_csv(os.path.join(RES, f"trades_{key}.csv"), index=False, encoding="utf-8-sig")
    write_report(out)
    print(f"done in {time.time()-t0:.0f}s → {RES}")


# ---------------- report ----------------
PER = [k for k, *_ in M.PERIODS[1:]]


def judge(cur, prev):
    """사전 정의한 기계적 기준 (결과 확인 전 고정): 직전 단계 대비
    채택 후보 = MDD 악화 없음(Δ≥0) & Calmar 개선 & 구간 A~D 중 3개 이상에서 기대값 개선 /
    폐기 후보 = Calmar 악화 & MDD 개선 없음 / 그 외 보류."""
    dm = cur["equity"]["mdd"] - prev["equity"]["mdd"]
    dc = (cur["equity"]["calmar"] or 0) - (prev["equity"]["calmar"] or 0)
    pe = {p["key"]: p.get("expectancy_pct") for p in prev["periods"]}
    better = sum(1 for p in cur["periods"] if p["key"] in PER and p.get("expectancy_pct") is not None
                 and pe.get(p["key"]) is not None and p["expectancy_pct"] > pe[p["key"]])
    if dm >= 0 and dc > 0 and better >= 3: v = "채택 후보"
    elif dc < 0 and dm <= 0: v = "폐기 후보"
    else: v = "보류"
    return v, dm, dc, better


def write_report(out):
    pct, num = B.pct, B.num
    V = out["variants"]
    keys = [k for k, *_ in VARIANTS]
    L = []; a = L.append
    a("# Phase 1 스윙 룰 개선 — 단계별 변형 비교 리포트\n")
    a(f"- 생성: {out['generated']} / SPEC: `{out['spec']}` / 기간 {out['calendar']['start']} ~ {out['calendar']['end']} ({out['calendar']['days']} 거래일), 유니버스 {out['universe']['loaded']}종목")
    a("- 파라미터: 전부 설계안(DASHBOARD_DESIGN.md 'MDD 최소화 원칙') 고정값, **그리드 탐색/튜닝 없음**. 체결·비용·진입(익일 시가)·손절 우선 규칙은 Phase 0와 동일.")
    ki, kd = out["index_data"]["KOSPI"], out["index_data"]["KOSDAQ"]
    a(f"- 지수: KOSPI 캐시 재사용 ({ki['bars']} bars, {ki['first']}~{ki['last']}), KOSDAQ 신규 취득 fchart `KOSDAQ` count={kd['count']} ({kd['bars']} bars, {kd['first']}~{kd['last']}). "
      "둘 다 시작·종료 커버리지 검사 통과. (KOSDAQ 은 count=1250 이면 첫 봉 2021-09-29 > 시뮬 시작 2021-09-28 로 커버리지 실패 → count 만 1300 으로 확대)")
    a(f"- 벤치마크: {out['benchmark']['kind']} — CAGR {pct(out['benchmark']['cagr'])}, MDD {pct(out['benchmark']['mdd'])}")
    r = out["regression_v0"]
    a(f"- **V0 회귀 검사: {'일치 ✅' if r['match'] else '불일치 ❌'}** — swing_baseline.json 핵심 지표 {r['n_compared_keys']}개 항목(전체·구간·거래 통계, rtol 1e-12) + trades.csv 전 컬럼 동일(컬럼·순서·행 수, 문자열/정수 정확, 실수 rtol 1e-9)={r['trades_csv_identical']}"
      + ("" if r["match"] else f" / 차이: {r['diffs']}"))

    a("\n## 1. 변형별 핵심 지표 (전체 기간)\n")
    a("| 변형 | CAGR | MDD | Calmar | Sharpe | PF | 기대값 | 승률 | 거래수 | 노출률 | 총수익률 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in keys + [k for k, *_ in SUPPLEMENT]:
        e, t = V[k]["equity"], V[k]["trades"]
        a(f"| {V[k]['label']} | {pct(e['cagr'])} | {pct(e['mdd'])} | {num(e['calmar'])} | {num(e['sharpe'])} | {num(t.get('profit_factor'))} | "
          f"{num(t.get('expectancy_pct'))}% | {pct(t.get('win_rate'))} | {t['n_trades']} | {pct(e['exposure'])} | {pct(e['total_return'])} |")
    a("\n| 변형 | 평균익 | 평균손 | 최대연속손실 | 평균보유 | 청산 사유 |\n|---|---:|---:|---:|---:|---|")
    for k in keys + [k for k, *_ in SUPPLEMENT]:
        t = V[k]["trades"]
        a(f"| {k} | {num(t.get('avg_win_pct'))}% | {num(t.get('avg_loss_pct'))}% | {t.get('max_consec_losses')} | {num(t.get('avg_hold_days'),1)} | "
          + ", ".join(f"{x} {y}" for x, y in t.get("exit_reasons", {}).items()) + " |")

    a("\n## 2. 구간별 기대값 / MDD / 수익률 (진입일 기준 거래 귀속)\n")
    labels = {p["key"]: p["label"] for p in V["v0"]["periods"]}
    a("### 기대값 (거래당 %, 괄호 = 거래수)\n")
    a("| 변형 | " + " | ".join(labels[x] for x in ["ALL"] + PER) + " |\n|---|" + "---:|" * (1 + len(PER)))
    for k in keys + [k for k, *_ in SUPPLEMENT]:
        ps = {p["key"]: p for p in V[k]["periods"]}
        a(f"| {k} | " + " | ".join(f"{num(ps[x].get('expectancy_pct'))}% ({ps[x]['n_trades']})" for x in ["ALL"] + PER) + " |")
    a("\n### 구간 MDD / 구간 수익률\n")
    a("| 변형 | " + " | ".join(f"{labels[x]} MDD / 수익률" for x in PER) + " |\n|---|" + "---:|" * len(PER))
    for k in keys + [k for k, *_ in SUPPLEMENT]:
        ps = {p["key"]: p for p in V[k]["periods"]}
        a(f"| {k} | " + " | ".join(f"{pct(ps[x].get('mdd'))} / {pct(ps[x].get('return'))}" for x in PER) + " |")
    bp = {p["key"]: p for p in V["v0"]["periods"]}
    a("| 벤치(KOSPI) | " + " | ".join(f"{pct(bp[x].get('bench_mdd'))} / {pct(bp[x].get('bench_return'))}" for x in PER) + " |")
    a("\n### 구간 PF\n")
    a("| 변형 | " + " | ".join(labels[x] for x in PER) + " |\n|---|" + "---:|" * len(PER))
    for k in keys:
        ps = {p["key"]: p for p in V[k]["periods"]}
        a(f"| {k} | " + " | ".join(num(ps[x].get('profit_factor')) for x in PER) + " |")

    a("\n## 3. V0 대비 변화 / 직전 단계 대비 룰 기여\n")
    a("| 변형 | ΔCAGR vs V0 | ΔMDD vs V0 | ΔCalmar vs V0 | Δ기대값 vs V0 | ΔMDD vs 직전 | ΔCalmar vs 직전 | 기대값 개선 구간 수(A~D, vs 직전) | 기계적 판정 |\n|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for i, k in enumerate(keys[1:], 1):
        c, z, p = V[k], V["v0"], V[keys[i - 1]]
        v, dm, dc, better = judge(c, p)
        a(f"| {k} | {(c['equity']['cagr']-z['equity']['cagr'])*100:+.1f}%p | {(c['equity']['mdd']-z['equity']['mdd'])*100:+.1f}%p | "
          f"{(c['equity']['calmar'] or 0)-(z['equity']['calmar'] or 0):+.2f} | {c['trades']['expectancy_pct']-z['trades']['expectancy_pct']:+.2f}%p | "
          f"{dm*100:+.1f}%p | {dc:+.2f} | {better}/4 | {v} |")
    a("\n- 판정 기준(결과 확인 전 고정): 직전 단계 대비 **채택 후보** = MDD 악화 없음 & Calmar 개선 & 구간 A~D 중 3개 이상 기대값 개선; "
      "**폐기 후보** = Calmar 악화 & MDD 개선 없음; 그 외 **보류**. ΔMDD 양수 = 낙폭 축소(개선). 최종 채택은 사람 판단 (아웃오브샘플 미검증, 단일 경로).")
    a("- ⚠ Calmar 해석 주의: CAGR 이 음수인 변형끼리는 MDD 가 줄수록 Calmar 가 오히려 더 음수가 되므로 ΔCalmar 만으로 우열을 판단하면 안 된다 "
      "(V1~V5 는 CAGR 이 전부 음수). 기계적 판정도 이 한계를 그대로 안고 있으니 ΔMDD·ΔCAGR·구간 기대값을 함께 볼 것.")

    a("\n## 4. 룰별 진단 통계\n")
    f1 = V["v1"]["filter"]
    if f1:
        a(f"- V1 필터 제외 (스캔 {f1['scans_evaluated']}회 누적, 보유 제외 후 전 순위 대상): " + ", ".join(f"{k} {v}" for k, v in f1["rejected_total"].items())
          + f" / 신규 진입 있는 스캔 {f1['scans_with_new_entries']}회, 스캔당 평균 진입 {f1['avg_picks_per_scan']:.2f}. "
          "(손절거리 = min(구조적, 2·ATR14) 이므로 거리>7% 제외는 ATR14 > 3.5% 인 고변동 신호 — 이 유니버스는 신호 시점 ATR14/가격 중앙값이 약 4% 로 제외가 많다)")
    for k in keys[1:]:
        pp = V[k].get("partial") or {}
        a(f"- {k}: 평균 진입 손절거리 {num(pp.get('avg_stop_dist_pct'))}% (진입가 기준), 평균 RR {num(pp.get('avg_rr'))}, 평균 포지션 원가 {pp.get('avg_position_cost') or 0:,.0f}원"
          + (f", 부분청산 {pp['n_partial']}건" if V[k]['rules'].get('partial') else "")
          + (f", 트레일링 활성 {pp['n_trail_on']}건" if V[k]['rules'].get('trailing') else ""))
    rg = V["v2"]["regime"]
    if rg:
        a("\n### 레짐 분포 (스캔 기준, V2~V5 공통 — 레짐은 지수만으로 결정)\n")
        a("| 구분 | ON (전부) | REDUCED (최대 3) | CAUTION (최대 2) |\n|---|---:|---:|---:|")
        a(f"| 전체 | {rg['total'].get('ON',0)} | {rg['total'].get('REDUCED',0)} | {rg['total'].get('CAUTION',0)} |")
        for x in PER:
            b = rg["by_period"].get(x, {})
            a(f"| {labels[x]} | {b.get('ON',0)} | {b.get('REDUCED',0)} | {b.get('CAUTION',0)} |")
        a("\n연속 구간(주): " + ", ".join(f"{k} {v['n_runs']}회·평균 {v['avg_weeks']:.1f}주·최장 {v['max_weeks']}주" for k, v in rg["runs_weeks"].items()))
        er = V["v2"].get("by_entry_regime")
        if er:
            a("\n진입 시점 레짐별 거래 (V2): " + "; ".join(f"{k} {s['n_trades']}건 기대값 {num(s['expectancy_pct'])}% PF {num(s['profit_factor'])}" for k, s in er.items()))
    for k in ("v5", "v5_nomdd"):
        cs = V[k]["circuit"]
        if not cs: continue
        a(f"\n### 서킷 통계 ({k})\n")
        a(f"- 주간 서킷(-3%) 발동 {cs.get('weekly_cb_triggered', 0)}회" + (f": {', '.join(cs['weekly_cb_dates'][:20])}" if cs.get("weekly_cb_dates") else ""))
        if "mdd_mode_counts" in cs:
            mc = cs["mdd_mode_counts"]
            a(f"- MDD 서킷 모드별 스캔 수: normal {mc['normal']}, half {mc['half']}, halt {mc['halt']} / 스캔 시점 최저 낙폭 {pct(cs['min_dd_at_scan'])} / 첫 halt {cs['first_halt']}")
            a("- 모드 전이: " + ("; ".join(f"{x['scan_day']} {x['from']}→{x['to']} (dd {pct(x['dd'])})" for x in cs["mdd_transitions"]) or "없음"))
            if cs["halt_until_end"]:
                a("- ⚠ **halt 가 기간 끝까지 유지됨**: SPEC 문구대로 '−12% 이하 → 신규 전면 중단, −4% 위 회복 시 복귀'를 구현하면, 신규 진입이 멈추고 "
                  "보유분이 모두 청산된 뒤에는 자본이 현금으로 고정돼 낙폭이 회복될 수 없다 (설계안의 '중단/점검'은 사람 개입을 전제). "
                  "V5 정의는 바꾸지 않았고, MDD 서킷의 영향을 분리하기 위해 보조 분해 `v5_nomdd`(V5 구성요소에서 MDD 서킷만 제외, 새 파라미터 없음)를 함께 냈다. "
                  "재개 규칙(예: 점검 후 half 모드 재개)이 필요하면 별도 변형으로 SPEC 에 정의해야 한다.")

    a("\n## 5. 셋업별 (변형별 거래수 / 기대값)\n")
    setups = sorted({s for k in keys for s in V[k]["by_setup"]})
    a("| 셋업 | " + " | ".join(keys) + " |\n|---|" + "---:|" * len(keys))
    for s in setups:
        a(f"| {s} | " + " | ".join((f"{V[k]['by_setup'][s]['n_trades']} / {num(V[k]['by_setup'][s]['expectancy_pct'])}%" if s in V[k]["by_setup"] else "-") for k in keys) + " |")

    a("\n## 6. 구현 메모 / 해석 규칙")
    a("- 신호 기준가: 필터·손절 계산은 신호일 t 종가(price) 기준. 진입은 다음 거래일 시가(+0.1%), 손절/목표는 진입 시 고정 (V4 본전 이동·V5 트레일링만 예외적으로 상향).")
    a("- ATR14: TR 의 ewm(alpha=1/14, adjust=False), as-of t 최근 200봉 창 (screen_5m.supertrend 내부 ATR 과 동일 정의, n=14).")
    a("- V1: stop_eff = max(구조적 stop, 신호가 − 2·ATR14). 제외: stop ≤ 0, 손절거리율 > 7%, RR < 1.5, (신호가 − stop_eff) ≤ 0 (구조적 stop 이 신호가 이상 — 거리 계산 불가), ATR 결측. "
      "제외 신호는 순위에서 빠지고 다음 순위가 슬롯을 채움. 진입일 정지 종목은 Phase 0 처럼 슬롯 미사용.")
    a("- V2: 지수 종가·MA20·MA60 은 t 이하 마지막 지수 봉 기준. MA60 산출 불가(KOSPI 캐시가 2021-09-28 시작 → 초기 약 60거래일) 구간은 판정 불가로 보수적 CAUTION 처리. "
      "종가 = MA 동률은 '아래'가 아니므로 CAUTION 아님 (ON 도 아니면 REDUCED). 상한은 빈 슬롯 수와의 min.")
    a("- V3: 주문금액 = 진입 직전 거래일 종가 평가액 × 0.7% / ((진입체결가 − stop_eff)/진입체결가), 상한 = 초기자본 20% 및 보유 현금. "
      "진입체결가 ≤ stop_eff (갭다운으로 이미 손절선 아래) 이면 거리→0 극한으로 보고 상한 적용 (당일 시가 손절). 섹터 제한은 섹터 데이터가 없어 미적용.")
    a("- V4: 고가 ≥ tgt1 첫 도달 시 보유수량 절반(내림) tgt1 청산(갭 상승이면 시가), 잔량 손절 = max(현재 손절, 수수료 포함 매입단가), 목표 = tgt2. 1주면 전량 '목표' 청산. "
      "같은 날 손절·목표 동시 터치는 손절 우선 (Phase 0 동일). 부분청산 당일 잔량에는 새 손절/목표를 다음 거래일부터 적용 (장중 순서 불명), 단 그날이 보유 상한일이면 종가 시간청산. "
      "거래 통계는 부분+최종을 1건으로 합산 (pnl 합, 수익률 = 총회수/총원가 − 1). 청산 사유: '목표2' = 잔량 tgt2 도달, '본전손절' = 잔량 본전 손절.")
    a("- V5: 보유 상한 15거래일. 주간 서킷 = 스캔일이 속한 달력 주(월~일) 직전 주의 수익률 (직전 주 마지막 종가 자본 / 그 전 마지막 종가 자본 − 1, 첫 주는 초기자본 기준) ≤ −3% → 신규 0. "
      "MDD 서킷 = 직전 거래일 종가 자본의 고점(초기자본 포함) 대비 낙폭: ≤ −12% halt(신규 0), ≤ −8% half(리스크 0.35%·신규 최대 2), 서킷 중 −4% 이하면 half 유지, −4% 위 회복 시 normal. "
      "halt 에서 −12% 위로 회복하면 half 로 완화. 기존 보유분 강제 청산 없음 (신규 리스크만 통제). "
      "트레일링: 진입 이후 최고가(진입일 포함)가 +1R(진입체결가 + (진입체결가 − stop_eff))에 처음 도달한 뒤, 손절 = max(현재 손절, 최고가 − 2·ATR14(신호 시점 고정))를 "
      "매일 장 마감 후 갱신해 다음 거래일부터 적용. 체결은 기존 손절과 동일 (저가 ≤ 손절 → 손절가, 갭이면 시가). 사유 '트레일링' = 트레일링으로 상향된 손절에 걸림.")
    a("- 스캔 결과는 신호일별로 캐시해 변형 간 재사용 (보유 종목 제외는 필터로 적용 — scan_asof 의 exclude 와 결과 동일, V0 회귀 검사로 확인).")
    a("- 데이터 한계: 단일 유니버스·단일 경로·in-sample. 구간 B~D 는 1년 이하라 거래수가 작은 변형은 구간 기대값의 표본오차가 큼. 042670 표기 오기 이슈는 Phase 0 리포트 참조 (동일 사용).")
    open(os.path.join(RES, "phase1_report.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
