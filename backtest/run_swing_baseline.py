#!/usr/bin/env python3
"""Phase 0 스윙 기준선 — 실행 한 번으로 데이터→신호→시뮬→지표→리포트 전 과정.
Usage: python3 backtest/run_swing_baseline.py [--refresh]"""
import os, sys, json, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D
import simulate as SIM
import metrics as M

RES = os.path.join(HERE, "results")


EW_FALLBACK_KIND = ("동일금액 매수 후 보유(buy-and-hold) 유니버스 지수 (KOSPI 지수 취득 실패로 대체): "
                    "시뮬 시작일에 거래 가능한 종목에만 초기자본을 동일금액 배분해 매수 후 무매매, "
                    "시작 후 신규 상장 종목은 편입하지 않음")
EW_FALLBACK_NOTE = ("평가 = 보유 주식수 × 마지막으로 확인된 종가. 거래정지 중에는 마지막 종가로 평가 유지(수익률 0), 재개 시 실제 가격으로 이어짐. "
                    "데이터가 시뮬 종료 전에 끝난 종목(상장폐지·코드 변경 등)은 마지막 종가로 평가가 고정됨 — 실제 상폐 손실·전환 가치는 반영 못함.")


def equal_weight_index(cal, universe_data, capital=1.0):
    """동일금액 매수 후 보유 지수 (자기금융, 리밸런싱 없음).
    cal[0] 에 거래 가능한(o,h,l,c > 0 · 유한) 종목에만 capital 을 동일금액으로 나눠 그날 종가에 매수,
    이후 매매 없음. 평가 = 주식수 × 마지막으로 확인된 거래 가능일 종가(정지·데이터 종료 후엔 직전값 유지).
    시작일에 거래 불가였던 종목(미상장·정지)은 편입하지 않음. 편입 종목이 없으면 capital 로 평탄."""
    px_held = []
    for _, (_, df) in universe_data.items():
        ok = (df[["o", "h", "l", "c"]] > 0).all(axis=1) & np.isfinite(df[["o", "h", "l", "c"]]).all(axis=1)
        px = df["c"].where(ok).reindex(cal)
        if np.isfinite(px.iloc[0]):
            px_held.append(px.ffill())
    if not px_held:
        return pd.Series(capital, index=cal, dtype=float)
    px = pd.concat(px_held, axis=1)
    shares = (capital / px.shape[1]) / px.iloc[0]
    return (px * shares).sum(axis=1)


def build_benchmark(cal, universe_data, refresh):
    sym, bdf, attempts = D.load_benchmark(refresh, start=cal[0], end=cal[-1])
    if bdf is not None:
        # 시작·종료 커버리지는 load_benchmark 에서 보장 (bfill 없음). 중간 결측만 직전값 유지(ffill).
        s = bdf["c"].reindex(bdf.index.union(cal)).ffill().reindex(cal)
        kind = f"KOSPI 지수 (fchart symbol={sym}) 보유"
    else:
        s = equal_weight_index(cal, universe_data)
        kind = EW_FALLBACK_KIND
    bench = s / s.iloc[0] * SIM.INITIAL_CAPITAL
    dd = bench / bench.cummax() - 1
    trough = dd.idxmin(); peak = bench[:trough].idxmax()
    r = bench.pct_change().dropna(); mx = r.abs().idxmax()
    return bench, {"kind": kind, "symbol": sym, "attempts": attempts,
                   "peak": str(peak.date()), "trough": str(trough.date()),
                   "max_daily_move": float(r[mx]), "max_daily_move_date": str(mx.date())}


def jsonable(o):
    if isinstance(o, dict): return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer): return int(o)
    return o


def pct(x, nd=1):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x*100:.{nd}f}%"


def num(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def summarize(eq, trades, bench):
    es = M.equity_stats(eq["equity"], eq["n_pos_day"])
    ts = M.trade_stats(trades)
    bs = M.equity_stats(bench)
    return es, ts, bs


def main():
    t0 = time.time()
    refresh = "--refresh" in sys.argv
    os.makedirs(RES, exist_ok=True)
    print("[1/4] data ...", flush=True)
    uni, failed = D.load_universe(refresh)
    bars_info = {c: {"bars": len(df), "first": str(df.index[0].date()), "last": str(df.index[-1].date())}
                 for c, (_, df) in uni.items()}
    print(f"  universe {len(uni)}/{len(D.UNIVERSE)} (failed {len(failed)})", flush=True)

    print("[2/4] simulate baseline ...", flush=True)
    eq, trades, scans = SIM.run(uni)
    cal = eq.index
    bench, bmeta = build_benchmark(cal, uni, refresh)
    print(f"  benchmark: {bmeta['kind']}", flush=True)

    print("[3/4] reference variant (live 14d re-entry cooldown) ...", flush=True)
    eq_cd, tr_cd, _ = SIM.run(uni, cooldown_days=14)

    print("[4/4] metrics/report ...", flush=True)
    es, ts, bs = summarize(eq, trades, bench)
    periods = M.period_report(eq["equity"], trades, bench)
    by_setup = M.group_stats(trades, "setup")
    by_setup_combo = M.combo_stats(trades, "setup")
    by_tag = M.group_stats(trades, "tags", normalize=M.normalize_tag)
    es_cd, ts_cd = M.equity_stats(eq_cd["equity"], eq_cd["n_pos_day"]), M.trade_stats(tr_cd)
    n_bad_tgt = int((trades["tgt1"] <= trades["entry_px"]).sum()) if len(trades) else 0
    n_stop_nonpos = int((trades["stop"] <= 0).sum()) if len(trades) else 0

    config = {k: getattr(SIM, k) for k in ("INITIAL_CAPITAL", "MAX_POS", "SLOT_FRACTION", "BUY_FEE",
              "SELL_FEE", "SELL_TAX", "SLIP_BUY", "SLIP_SELL", "MAX_HOLD", "REENTRY_COOLDOWN_DAYS")}
    out = {"generated": pd.Timestamp.now().isoformat(timespec="seconds"),
           "config": config, "data": {"count": D.COUNT, "universe_size": len(D.UNIVERSE),
           "loaded": len(uni), "failed": failed, "bars": bars_info},
           "benchmark": {**bmeta, **bs,
                         "method_note": ("지수 종가 보유 (시작·종료 커버리지 부족 심볼은 실패 처리, 중간 결측만 직전값 유지)"
                                         if bmeta["symbol"] else f"{EW_FALLBACK_KIND}. {EW_FALLBACK_NOTE}")},
           "exposure_note": "노출률 = 장중 보유 기준(n_pos_day > 0: 진입 단계 이후·청산 전 포지션 수) 거래일 비율. 당일 진입·청산일도 노출로 계산",
           "equity_curve_columns": {"n_pos": "종가 기준(청산 후) 보유 수, 마지막 행은 기간종료 청산 후 0",
                                    "n_pos_day": "장중 보유 기준(진입 후·청산 전) 보유 수 — 노출률 산출 기준"},
           "equity": es, "trades": ts, "periods": periods,
           "by_setup": by_setup, "by_setup_combo": by_setup_combo, "by_tag": by_tag,
           "n_scans": len(scans), "n_scans_with_slots": sum(1 for s in scans if s["slots"] > 0),
           "n_trades_tgt1_below_entry": n_bad_tgt,
           "n_trades_stop_nonpositive": n_stop_nonpos,
           "reference_variant_cooldown14": {"note": "라이브 swing_portfolio.weekly 의 14일 재진입 금지 반영 (SPEC 기준선 아님, 참고용)",
                                            "equity": es_cd, "trades": ts_cd}}
    json.dump(jsonable(out), open(os.path.join(RES, "swing_baseline.json"), "w"),
              ensure_ascii=False, indent=1)

    ec = pd.DataFrame({"date": cal.date, "equity": eq["equity"].round(0).values,
                       "benchmark": bench.round(0).values, "cash": eq["cash"].round(0).values,
                       "n_pos": eq["n_pos"].values, "n_pos_day": eq["n_pos_day"].values})
    ec.to_csv(os.path.join(RES, "equity_curve.csv"), index=False)
    trades.to_csv(os.path.join(RES, "trades.csv"), index=False, encoding="utf-8-sig")

    write_report(out, es, ts, bs, periods, by_setup, by_setup_combo, by_tag, es_cd, ts_cd, bmeta)
    print(f"done in {time.time()-t0:.0f}s → {RES}")
    print(f"CAGR {pct(es['cagr'])}  MDD {pct(es['mdd'])}  Calmar {num(es['calmar'])}  "
          f"PF {num(ts.get('profit_factor'))}  Exp {num(ts.get('expectancy_pct'))}%  "
          f"N {ts['n_trades']}  Win {pct(ts.get('win_rate'))}")


def write_report(out, es, ts, bs, periods, by_setup, by_combo, by_tag, es_cd, ts_cd, bmeta):
    L = []
    a = L.append
    a("# Phase 0 스윙 기준선 리포트 (swing_daily.py 룰 무수정 복제)\n")
    a(f"- 생성: {out['generated']}")
    a(f"- 기간: {es['start']} ~ {es['end']} ({es['days']} 거래일), 유니버스 {out['data']['loaded']}/{out['data']['universe_size']}종목, fchart 일봉 count={out['data']['count']}")
    if out["data"]["failed"]: a(f"- 데이터 실패 종목: {out['data']['failed']}")
    c = out["config"]
    a(f"- 설정: 초기자본 {c['INITIAL_CAPITAL']:,}원, 최대 {c['MAX_POS']}슬롯 × 초기자본 {c['SLOT_FRACTION']*100:.0f}%, "
      f"보유 최대 {c['MAX_HOLD']}거래일, 매수수수료 {c['BUY_FEE']*100:.3f}%, 매도수수료 {c['SELL_FEE']*100:.3f}% + 거래세 {c['SELL_TAX']*100:.2f}% (2026년 기준 설정값), "
      f"슬리피지 매수 +{c['SLIP_BUY']*100:.1f}% / 매도 -{c['SLIP_SELL']*100:.1f}%")
    a("\n## 벤치마크")
    a(f"- 사용: **{bmeta['kind']}**")
    if not bmeta["symbol"]:
        a(f"- 메모: {EW_FALLBACK_NOTE}")
    for t in bmeta["attempts"]:
        a(f"  - 시도 `{t['symbol']}`: " + (f"성공 ({t['bars']} bars, {t['first']}~{t['last']})" if t["ok"] else f"실패 ({t.get('error')})"))
    if bmeta.get("trough"):
        a(f"- 벤치 MDD 구간: 고점 {bmeta['peak']} → 저점 {bmeta['trough']}. 벤치 일간 최대 변동 {bmeta['max_daily_move']*100:+.1f}% ({bmeta['max_daily_move_date']}) "
          "— fchart 원자료 그대로이며 외부 소스와 교차검증하지 않았음.")
    a("\n## 핵심 지표 (전체)\n")
    a("| 지표 | 전략 | 벤치마크 |\n|---|---:|---:|")
    a(f"| 총수익률 | {pct(es['total_return'])} | {pct(bs['total_return'])} |")
    a(f"| CAGR | {pct(es['cagr'])} | {pct(bs['cagr'])} |")
    a(f"| MDD | {pct(es['mdd'])} | {pct(bs['mdd'])} |")
    a(f"| Calmar | {num(es['calmar'])} | {num(bs['calmar'])} |")
    a(f"| Sharpe (rf=0) | {num(es['sharpe'])} | {num(bs['sharpe'])} |")
    a(f"| 노출률 (장중 보유 기준) | {pct(es['exposure'])} | 100% |")
    a("\n| 거래 지표 | 값 |\n|---|---:|")
    a(f"| 총 거래수 | {ts['n_trades']} |")
    a(f"| 승률 | {pct(ts.get('win_rate'))} |")
    a(f"| Profit Factor | {num(ts.get('profit_factor'))} |")
    a(f"| 거래당 기대값 | {num(ts.get('expectancy_pct'))}% |")
    a(f"| 평균 익 / 평균 손 | {num(ts.get('avg_win_pct'))}% / {num(ts.get('avg_loss_pct'))}% |")
    a(f"| 최대 연속 손실 | {ts.get('max_consec_losses')} |")
    a(f"| 평균 보유일 | {num(ts.get('avg_hold_days'), 1)} |")
    a(f"| 청산 사유 | {', '.join(f'{k} {v}' for k, v in ts.get('exit_reasons', {}).items())} |")
    a("\n- PF = 순이익 거래 pnl 합 / 순손실 거래 pnl 합의 절댓값 (금액 기준), 기대값은 거래 수익률의 동일가중 평균.")
    a("\n## 구간 분해 (진입일 기준 거래 귀속, 최적화 아님)\n")
    a("수익률·구간 MDD·벤치 수익률/MDD 는 구간 시작 직전 거래일 종가를 기준점으로 포함해 계산 (구간 첫날 손익 포함).\n")
    a("| 구간 | 기간 | 거래수 | 승률 | 기대값 | PF | 수익률 | 구간 MDD | 벤치 수익률 | 벤치 MDD |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for p in periods:
        if p.get("note"): a(f"| {p['label']} | - | 0 | | | | | | | |"); continue
        a(f"| {p['label']} | {p['start']}~{p['end']} | {p['n_trades']} | {pct(p['win_rate'])} | {num(p['expectancy_pct'])}% | "
          f"{num(p['profit_factor'])} | {pct(p['return'])} | {pct(p['mdd'])} | {pct(p.get('bench_return'))} | {pct(p.get('bench_mdd'))} |")
    a("\n## 셋업별 (한 거래가 복수 셋업이면 각각에 포함)\n")
    a("| 셋업 | 거래수 | 승률 | PF | 기대값 | 평균보유 |\n|---|---:|---:|---:|---:|---:|")
    for k, s in by_setup.items():
        a(f"| {k} | {s['n_trades']} | {pct(s['win_rate'])} | {num(s['profit_factor'])} | {num(s['expectancy_pct'])}% | {num(s['avg_hold_days'],1)} |")
    a("\n### 셋업 조합별\n")
    a("| 셋업 조합 | 거래수 | 승률 | PF | 기대값 |\n|---|---:|---:|---:|---:|")
    for k, s in by_combo.items():
        a(f"| {k.replace('|', chr(92) + '|')} | {s['n_trades']} | {pct(s['win_rate'])} | {num(s['profit_factor'])} | {num(s['expectancy_pct'])}% |")
    a("\n## 태그별 (수치 태그는 그룹화: 'RSI N 중립'→'RSI 중립', '거래량 N배')\n")
    a("| 태그 | 거래수 | 승률 | PF | 기대값 |\n|---|---:|---:|---:|---:|")
    for k, s in by_tag.items():
        a(f"| {k} | {s['n_trades']} | {pct(s['win_rate'])} | {num(s['profit_factor'])} | {num(s['expectancy_pct'])}% |")
    a("\n## 참고 변형: 라이브 14일 재진입 금지 반영 (기준선 아님)\n")
    a("swing_portfolio.weekly 는 최근 14일 내 청산 종목을 제외한다. SPEC 기준선에는 없는 규칙이라 참고로만 별도 계산.\n")
    a(f"- CAGR {pct(es_cd['cagr'])}, MDD {pct(es_cd['mdd'])}, Calmar {num(es_cd['calmar'])}, PF {num(ts_cd.get('profit_factor'))}, "
      f"기대값 {num(ts_cd.get('expectancy_pct'))}%, 거래 {ts_cd['n_trades']}, 승률 {pct(ts_cd.get('win_rate'))}")
    a("\n## 해석/구현 메모")
    a("- 신호: swing_daily.analyze 본문 그대로 복제, as-of t 슬라이스의 최근 200봉(라이브 count=200)으로 계산. 70봉 미만이면 신호 없음 (초기 2021-09~ 구간은 200봉 미만이라 창이 짧음).")
    a("- 스캔: 매주 첫 거래일 D 장전, 직전 거래일 t 종가 기준. 진입: 신호일 다음 거래일(=D) 시가 +0.1%. 보유 종목은 스캔 제외, 빈 슬롯만 score 상위로 채움 (하한 없음, 동점은 UNIVERSE 순서).")
    a("- 청산: 진입 당일부터 체크. 손절(저가≤stop) 우선 > 목표(고가≥tgt1) > 20거래일째 종가. stop/tgt1 은 진입 신호값 고정.")
    a("- 갭 체결: 시가가 이미 손절가 아래면 시가로 손절, 시가가 목표가 위면 시가로 익절 (SPEC 문구는 '손절가로 청산'이나 갭다운을 손절가로 체결하는 건 낙관 편향이라 현실 체결로 처리).")
    a(f"- tgt1 ≤ 진입가인 거래 수: {out['n_trades_tgt1_below_entry']} (원본 룰상 60일 고점이 현재가 이하일 수 있음 — 룰 그대로 둠).")
    a(f"- stop≤0 거래 {out['n_trades_stop_nonpositive']}건 — 원본 신호 룰 그대로이며 양의 가격에서는 손절이 발동하지 않아 목표/시간/기간종료로만 청산됨.")
    a("- 기간 종료 시 미청산 포지션은 마지막 종가로 평가 청산(사유 '기간종료', 청산일=기간 종료일)하여 거래 통계에 포함.")
    a("- 거래정지일: fchart 는 o=h=l=0, v=0, c=직전종가로 내려준다. 시뮬에서는 진입·청산 체크·보유일 카운트에서 제외 (신호 입력은 라이브와 동일하게 원본 그대로).")
    a("- 데이터 종료 종목은 기간 종료 시 마지막 종가로 평가 청산 (실행 가능성 미보장, 소급 청산 아님). 사유 '데이터종료', 청산일=기간 종료일. "
      "데이터 종료 후 보유 중 평가는 마지막 종가로 유지.")
    a("- 거래일 달력 = 유니버스 절반 이상이 거래한 날짜.")
    a("- 노출률 = 장중 포지션 보유일(진입 단계 이후·청산 전 포지션 수 > 0) 비율 — 당일 진입·당일 청산일도 노출로 계산. "
      "equity_curve.csv: `n_pos` = 종가(청산 후) 기준, `n_pos_day` = 장중 보유 기준. 마지막 행은 기간종료 청산 후 값(cash=equity, n_pos=0).")
    a("- 벤치마크: 지수는 시작·종료 커버리지를 모두 검사해 부족하면 실패 처리 후 다음 대안 → 최종 폴백은 동일금액 매수 후 보유(buy-and-hold) 유니버스 지수 "
      "(시뮬 시작일에 거래 가능한 종목에만 초기자본을 동일금액 배분해 시작일 종가에 매수 후 무매매·리밸런싱 없음, 시작 후 신규 상장 종목은 편입하지 않음; "
      "거래정지 중에는 마지막 종가로 평가 유지, 데이터가 끝난 종목은 마지막 종가로 평가 고정 — 실제 상폐 손실 미반영 한계). "
      "지수 중간 결측은 직전값 유지(ffill), 초반 bfill 없음.")
    a("- ⚠ 유니버스 데이터 이슈: screen_5m.UNIVERSE 의 `042670` 은 '두산에너빌리티'로 표기돼 있으나 해당 코드의 fchart 데이터는 "
      "다른 종목(구 두산인프라코어/HD현대인프라코어로 추정; 2026-01-23 이후 데이터 없음, 정지 구간 다수)이다. 두산에너빌리티의 실제 코드는 034020. "
      "기준선은 라이브와 동일하게 042670 을 그대로 사용했다 (UNIVERSE 수정은 범위 밖).")
    open(os.path.join(RES, "swing_baseline_report.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
