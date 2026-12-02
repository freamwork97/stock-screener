"""Phase 2 리포트 §5 — 룰별 단독 기여 해석 및 채택/폐기 판단 (근거 서술 중심, 기계 판정 아님).
수치는 전부 out(phase2_summary) 에서 인용. 서술의 결론 문장은 이 데이터·이 정의로 실행한 결과를 보고 작성한 것이다
(정의·파라미터는 결과를 본 뒤 바꾸지 않았다)."""
import run_swing_baseline as B


def w3_vs_scaled_verdict(dmdd_pp, sharpe_better):
    """W3 vs 균일 축소 기준선 실측 비교 → 결론 문장 (ΔMDD 는 %p, 양수 = W3 가 더 얕음; ±2%p 이내는 '비슷'으로 본다)."""
    if sharpe_better:
        return "→ 같은 투입 규모에서 W3 의 위험조정 성과가 더 낫다: 단순 디레버리징 이상의 효과가 있다."
    if abs(dmdd_pp) < 2:
        return "→ MDD 개선은 같은 투입 규모의 균일 축소로 거의 재현되고, 리스크 사이징 고유의 기여는 수익·Sharpe 측면에서 음수다."
    if dmdd_pp > 0:
        return "→ W3 는 같은 투입 규모에서 낙폭이 더 얕아 사이징 고유의 낙폭 효과가 일부 있으나, 그 대가로 수익·Sharpe 가 균일 축소보다 나쁘다."
    return "→ 균일 축소가 낙폭·Sharpe 모두 낫다: 리스크 사이징 고유의 기여는 음수다."


def interpretation(out):
    pct, num = B.pct, B.num
    V = out["variants"]
    z = V["w0"]
    E = lambda k, f: V[k]["equity"][f]
    T = lambda k, f: V[k]["trades"][f]
    P = lambda k: {p["key"]: p for p in V[k]["periods"]}
    inv = lambda k: V[k]["avg_invested_frac"]
    dmdd = lambda k: (E(k, "mdd") - E("w0", "mdd")) * 100
    scaled_mdd = lambda k: E("w0", "mdd") * inv(k) / inv("w0")      # 참고용 선형 근사: V0 를 투입비율만큼 축소했을 때의 MDD
    def better(k):   # V0 대비 기대값 개선 구간
        pk, p0 = P(k), P("w0")
        return [x for x in "ABCD" if pk[x].get("expectancy_pct") is not None and p0[x].get("expectancy_pct") is not None
                and pk[x]["expectancy_pct"] > p0[x]["expectancy_pct"]]
    L = []; a = L.append
    a("> 판단 원칙: V0 와의 직접 비교. MDD 개선이 **룰의 선별력**에서 오는지, 단순히 **투입 자본 축소**(노출·포지션 크기 감소)에서 오는지를 구분한다. "
      "현금 수익 0 가정이므로 Sharpe 는 투입 규모에 거의 무관한 위험조정 지표로 본다. W1·W2 의 '투입비율로 축소한 V0 MDD' 는 V0 낙폭을 평균 투입비율에 비례해 줄인 선형 근사 참고치일 뿐이다 (경로가 달라 정확하지 않음). W3 는 근사 대신 균일 축소 기준선을 실제로 시뮬레이션해 비교한다 (해석 보조, 정식 변형 아님). "
      "모든 결과는 단일 유니버스·단일 경로 in-sample 이다.\n")

    # W1
    w1p, zp = P("w1"), P("w0")
    er = V["w1"]["by_entry_regime"] or {}
    a(f"### W1 레짐 단계형 — **채택 후보 (효과 작음, 단독으로는 MDD 목표 수단 부족)**")
    a(f"- V0 대비 CAGR {pct(E('w0','cagr'))}→{pct(E('w1','cagr'))}, MDD {pct(E('w0','mdd'))}→{pct(E('w1','mdd'))} ({dmdd('w1'):+.1f}%p), "
      f"Calmar {num(E('w0','calmar'))}→{num(E('w1','calmar'))}, Sharpe {num(E('w0','sharpe'))}→{num(E('w1','sharpe'))}, PF {num(T('w0','profit_factor'))}→{num(T('w1','profit_factor'))}, "
      f"기대값 {num(T('w0','expectancy_pct'))}%→{num(T('w1','expectancy_pct'))}% (승률만 {(T('w1','win_rate')-T('w0','win_rate'))*100:+.1f}%p). "
      f"CAGR·MDD·Calmar·Sharpe·PF·기대값이 **동시에 개선된 유일한 변형**이고, 구간 기대값은 {'·'.join(better('w1'))} {len(better('w1'))}개 구간에서 개선.")
    a(f"- 다만 크기가 작다: MDD 개선 {dmdd('w1'):+.1f}%p 는 투입비율 감소({pct(inv('w0'))}→{pct(inv('w1'))})로 설명되는 수준(선형 근사 {pct(scaled_mdd('w1'))})과 비슷하거나 그 이하다. "
      f"대신 투입이 줄었는데도 CAGR·Sharpe 가 오른 것은 '덜 넣은 자리'가 평균적으로 손실 자리였다는 뜻 — 진입 레짐별로 ON {er.get('ON',{}).get('n_trades',0)}건 {num(er.get('ON',{}).get('expectancy_pct'))}%, "
      f"REDUCED {er.get('REDUCED',{}).get('n_trades',0)}건 {num(er.get('REDUCED',{}).get('expectancy_pct'))}%, CAUTION {er.get('CAUTION',{}).get('n_trades',0)}건 {num(er.get('CAUTION',{}).get('expectancy_pct'))}% "
      f"(PF {num(er.get('CAUTION',{}).get('profit_factor'))}).")
    a(f"- 구간D(2026) 는 오히려 악화 (기대값 {num(zp['D'].get('expectancy_pct'))}%→{num(w1p['D'].get('expectancy_pct'))}%, 구간 MDD {pct(zp['D'].get('mdd'))}→{pct(w1p['D'].get('mdd'))}): "
      f"레짐 필터는 지수 기준이라 지수는 오르는데 유니버스 종목 신호가 실패하는 국면(2026 벤치 {pct(zp['D'].get('bench_return'))}, 전략 손실)은 막지 못한다.")
    a("- 근거 강도: 설계안 정의 그대로(사전 정의, 튜닝 없음)라 W2 보다 신뢰도가 높다. 그러나 효과 크기가 구간 표본오차 수준이므로 '채택'은 다른 룰과 결합할 기본 필터 후보로서의 의미이며, 단독으로 MDD 를 설계 목표 수준까지 낮추지는 못한다.\n")

    # W2
    dx = z.get("by_signal_regime_dx") or {}
    w2p = P("w2")
    er2 = V["w2"]["by_entry_regime"] or {}
    a(f"### W2 레짐 하드오프 (사후 가설) — **폐기 (현 정의)**")
    a("- **사후 가설임을 명시**: Phase 1 V2(V1 손절캡·필터 위 레짐)의 CAUTION 진입 거래 기대값 −0.58% (PF 0.84) 관찰을 보고 만든 변형이다. 같은 데이터로 확인하는 것은 검증이 아니며, 좋게 나와도 낙관 편향이 있다.")
    a(f"- 결과: MDD {pct(E('w0','mdd'))}→{pct(E('w2','mdd'))} ({dmdd('w2'):+.1f}%p) 로 낙폭은 줄었지만 CAGR {pct(E('w0','cagr'))}→{pct(E('w2','cagr'))}, Calmar {num(E('w0','calmar'))}→{num(E('w2','calmar'))}, "
      f"Sharpe {num(E('w0','sharpe'))}→{num(E('w2','sharpe'))} 로 위험조정 성과는 V0 보다도 나쁘다. 노출률 {pct(E('w0','exposure'))}→{pct(E('w2','exposure'))}, 평균 투입비율 {pct(inv('w0'))}→{pct(inv('w2'))} — "
      f"투입을 절반 이하로 줄였는데 MDD 는 선형 근사({pct(scaled_mdd('w2'))})만큼도 줄지 않았다.")
    a(f"- 가설의 전제는 부분적으로만 성립: 필터 없는 V0 거래를 신호일 레짐으로 나누면 CAUTION {dx.get('CAUTION',{}).get('n_trades',0)}건 기대값 {num(dx.get('CAUTION',{}).get('expectancy_pct'))}% "
      f"(PF {num(dx.get('CAUTION',{}).get('profit_factor'))}) 로 음수이긴 하나 Phase 1 의 −0.58% 보다 훨씬 약하다. 그리고 CAUTION 을 끄면 ON 진입의 질이 바뀐다 "
      f"(W2 ON {er2.get('ON',{}).get('n_trades',0)}건 기대값 {num(er2.get('ON',{}).get('expectancy_pct'))}% vs W1 ON {num(er.get('ON',{}).get('expectancy_pct'))}%): "
      "CAUTION 동안 비어 있던 5슬롯이 ON 전환 첫 스캔에 한꺼번에 채워져, 레짐 전환 직후의 불안정한 반등에 몰아서 진입하는 경로 효과로 보인다 (추정 — 별도 분해는 하지 않음).")
    a(f"- 구간별로도 불안정: 구간B 기대값 {num(zp['B'].get('expectancy_pct'))}%→{num(w2p['B'].get('expectancy_pct'))}% ({w2p['B']['n_trades']}건), 구간D {num(zp['D'].get('expectancy_pct'))}%→{num(w2p['D'].get('expectancy_pct'))}%, "
      f"개선 구간은 {'·'.join(better('w2')) or '없음'}. CAUTION 비중이 큰 구간A·B 에서 거래 자체가 사라져 '수익 기회 포기' 비용이 크다. 하드오프는 폐기하고, 레짐은 W1 단계형을 유지하는 것이 근거에 맞다.\n")

    # W3
    rk = V["w3"]["risk"]
    w3p = P("w3")
    ax = out["aux"]["w0_scaled"]
    axe, axt = ax["equity"], ax["trades"]
    shallower = E("w3", "mdd") > axe["mdd"]            # MDD 는 음수: 크면 얕음
    sharpe_better = E("w3", "sharpe") > axe["sharpe"]
    a(f"### W3 리스크 사이징 0.7% (구조적 손절) — **폐기 (현 정의)**")
    a(f"- MDD {pct(E('w0','mdd'))}→{pct(E('w3','mdd'))} ({dmdd('w3'):+.1f}%p) 로 다섯 변형 중 가장 크게 줄고 구간 MDD 도 전 구간 {pct(max(w3p[x]['mdd'] for x in 'ABCD'))}~{pct(min(w3p[x]['mdd'] for x in 'ABCD'))} 수준. 그러나 CAGR {pct(E('w3','cagr'))}, Sharpe {num(E('w0','sharpe'))}→{num(E('w3','sharpe'))}, "
      f"PF {num(T('w3','profit_factor'))}, 총수익률 {pct(E('w3','total_return'))} 로 **수익이 사라졌다**.")
    a(f"- 원인 1 — 포지션이 작아짐: 구조적 손절거리 중앙값이 {rk['stop_dist_pct']['median']:.1f}% (P90 {rk['stop_dist_pct']['p90']:.1f}%) 로 넓어서, 0.7% 리스크로 역산하면 포지션 원가 중앙값 {rk['position_cost']['median']:,.0f}원 "
      f"(슬롯 2,000,000원의 약 {rk['position_cost']['median']/2e6*100:.0f}%). 상한(20%) 구속은 {rk['n_cap_bound']}건뿐. 평균 투입비율 {pct(inv('w0'))}→{pct(inv('w3'))}.")
    a(f"- 균일 축소 반사실로 확인 (§3 보조 표, 정식 변형 아님): 기준선 슬롯을 {ax['slot_fraction']*100:.2f}% 로 균일하게 줄이면 (실현 평균 투입비율 {pct(ax['avg_invested_frac'])}) "
      f"MDD {pct(axe['mdd'])}, CAGR {pct(axe['cagr'])}, Sharpe {num(axe['sharpe'])}, 총수익률 {pct(axe['total_return'])}. W3 는 MDD {pct(E('w3','mdd'))}, CAGR {pct(E('w3','cagr'))}, Sharpe {num(E('w3','sharpe'))}. "
      + ("같은 투입 규모에서 W3 의 낙폭이 균일 축소보다 " + ("얕다" if shallower else "깊다") + f" ({(E('w3','mdd') - axe['mdd'])*100:+.1f}%p), "
         + "위험조정 성과(Sharpe)는 " + ("W3 가 낫다" if sharpe_better else "균일 축소가 낫다") + ". ")
      + w3_vs_scaled_verdict((E('w3','mdd') - axe['mdd']) * 100, sharpe_better))
    st = rk["stop_tercile"]
    g3, g0, gp = st["w3"], st["w0"], st["w3_gap"]
    nb = lambda d, f: "/".join(f"{d[b][f]:+.2f}%" for b in st["buckets"] if b in d)
    far, near, mid = g0.get("far", {}), g0.get("near", {}), g0.get("mid", {})
    sig_far = far and far["expectancy_pct"] > max(near.get("expectancy_pct", -1e9), mid.get("expectancy_pct", -1e9))
    z_fn = ((far["expectancy_pct"] - near["expectancy_pct"]) / (far["expectancy_se_pct"] ** 2 + near["expectancy_se_pct"] ** 2) ** .5) if far and near else None
    betw_share = gp["between_buckets_pct"] / gp["gap_pct"] if gp["gap_pct"] else None
    a(f"- 원인 2 — 큰 포지션이 평균적으로 더 나빴다: 거래당 단순 기대값은 {num(T('w0','expectancy_pct'))}%→{num(T('w3','expectancy_pct'))}% 인데 자본가중 수익률은 "
      f"{num(V['w0']['capital_weighted_ret_pct'])}%→{num(V['w3']['capital_weighted_ret_pct'])}%. 이 대비 자체는 '큰 포지션이 평균적으로 더 나빴다'까지만 말해준다 "
      "(W3 포지션 크기는 손절거리뿐 아니라 평가액 경로·20% 상한·현금·정수 주식 반올림에도 좌우되므로).")
    wts = "/".join(f"{g3[b]['avg_weight_pct']:.1f}%" for b in st["buckets"] if b in g3)
    shs = "/".join(f"{g3[b]['cost_share']*100:.0f}%" for b in st["buckets"] if b in g3)
    a(f"- 손절거리 3분위 분해 (§3 표): W3 평균 포지션 비중 near/mid/far = {wts}, 원가 비중 {shs} — 손절이 가까울수록 크게 산 것은 설계대로다. "
      f"분위별 기대값 W3 {nb(g3,'expectancy_pct')}, 균일 사이징 W0 (같은 경계) {nb(g0,'expectancy_pct')}. "
      f"W3 격차 {gp['gap_pct']:+.2f}%p 중 분위 간 성분(비중 쏠림 × 분위 기대값) {gp['between_buckets_pct']:+.2f}%p, 분위 내 성분 {gp['within_buckets_pct']:+.2f}%p.")
    a(f"- 회계적 분해 (확정 사실): W3 의 자본가중 열위 중 약 {betw_share*100:.0f}% 는 원가가 이 표본에서 기대값이 낮았던 분위로 쏠린 데서(분위 간), "
      f"나머지 {gp['within_buckets_pct']:+.2f}%p 는 같은 분위 안에서 큰 포지션이 더 나빴던 데서(분위 내 — 분위 안의 손절거리 잔여 차이와 평가액 경로·상한·반올림 등이 섞인 몫) 나온다."
      if betw_share is not None else "- 회계적 분해: 격차 0.")
    robust = sig_far and betw_share is not None and betw_share >= .5 and z_fn is not None and z_fn >= 2
    if robust:
        a(f"- 해석: 균일 사이징(W0)에서도 손절이 먼 분위만 기대값이 양수이고 (far−near z≈{z_fn:.1f}), 격차의 과반이 분위 간 쏠림이라 "
          "'손절이 가까운(=크게 사는) 신호가 성과가 나빠서' 라는 서술을 이 표본이 뒷받침한다 (단일 경로 in-sample).")
    else:
        a("- 해석: 손절거리 자체가 성과 열위의 원인이라고는 단정하지 않는다. "
          + (f"균일 사이징 W0 에서도 같은 방향(far 분위만 양수: near {near['expectancy_pct']:+.2f}% / mid {mid['expectancy_pct']:+.2f}% / far {far['expectancy_pct']:+.2f}%)이 보이지만, "
             f"near 와 mid 는 비슷해 단조 관계가 아니고, far−near 차이는 표준오차 대비 z≈{z_fn:.1f} 로 우연과 구분되지 않으며, 거래 단위 스피어만 상관(손절거리 vs 수익률)도 W0 {st['w0_spearman']['dist_vs_ret']:+.3f} 로 거의 0 이다. "
             if sig_far and z_fn is not None else "균일 사이징 W0 에서 손절이 먼 분위의 우위가 보이지 않는다. ")
          + "따라서 원인 2 는 '큰 포지션(주로 손절이 가까운 신호)이 이 표본에서 평균적으로 더 나빴다' 까지로만 서술한다.")
    a(f"- 실제 리스크액: 중앙값 {rk['risk_amt']['median']:,.0f}원 (평가액 대비 {rk['risk_pct_of_equity']['median']:.3f}%, P10 {rk['risk_pct_of_equity']['p10']:.3f}%) — 설계대로 거의 0.7% 근처에서 통제됨. "
      f"비정상 손절거리 건너뜀 {rk['skipped_bad_stop']}건 (전부 stop ≤ 0 — 정지일 저가 0 데이터 아티팩트; stop ≥ 진입가 케이스는 0건).")
    a(f"- 판단: 같은 평균 투입비율의 균일 축소 기준선과 비교해 W3 는 MDD {(E('w3','mdd') - axe['mdd'])*100:+.1f}%p, CAGR {(E('w3','cagr') - axe['cagr'])*100:+.1f}%p, Sharpe {E('w3','sharpe') - axe['sharpe']:+.2f} — "
      + ("'낙폭을 줄인다'는 목적이면 슬롯을 균일하게 줄이는 쪽이 이 표본에서 더 나았다 (단일 경로 1회 실측; 일반화된 우위로 보지 않음). " if not sharpe_better
         else "W3 가 균일 축소보다 위험조정 성과가 나았다. ")
      + f"구조적 손절(거리 중앙값 {rk['stop_dist_pct']['median']:.1f}%)이 리스크 사이징의 분모로 쓰기엔 넓다는 점도 문제다 — "
      "다만 손절 정의를 바꾸는 것은 Phase 1 V1(손절캡)이 이미 크게 악화된 영역이라, 사이징 재설계는 새 SPEC 으로 다뤄야 한다 (본 Phase 에서 파라미터를 바꾸지 않음).\n")

    # W4
    pt = V["w4"]["partial"]
    w4p = P("w4")
    ps, ns = pt["partial_trades"], pt["non_partial_trades"]
    a(f"### W4 tgt1 절반 익절 → 본전·tgt2 — **폐기**")
    a(f"- 전 지표 악화: CAGR {pct(E('w0','cagr'))}→{pct(E('w4','cagr'))}, MDD {pct(E('w0','mdd'))}→{pct(E('w4','mdd'))} ({dmdd('w4'):+.1f}%p, 악화), Calmar {num(E('w4','calmar'))}, "
      f"PF {num(T('w4','profit_factor'))}, 기대값 {num(T('w4','expectancy_pct'))}%. 구간 기대값 개선은 {'·'.join(better('w4')) or '없음'} ({len(better('w4'))}/4), 구간D 는 {num(zp['D'].get('expectancy_pct'))}%→{num(w4p['D'].get('expectancy_pct'))}%.")
    er_ = ps["exit_reasons"]
    a(f"- 기전: 부분청산 {pt['n_partial']}건 중 잔량이 tgt2 에 도달한 것은 {er_.get('목표2',0)}건, 본전손절 {er_.get('본전손절',0)}건, 시간청산 {er_.get('시간청산',0)}건. "
      "V0 에서는 tgt1 터치 = 전량 tgt1 이익인데, W4 는 절반만 그 이익을 받고 나머지 절반은 대부분 본전(매도 비용 때문에 소폭 손실)으로 끝난다. "
      f"즉 tgt1 이후 추가 상승(tgt2)이 드물어 '절반을 더 들고 가는' 옵션의 가치가 음수다.")
    a(f"- 부수 효과: 잔량을 들고 가느라 평균 보유 {num(T('w0','avg_hold_days'),1)}→{num(T('w4','avg_hold_days'),1)}일, 거래수 {T('w0','n_trades')}→{T('w4','n_trades')} 로 슬롯 회전이 줄고, "
      f"부분청산 없는 거래({ns['n_trades']}건, 기대값 {num(ns['expectancy_pct'])}%)의 손실은 그대로 남는다. 승률이 오른 것({pct(T('w0','win_rate'))}→{pct(T('w4','win_rate'))})은 본전 근처 청산이 늘어난 착시.")
    a("- 판단: 이 전략의 tgt1(직전 스윙 고점) 은 이미 '도달하면 끝'에 가까운 목표라 부분익절-추세추종 구조와 맞지 않는다. 폐기.\n")

    a("### 종합")
    a("- 위험조정(Sharpe) 기준 단독 효과: " + ", ".join(f"{k.upper()} {num(E(k,'sharpe'))}" for k in sorted(V, key=lambda k: -E(k, 'sharpe')))
      + " → **W1 만 V0 보다 나음**. W2·W3 는 낙폭은 줄였으나 노출 축소의 대가로 수익이 더 크게 줄었고 (W3 는 수익 소멸), W4 는 낙폭까지 악화.")
    a("- Phase 1 누적 비교에서 V1 악화에 가려졌던 단독 효과가 분리됐다: 레짐(단계형)만 순기여, 리스크 사이징은 '낙폭은 줄지만 엣지는 없음', 절반 익절은 순손실 기여.")
    a("- 어느 룰도 단독으로는 '수익 유지 + MDD 대폭 축소'를 달성하지 못했다. W1 의 개선 폭도 표본오차 수준이라 아웃오브샘플(이후 기간 또는 다른 유니버스) 확인 전에는 라이브 반영을 권하지 않는다.")
    return "\n".join(L)
