#!/usr/bin/env python3
"""주간 스윙 포트폴리오 시뮬레이션 — 라이브(swing_portfolio.py weekly/monitor) 방식 재현.

타이밍 해석 (라이브와 동일):
  - 매주 첫 거래일 D 장전(라이브 월 08:30)에, 직전 거래일 t 종가까지의 데이터로 스캔
  - 신호일 t 의 "다음 거래일" = D 의 시가에 진입 (+슬리피지)
  - 진입 당일부터 매일 고가/저가로 손절/목표 체크 (라이브 monitor 와 동일)
청산 우선순위: 손절(저가<=stop) > 목표(고가>=tgt1) > 보유 MAX_HOLD 거래일째 종가.
  갭 체결: 시가가 이미 손절가 아래(또는 목표가 위)면 손절가/목표가가 아니라 시가에 체결
  (현실적인 대기주문 체결; 손절 갭다운을 손절가로 체결하는 낙관 편향 제거).
보유일: 진입일 = 1일째, MAX_HOLD(20)일째 종가 시간청산."""
import math
import pandas as pd
import numpy as np

from signals import scan_asof
import rules as RL

# ---- config 상수 (2026년 기준 설정값) ----
INITIAL_CAPITAL = 10_000_000
MAX_POS = 5                  # 라이브 MAX_POS
SLOT_FRACTION = 0.20         # 슬롯당 초기 자본의 20% 고정
BUY_FEE = 0.00015            # 매수 수수료 0.015% (2026년 기준 설정값)
SELL_FEE = 0.00015           # 매도 수수료 0.015% (2026년 기준 설정값)
SELL_TAX = 0.0018            # 증권거래세 0.18% (2026년 기준 설정값)
SLIP_BUY = 0.001             # 매수 슬리피지 +0.1%
SLIP_SELL = 0.001            # 매도 슬리피지 -0.1%
MAX_HOLD = 20                # 보유 20거래일 도달 시 종가 청산
REENTRY_COOLDOWN_DAYS = 0    # SPEC 기준선=0. 라이브 swing_portfolio 는 14일(달력일) 재진입 금지 → 참고 변형용


def trading_calendar(universe_data):
    """유니버스 절반 이상이 거래한 날짜 = 시장 거래일. (단일 종목의 비정상 이력 — 예: 상폐로 과거까지
    1250봉이 뻗은 종목 — 때문에 달력이 앞당겨지는 것을 방지)"""
    cnt = pd.Series(np.concatenate([df.index.unique().values for _, (_, df) in universe_data.items()])).value_counts()
    return pd.DatetimeIndex(cnt[cnt >= len(universe_data) / 2].index).sort_values()


def tradable(df, d):
    """d 일에 실제 거래가 있었는지. fchart 는 거래정지일을 o=h=l=0, v=0, c=직전종가로 내려준다."""
    if d not in df.index: return False
    o, h, l, c = (df.at[d, k] for k in ("o", "h", "l", "c"))
    return all(np.isfinite(x) and x > 0 for x in (o, h, l, c))


def week_first_days(cal):
    """각 주(ISO week)의 첫 거래일 → (D, 직전 거래일 t) 목록."""
    out = []
    prev_key = None
    for k, d in enumerate(cal):
        key = tuple(d.isocalendar()[:2])
        if key != prev_key and k > 0:
            out.append((d, cal[k-1]))
        prev_key = key
    return out


def run(universe_data, cooldown_days=REENTRY_COOLDOWN_DAYS, log=None, rules=None, index_data=None, scan_cache=None):
    """rules=None → Phase 0 기준선과 완전히 동일한 경로. rules(dict) 는 Phase 1 변형 옵션:
      stop_cap(bool, V1) / regime(bool, V2; index_data={"KOSPI": df, "KOSDAQ": df} 필요) /
      risk_frac(float, V3) / partial(bool, V4) / max_hold(int) / weekly_cb(float) / mdd_cb(bool) / trailing(bool) (V5) /
      regime_cap(dict, Phase 2 W2: 레짐별 상한 덮어쓰기, 기본 RL.REGIME_CAP) / skip_bad_stop(bool, Phase 2 W3) /
      drop_degenerate(bool, Phase 3 X1) / drop_tags(태그 목록, Phase 3 X2) — 스캔 단계 신호 제외 (RL.signal_filter_reasons).
    scan_cache: {t: scan_asof(universe_data, t) 전체 결과} 공유 dict (변형 간 재사용, 보유 제외는 필터로 적용 —
    scan_asof 의 exclude 는 순위 안정정렬 전 단순 제외이므로 결과 동일)."""
    R = rules or {}
    max_hold = R.get("max_hold", MAX_HOLD)
    cal = trading_calendar(universe_data)
    scan_days = dict(week_first_days(cal))
    bars = {code: df for code, (_, df) in universe_data.items()}
    names = {code: nm for code, (nm, _) in universe_data.items()}
    slot_alloc = INITIAL_CAPITAL * SLOT_FRACTION

    cash = float(INITIAL_CAPITAL)
    positions = []          # dict per open position
    trades, equity, scans = [], [], []
    last_close = {}         # code -> last known close (정지일 평가용)
    closed_on = {}          # code -> last exit date (cooldown 변형용)
    peak = float(INITIAL_CAPITAL)   # V5 MDD 서킷: 직전 거래일까지 종가 자본 고점
    mdd_mode = "normal"
    eq_dates, eq_vals = [], []

    for d in cal:
        # 1) 주간 스캔 + 신규 진입 (장전, 기존 보유분 기준 빈 슬롯만)
        if d in scan_days:
            t = scan_days[d]
            slots = MAX_POS - len(positions)
            rec = {"scan_day": str(d.date()), "signal_asof": str(t.date()), "slots": slots, "picks": []}
            cap = slots                       # 이번 스캔 신규 진입 상한 (Phase 0 = 빈 슬롯 전부)
            risk_frac = R.get("risk_frac")
            eq_prev = eq_vals[-1] if eq_vals else float(INITIAL_CAPITAL)   # 진입 직전 거래일 종가 평가액
            if R.get("regime"):
                reg, _ = RL.regime(index_data, t)
                rec["regime"] = reg
                rcap = R.get("regime_cap", RL.REGIME_CAP)[reg]
                if rcap is not None: cap = min(cap, rcap)
            if R.get("weekly_cb") is not None:
                wr = RL.prev_week_return(eq_dates, eq_vals, d, INITIAL_CAPITAL)
                rec["prev_week_ret"] = wr
                rec["weekly_cb"] = wr <= R["weekly_cb"]
                if rec["weekly_cb"]: cap = 0
            if R.get("mdd_cb"):
                dd = eq_prev / peak - 1
                mdd_mode = RL.next_mdd_mode(mdd_mode, dd)
                rec["dd"], rec["mdd_mode"] = dd, mdd_mode
                if mdd_mode == "halt": cap = 0
                elif mdd_mode == "half":
                    cap = min(cap, RL.HALF_MAX_NEW); risk_frac = RL.HALF_RISK_FRAC
            rec["cap"] = cap
            if slots > 0 and cap > 0:
                excl = {p["code"] for p in positions}
                if cooldown_days > 0:
                    excl |= {c for c, cd in closed_on.items() if (d - cd).days <= cooldown_days}
                if scan_cache is not None:
                    if t not in scan_cache: scan_cache[t] = scan_asof(universe_data, t)
                    ranked = [r for r in scan_cache[t] if r["code"] not in excl]
                else:
                    ranked = scan_asof(universe_data, t, exclude=excl)
                if R.get("stop_cap"):
                    kept, rej = [], {}
                    for r in ranked:
                        r2, why = RL.stop_cap_filter(r)
                        if r2 is None: rej[why] = rej.get(why, 0) + 1
                        else: kept.append(r2)
                    ranked = kept
                    rec["rejected"] = rej
                if R.get("drop_degenerate") or R.get("drop_tags"):   # Phase 3 X1/X2: 제외 후 다음 순위가 슬롯을 채움
                    kept, dropped = [], []
                    for k, r in enumerate(ranked):
                        why = RL.signal_filter_reasons(r, R.get("drop_degenerate", False), R.get("drop_tags", ()))
                        if why: dropped.append({"code": r["code"], "rank": k, "why": why})
                        else: kept.append(r)
                    ranked = kept
                    rec["sig_filtered"] = dropped   # rank = 보유 제외 후 필터 전 순위 (rank < cap → 필터 없었으면 진입 후보)
                for r in ranked[:cap]:
                    df = bars[r["code"]]
                    if not tradable(df, d):
                        continue  # 진입일 거래 없음(정지) → 슬롯 미사용 (체결 불가)
                    o = float(df.at[d, "o"])
                    buy_px = o * (1 + SLIP_BUY)
                    if R.get("skip_bad_stop"):
                        why = RL.bad_stop_reason(buy_px, r["stop"])
                        if why is not None:   # Phase 2 W3: 손절거리율 비정상 → 신호 건너뜀 (슬롯 미사용, 다음 순위로 대체 안 함)
                            rec.setdefault("skipped_bad_stop", []).append({"code": r["code"], "reason": why,
                                                                            "stop": r["stop"], "entry_px": buy_px})
                            continue
                    if risk_frac is not None:
                        budget = RL.risk_order_amount(eq_prev, buy_px, r["stop"], risk_frac, slot_alloc, cash)
                    else:
                        budget = min(slot_alloc, cash)
                    sh = math.floor(budget / (buy_px * (1 + BUY_FEE)))
                    if sh <= 0: continue
                    cost = sh * buy_px * (1 + BUY_FEE)
                    cash -= cost
                    pos = {"code": r["code"], "name": names[r["code"]],
                        "signal_date": t, "entry_date": d, "entry_open": o, "entry_px": buy_px,
                        "shares": sh, "cost": cost, "stop": r["stop"], "tgt1": r["tgt1"],
                        "signal_price": r["price"], "score": r["score"], "setup": r["setup"],
                        "tags": r["tags"], "held": 0}
                    if R:
                        pos.update({"ext": True, "tgt": r["tgt1"], "tgt2": r.get("tgt2"), "shares0": sh,
                                    "stop_struct": r.get("stop_struct", r["stop"]), "stop_entry": r["stop"],
                                    "atr14": r.get("atr14"), "rr": r.get("rr"), "stop_kind": "손절",
                                    "partial_date": None, "partial_fill": None, "partial_shares": 0,
                                    "partial_proceeds": 0.0, "max_high": -math.inf, "trail_on": False,
                                    "r1": buy_px + (buy_px - r["stop"]), "mdd_mode": rec.get("mdd_mode"),
                                    "regime": rec.get("regime"), "risk_frac": risk_frac})
                    positions.append(pos)
                    rec["picks"].append({"code": r["code"], "score": r["score"]})
            scans.append(rec)
        n_pos_day = len(positions)  # 장중 보유 기준 (진입 단계 이후, 청산 전) → 노출률용

        # 2) 보유 종목 청산 체크 (진입 당일 포함)
        still = []
        for p in positions:
            df = bars[p["code"]]
            if d > df.index[-1]:  # 데이터 종료(상장폐지 등): d 시점엔 종료 여부·체결 가능성을 알 수 없으므로
                still.append(p); continue  # 소급 청산하지 않고 보유 유지 (평가는 last_close), 기간 종료 시 청산
            if not tradable(df, d):
                still.append(p); continue  # 거래정지일: 체크/보유일 카운트 없음
            o, hi, lo, cl = (float(df.at[d, k]) for k in ("o", "h", "l", "c"))
            p["held"] += 1
            last_close[p["code"]] = cl
            if R:
                fill, reason, cash = _check_ext(p, d, o, hi, lo, cl, max_hold, R, cash)
            else:
                fill, reason = None, None
                if lo <= p["stop"]:
                    fill, reason = (min(o, p["stop"]), "손절")
                elif hi >= p["tgt1"]:
                    fill, reason = (max(o, p["tgt1"]), "목표")
                elif p["held"] >= MAX_HOLD:
                    fill, reason = (cl, "시간청산")
            if fill is None:
                still.append(p); continue
            cash += _close(p, d, fill, reason, trades)
            closed_on[p["code"]] = d
        positions = still

        # 3) 종가 평가
        for code, df in bars.items():
            if d in df.index and np.isfinite(df.at[d, "c"]) and df.at[d, "c"] > 0:
                last_close[code] = float(df.at[d, "c"])
        mv = sum(p["shares"] * last_close.get(p["code"], p["entry_open"]) for p in positions)
        equity.append({"date": d, "equity": cash + mv, "cash": cash, "n_pos": len(positions),
                       "n_pos_day": n_pos_day})
        eq_dates.append(d); eq_vals.append(cash + mv)
        peak = max(peak, cash + mv)

    # 기간 종료: 미청산 포지션은 마지막 종가로 평가 청산, 청산일=기간 종료일 (reason=기간종료).
    # 기간 종료 전에 데이터가 끝난 종목은 같은 방식으로 청산하되 reason=데이터종료 로 구분 (실행 가능성 미보장).
    end = cal[-1]
    for p in positions:
        reason = "데이터종료" if bars[p["code"]].index[-1] < end else "기간종료"
        cash += _close(p, end, last_close.get(p["code"], p["entry_open"]), reason, trades)
    eq = pd.DataFrame(equity).set_index("date")
    if len(eq):
        eq.iloc[-1, eq.columns.get_loc("equity")] = cash  # 종료 청산 비용 반영
        eq.iloc[-1, eq.columns.get_loc("cash")] = cash
        eq.iloc[-1, eq.columns.get_loc("n_pos")] = 0      # 종료 청산 후 (n_pos_day 는 장중 보유 그대로)
    return eq, pd.DataFrame(trades), scans


def _sell_proceeds(shares, fill):
    return shares * fill * (1 - SLIP_SELL) * (1 - SELL_FEE - SELL_TAX)


def _check_ext(p, d, o, hi, lo, cl, max_hold, R, cash):
    """Phase 1 청산 체크. 우선순위 손절(현재 stop: 구조/캡·본전·트레일링) > 목표(tgt1, 부분청산 후 tgt2) > 시간청산.
    V4 부분청산: 고가 ≥ tgt1 첫 도달 → 절반(내림) tgt1(갭이면 시가) 청산, 잔량 손절=max(현재, 매입단가)·목표=tgt2.
      1주뿐이면 전량 '목표' 청산. 부분청산 당일 잔량은 새 손절/목표를 다음 거래일부터 적용(장중 순서 불명),
      단 그날이 보유 상한일이면 종가 시간청산.
    V5 트레일링: 장 마감 후 갱신 → 다음 거래일부터 적용 (당일 고가로 당일 손절을 올리는 미래참조 방지).
    반환 (fill|None, reason|None, cash)."""
    if lo <= p["stop"]:
        return min(o, p["stop"]), p["stop_kind"], cash
    if hi >= p["tgt"]:
        if R.get("partial") and p["partial_date"] is None:
            if p["shares"] < 2:
                return max(o, p["tgt"]), "목표", cash
            half = p["shares"] // 2
            fill = max(o, p["tgt"])
            proceeds = _sell_proceeds(half, fill)
            cash += proceeds
            p.update({"partial_date": d, "partial_fill": fill, "partial_shares": half,
                      "partial_proceeds": proceeds, "shares": p["shares"] - half, "tgt": p["tgt2"]})
            be = p["cost"] / p["shares0"]          # 수수료 포함 매입단가
            if be > p["stop"]: p["stop"], p["stop_kind"] = be, "본전손절"
            if p["held"] >= max_hold:
                return cl, "시간청산", cash
            _update_trail(p, hi, R)
            return None, None, cash
        return max(o, p["tgt"]), ("목표2" if p["partial_date"] is not None else "목표"), cash
    if p["held"] >= max_hold:
        return cl, "시간청산", cash
    _update_trail(p, hi, R)
    return None, None, cash


def _update_trail(p, hi, R):
    if not R.get("trailing"): return
    p["max_high"] = max(p["max_high"], hi)
    if not p["trail_on"] and p["max_high"] >= p["r1"]:
        p["trail_on"] = True
    if p["trail_on"] and p["atr14"] is not None and np.isfinite(p["atr14"]):
        ts = p["max_high"] - RL.TRAIL_ATR_MULT * p["atr14"]
        if ts > p["stop"]: p["stop"], p["stop_kind"] = ts, "트레일링"


def _close(p, d, fill, reason, trades):
    sell_px = fill * (1 - SLIP_SELL)
    proceeds = p["shares"] * sell_px * (1 - SELL_FEE - SELL_TAX)
    if p.get("ext"):
        return _close_ext(p, d, fill, sell_px, proceeds, reason, trades)
    pnl = proceeds - p["cost"]
    trades.append({"code": p["code"], "name": p["name"],
        "signal_date": p["signal_date"].date(), "entry_date": p["entry_date"].date(),
        "exit_date": d.date(), "entry_px": round(p["entry_px"], 2), "exit_fill": round(fill, 2),
        "exit_px": round(sell_px, 2), "shares": p["shares"], "reason": reason,
        "ret_pct": (proceeds / p["cost"] - 1) * 100, "pnl": pnl, "hold_days": p["held"],
        "stop": round(p["stop"], 2), "tgt1": round(p["tgt1"], 2),
        "signal_price": p["signal_price"], "score": p["score"],
        "setup": "|".join(p["setup"]), "tags": "|".join(p["tags"])})
    return proceeds


def _close_ext(p, d, fill, sell_px, proceeds, reason, trades):
    """Phase 1 거래 기록: 부분청산 + 최종 청산을 한 거래로 합산 (pnl 합산, 수익률 = 총회수/총원가 - 1 = 가중평균)."""
    total = proceeds + p["partial_proceeds"]
    pnl = total - p["cost"]
    trades.append({"code": p["code"], "name": p["name"],
        "signal_date": p["signal_date"].date(), "entry_date": p["entry_date"].date(),
        "exit_date": d.date(), "entry_px": round(p["entry_px"], 2), "exit_fill": round(fill, 2),
        "exit_px": round(sell_px, 2), "shares": p["shares0"], "reason": reason,
        "ret_pct": (total / p["cost"] - 1) * 100, "pnl": pnl, "hold_days": p["held"],
        "stop": round(p["stop_entry"], 2), "tgt1": round(p["tgt1"], 2),
        "signal_price": p["signal_price"], "score": p["score"],
        "setup": "|".join(p["setup"]), "tags": "|".join(p["tags"]),
        "stop_struct": round(p["stop_struct"], 2), "stop_final": round(p["stop"], 2),
        "atr14": p["atr14"], "rr": p["rr"], "tgt2": p["tgt2"], "cost": p["cost"],
        "partial": p["partial_date"] is not None,
        "partial_date": p["partial_date"].date() if p["partial_date"] is not None else None,
        "partial_fill": round(p["partial_fill"], 2) if p["partial_fill"] is not None else None,
        "partial_shares": p["partial_shares"], "final_shares": p["shares"],
        "trail_on": p["trail_on"], "regime": p["regime"], "mdd_mode": p["mdd_mode"],
        "risk_frac": p["risk_frac"]})
    return proceeds
