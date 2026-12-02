#!/usr/bin/env python3
"""Phase 1 방어 룰 — 순수 함수 (simulate.run 의 rules 옵션에서 사용, 단위 테스트 대상).
파라미터는 전부 DASHBOARD_DESIGN.md 'MDD 최소화 원칙' 설계 고정값 (튜닝 없음).
모든 판단은 신호일 t(포함)까지의 데이터만 사용한다."""
import math
import numpy as np

from signals import slice_asof

# ---- 설계 고정값 ----
ATR_STOP_MULT = 2.0      # V1: stop_eff = max(구조적 stop, 신호가 - 2.0×ATR14)
MAX_STOP_DIST = 0.07     # V1: 손절 거리율 > 7% 제외
MIN_RR = 1.5             # V1: RR < 1.5 제외
REGIME_CAP = {"ON": None, "REDUCED": 3, "CAUTION": 2}   # V2: 신규 진입 상한 (None = 빈 슬롯 전부)
REGIME_CAP_HARDOFF = {"ON": None, "REDUCED": 3, "CAUTION": 0}   # Phase 2 W2: CAUTION 신규 0 (Phase 1 관찰 기반 사후 가설)
RISK_FRAC = 0.007        # V3: 1회 리스크 = 평가액 × 0.7%
WEEKLY_CB = -0.03        # V5: 직전 달력 주 수익률 ≤ -3% → 신규 0
MDD_HALF, MDD_HALT, MDD_RECOVER = -0.08, -0.12, -0.04   # V5: MDD 서킷 (히스테리시스 복귀 -4%)
HALF_RISK_FRAC, HALF_MAX_NEW = 0.0035, 2
TRAIL_ATR_MULT = 2.0     # V5: 최고가 - 2.0×ATR14(진입 시점 고정)
MAX_HOLD_V5 = 15
DROP_TAGS_P3 = ("전환선>기준선", "볼린저 눌림목 구간", "히스토그램 확대")   # Phase 3 X2: Phase 0 태그 통계 음수 기대값 3종 (정확 문자열)
MAX_HOLD_X4 = 15         # Phase 3 X4: 시간청산 20 → 15 거래일


def stop_cap_filter(sig, atr_mult=ATR_STOP_MULT, max_dist=MAX_STOP_DIST, min_rr=MIN_RR):
    """V1 스캔 단계 필터. 통과 시 (새 dict, None) — stop 을 stop_eff 로 교체하고 stop_struct/rr/stop_dist 추가.
    제외 시 (None, 사유). 신호 dict 는 변경하지 않는다 (스캔 캐시 공유)."""
    price, stop, tgt1, atr = sig["price"], sig["stop"], sig["tgt1"], sig.get("atr14", float("nan"))
    if not stop > 0:
        return None, "stop<=0"
    if not (np.isfinite(atr) and atr >= 0):
        return None, "atr없음"
    stop_eff = max(stop, price - atr_mult * atr)
    risk = price - stop_eff
    if not risk > 0:
        return None, "stop>=신호가"
    dist = risk / price
    if dist > max_dist:
        return None, "손절거리>7%"
    rr = (tgt1 - price) / risk
    if rr < min_rr:
        return None, "RR<1.5"
    return {**sig, "stop_struct": stop, "stop": float(stop_eff), "rr": float(rr), "stop_dist": float(dist)}, None


def signal_filter_reasons(sig, drop_degenerate=False, drop_tags=()):
    """Phase 3 X1/X2/X5 스캔 단계 필터. 제외 사유 목록 (빈 목록 = 통과). 신호 dict 는 변경하지 않는다.
    X1 퇴화: tgt1 <= 신호가(price) (동률 포함 제외). 그 외 RR/거리 조건 없음.
    X2 태그: 신호 tags 원소와 drop_tags 원소의 정확한 문자열 일치만 (부분 문자열 매칭 아님). 걸린 태그마다 사유 1개."""
    why = []
    if drop_degenerate and not sig["tgt1"] > sig["price"]:
        why.append("tgt1<=신호가")
    if drop_tags:
        tags = set(sig.get("tags") or ())
        why += [f"태그:{t}" for t in drop_tags if t in tags]
    return why


def index_state(df, t):
    """지수 t(포함) as-of 종가·MA20·MA60. 60봉 미만이면 None."""
    c = slice_asof(df, t)["c"].dropna()
    if len(c) < 60:
        return None
    return {"c": float(c.iloc[-1]), "ma20": float(c.iloc[-20:].mean()), "ma60": float(c.iloc[-60:].mean()),
            "asof": str(c.index[-1].date())}


def regime(index_data, t):
    """V2 레짐 판정 (신호일 t 종가 기준). index_data = {"KOSPI": df, "KOSDAQ": df}.
    CAUTION: 하나라도 종가 < MA60 / ON: 모두 종가 > MA20 and > MA60 / REDUCED: 그 외.
    MA60 산출 불가(지수 60봉 미만)면 판정 불가 → 보수적으로 CAUTION."""
    st = {k: index_state(df, t) for k, df in index_data.items()}
    if any(v is None for v in st.values()):
        return "CAUTION", st
    if any(v["c"] < v["ma60"] for v in st.values()):
        return "CAUTION", st
    if all(v["c"] > v["ma20"] and v["c"] > v["ma60"] for v in st.values()):
        return "ON", st
    return "REDUCED", st


def risk_order_amount(equity_prev, entry_px, stop_eff, risk_frac, cap, cash):
    """V3 주문금액 = 평가액×risk_frac / 손절거리율((진입가-stop_eff)/진입가), 상한 cap(초기자본 20%)·보유 현금.
    거리율 ≤ 0 (진입가가 이미 손절가 이하 — 갭다운) 이면 거리→0 극한과 같이 상한 적용."""
    dist = (entry_px - stop_eff) / entry_px
    amt = equity_prev * risk_frac / dist if dist > 0 else math.inf
    return min(amt, cap, cash)


def bad_stop_reason(entry_px, stop):
    """Phase 2 W3: 손절거리율 (진입가 − stop)/진입가 가 비정상이면 사유, 정상이면 None.
    비정상 = stop 결측/비유한, stop ≤ 0 (fchart 정지일 저가 0 이 구조적 손절 창에 들어간 경우 — 거리율 ≥ 100%),
    stop ≥ 진입가 (거리율 ≤ 0 — 갭다운으로 이미 손절선 아래)."""
    if stop is None or not np.isfinite(stop): return "stop결측"
    if stop <= 0: return "stop<=0"
    if stop >= entry_px: return "stop>=진입가"
    return None


def next_mdd_mode(prev, dd, half=MDD_HALF, halt=MDD_HALT, recover=MDD_RECOVER):
    """V5 MDD 서킷 모드 전이. dd = 직전 거래일 종가 자본의 고점 대비 낙폭 (음수).
    dd ≤ -12% → halt, dd ≤ -8% → half, 서킷 모드였고 dd ≤ -4% 이면 half 유지 (히스테리시스), 그 외 normal.
    (halt 에서 -12% 위로 회복하면 -4% 위 회복 전까지 half 로 단계 완화)"""
    if dd <= halt: return "halt"
    if dd <= half: return "half"
    if prev != "normal" and dd <= recover: return "half"
    return "normal"


def prev_week_return(dates, equities, d, initial):
    """D 가 속한 달력 주(월~일) 직전 주의 포트폴리오 수익률.
    = (직전 주 마지막 거래일 종가 자본) / (직전 주 시작 전 마지막 종가 자본, 없으면 초기자본) - 1.
    직전 주에 거래일이 없으면 0. dates/equities 는 d 이전 기록만 들어있어야 한다."""
    import pandas as pd
    wk_start = (pd.Timestamp(d) - pd.Timedelta(days=pd.Timestamp(d).weekday())).normalize()
    pw_start = wk_start - pd.Timedelta(days=7)
    in_pw = [k for k, x in enumerate(dates) if pw_start <= x < wk_start]
    if not in_pw:
        return 0.0
    end_eq = equities[in_pw[-1]]
    base = equities[in_pw[0] - 1] if in_pw[0] > 0 else initial
    return end_eq / base - 1
