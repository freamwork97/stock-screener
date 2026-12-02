#!/usr/bin/env python3
"""백테스트 지표: 자본곡선 기준 + 거래 기준 + 구간/셋업/태그 분해."""
import re
import numpy as np
import pandas as pd

TRADING_DAYS = 252
PERIODS = [  # (key, label, start, end) — walk-forward식 구간 분해 (최적화 아님)
    ("ALL", "전체", None, None),
    ("A", "구간A 2021-09~2023-12", "2021-09-01", "2023-12-31"),
    ("B", "구간B 2024", "2024-01-01", "2024-12-31"),
    ("C", "구간C 2025", "2025-01-01", "2025-12-31"),
    ("D", "구간D 2026", "2026-01-01", "2026-12-31"),
]


def cagr(eq):
    """연복리 수익률. 기간은 달력일/365.25."""
    eq = eq.dropna()
    if len(eq) < 2 or eq.iloc[0] <= 0: return float("nan")
    years = (eq.index[-1] - eq.index[0]) / pd.Timedelta(days=365.25)
    if years <= 0: return float("nan")
    return float((eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1)


def max_drawdown(eq):
    """최대낙폭 (음수, 예: -0.25 = -25%)."""
    eq = eq.dropna()
    if len(eq) == 0: return float("nan")
    return float((eq / eq.cummax() - 1).min())


def sharpe(eq, rf=0.0):
    r = eq.dropna().pct_change().dropna()
    if len(r) < 2 or r.std() == 0: return float("nan")
    return float((r.mean() - rf / TRADING_DAYS) / r.std() * np.sqrt(TRADING_DAYS))


def calmar(eq):
    m = max_drawdown(eq)
    return float(cagr(eq) / abs(m)) if m and m < 0 else float("nan")


def equity_stats(eq, n_pos=None):
    out = {"start": str(eq.index[0].date()), "end": str(eq.index[-1].date()), "days": int(len(eq)),
           "start_equity": float(eq.iloc[0]), "end_equity": float(eq.iloc[-1]),
           "total_return": float(eq.iloc[-1] / eq.iloc[0] - 1),
           "cagr": cagr(eq), "mdd": max_drawdown(eq), "sharpe": sharpe(eq), "calmar": calmar(eq)}
    if n_pos is not None:
        out["exposure"] = float((n_pos > 0).mean())  # n_pos = 장중 보유 기준(n_pos_day) 시리즈를 넘길 것
    return out


def max_consecutive_losses(rets):
    best = cur = 0
    for r in rets:
        cur = cur + 1 if r <= 0 else 0
        best = max(best, cur)
    return int(best)


def trade_stats(tr):
    n = int(len(tr))
    if n == 0:
        return {"n_trades": 0}
    r = tr["ret_pct"].astype(float)
    win, loss = tr[r > 0], tr[r <= 0]
    gp, gl = float(win["pnl"].sum()), float(-loss["pnl"].sum())
    return {"n_trades": n, "win_rate": float((r > 0).mean()),
            "profit_factor": float(gp / gl) if gl > 0 else float("inf"),
            "expectancy_pct": float(r.mean()),
            "avg_win_pct": float(win["ret_pct"].mean()) if len(win) else float("nan"),
            "avg_loss_pct": float(loss["ret_pct"].mean()) if len(loss) else float("nan"),
            "max_consec_losses": max_consecutive_losses(r.tolist()),
            "avg_hold_days": float(tr["hold_days"].mean()),
            "total_pnl": float(tr["pnl"].sum()),
            "exit_reasons": {k: int(v) for k, v in tr["reason"].value_counts().items()}}


def _window(s, start, end):
    if start: s = s[s.index >= pd.Timestamp(start)]
    if end: s = s[s.index <= pd.Timestamp(end)]
    return s


def _period_window(s, start, end):
    """구간 윈도우 = 구간 시작 직전 거래일 값 1개(기준점) + 구간 내 전체. 첫날 수익/낙폭이 누락되지 않게."""
    w = _window(s, start, end)
    if start:
        prior = s[s.index < pd.Timestamp(start)]
        if len(prior): w = pd.concat([prior.iloc[-1:], w])
    return w


def period_report(eq, trades, bench=None):
    """구간별: 거래수·승률·기대값·구간 MDD (+수익률, 벤치 수익률/MDD). 거래는 진입일 기준 귀속.
    수익률/MDD/CAGR 은 구간 시작 직전 거래일 종가 자본을 기준점으로 포함한 윈도우로 계산."""
    out = []
    ed = pd.to_datetime(trades["entry_date"]) if len(trades) else pd.Series(dtype="datetime64[ns]")
    for key, label, s, e in PERIODS:
        w = _period_window(eq, s, e)
        if len(w) < 2:
            out.append({"key": key, "label": label, "n_trades": 0, "note": "데이터 없음"}); continue
        m = pd.Series(True, index=trades.index) if len(trades) else None
        if len(trades):
            if s: m &= ed >= pd.Timestamp(s)
            if e: m &= ed <= pd.Timestamp(e)
        ts = trade_stats(trades[m]) if len(trades) else {"n_trades": 0}
        row = {"key": key, "label": label, "base_date": str(w.index[0].date()),
               "start": str(_window(eq, s, e).index[0].date()), "end": str(w.index[-1].date()),
               "n_trades": ts["n_trades"], "win_rate": ts.get("win_rate"),
               "expectancy_pct": ts.get("expectancy_pct"), "profit_factor": ts.get("profit_factor"),
               "return": float(w.iloc[-1] / w.iloc[0] - 1), "mdd": max_drawdown(w), "cagr": cagr(w)}
        if bench is not None:
            b = _period_window(bench.dropna(), s, e)
            if len(b) >= 2:
                row["bench_return"] = float(b.iloc[-1] / b.iloc[0] - 1)
                row["bench_mdd"] = max_drawdown(b)
        out.append(row)
    return out


def _explode(trades, col):
    t = trades.copy()
    t[col] = t[col].fillna("").str.split("|")
    return t.explode(col)


def normalize_tag(tag):
    """수치가 박힌 태그는 그룹화용으로 숫자 제거 (예: 'RSI 55 중립' → 'RSI 중립', '거래량 2.3배' → '거래량 N배')."""
    tag = re.sub(r"^RSI \d+ ", "RSI ", tag)
    tag = re.sub(r"^거래량 [\d.]+배$", "거래량 N배", tag)
    return tag


def group_stats(trades, col, normalize=None):
    if len(trades) == 0: return {}
    t = _explode(trades, col)
    if normalize: t[col] = t[col].map(normalize)
    t = t[t[col] != ""]
    out = {}
    for k, g in t.groupby(col):
        s = trade_stats(g)
        out[k] = {kk: s[kk] for kk in ("n_trades", "win_rate", "profit_factor", "expectancy_pct", "avg_hold_days")}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["n_trades"]))


def combo_stats(trades, col):
    if len(trades) == 0: return {}
    out = {}
    for k, g in trades.groupby(col):
        s = trade_stats(g)
        out[k] = {kk: s[kk] for kk in ("n_trades", "win_rate", "profit_factor", "expectancy_pct")}
    return dict(sorted(out.items(), key=lambda kv: -kv[1]["n_trades"]))
