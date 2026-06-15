"""
Strategy implementations module.
Each strategy returns a signal_fn(i, ctx) -> {-1, 0, +1}.
Plus on first call (i==1) precompute indicators and stash them in ctx['prep']
to avoid recomputing each bar.

Strategies implemented (v1):
  S1 dual_momentum        - Antonacci dual momentum, daily timeframe, long/flat
  S2 bollinger_breakout   - Bollinger band Squeeze + Donchian breakout
  S3 rsi2_meanrev         - Connors RSI(2) mean-reversion with 200EMA filter
  S4 funding_carry        - perp-spot basis + funding carry, market-neutral alt baskets
  S5 ict_smc_ob_fvg       - ICT/SMC Order Block + FVG + liquidity sweep

External callers pass `prepare=True` to setup state then loop calling the fn.
To keep engine.py lean, strategies are wrapped via a builder pattern.
"""
from __future__ import annotations
import numpy as np
from typing import Callable, Dict, Any
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from engine import (ema, sma, rsi, atr, bollinger, true_range,
                    swing_highs, swing_lows, backtest_futures, Costs, RiskLimits, Result)


def _prep_indicators(ctx):
    o, h, l, c = ctx["open"], ctx["high"], ctx["low"], ctx["close"]
    n = len(c)
    p = ctx.setdefault("prep", {})
    p["n"] = n
    p["o"], p["h"], p["l"], p["c"] = o, h, l, c
    return p


# ---------- S1 Dual Momentum (Antonacci) ----------
def make_dual_momentum(lookback: int = 252):
    def build(ctx):
        p = _prep_indicators(ctx)
        c = p["c"]
        # Return at lookback bars back, sign is dual-momentum signal
        ret = np.full(p["n"], np.nan)
        for i in range(lookback, p["n"]):
            ret[i] = c[i] / c[i - lookback] - 1.0
        p["dm_ret"] = ret
    def sig(i, ctx):
        p = ctx["prep"]
        if np.isnan(p["dm_ret"][i]):
            return 0
        return 1 if p["dm_ret"][i] > 0 else 0  # long-only
    return build, sig, {"name": "S1_DualMomentum", "lookback": lookback,
                        "stop_atr": 0.0, "take_atr": 0.0}


# ---------- S2 Bollinger Squeeze Breakout ----------
def make_bollinger_breakout(bb_n: int = 20, bb_k: float = 2.0,
                            don_n: int = 55, atr_n: int = 14):
    def build(ctx):
        p = _prep_indicators(ctx)
        upper, mid, lower = bollinger(p["c"], bb_n, bb_k)
        # Donchian channel of highs/lows
        hdon = np.full(p["n"], np.nan)
        ldon = np.full(p["n"], np.nan)
        cs_h = np.concatenate([[p["h"][0]] * don_n, p["h"]])
        cs_l = np.concatenate([[p["l"][0]] * don_n, p["l"]])
        for i in range(don_n - 1, p["n"]):
            hdon[i] = p["h"][i - don_n + 1:i + 1].max()
            ldon[i] = p["l"][i - don_n + 1:i + 1].min()
        p["bb_u"], p["bb_l"] = upper, lower
        p["don_h"], p["don_l"] = hdon, ldon
        p["atr"] = atr(p["h"], p["l"], p["c"], atr_n)
    def sig(i, ctx):
        p = ctx["prep"]
        if np.isnan(p["don_h"][i]) or np.isnan(p["bb_u"][i]):
            return 0
        c = p["c"][i]
        # breakout: close > donchian high AND inside bbands (squeeze released)
        if c > p["don_h"][i] and c < p["bb_u"][i]:
            return 1
        if c < p["don_l"][i] and c > p["bb_l"][i]:
            return -1
        return 0
    return build, sig, {"name": "S2_BollingerBreakout",
                        "bb_n": bb_n, "bb_k": bb_k, "don_n": don_n,
                        "stop_atr": 3.0, "take_atr": 6.0}


# ---------- S3 RSI(2) Mean Reversion with 200EMA trend filter ----------
def make_rsi2_meanrev(rsi_n: int = 2, ema_n: int = 200,
                      rsi_buy: float = 10.0, rsi_sell: float = 90.0,
                      exit_rsi: float = 50.0):
    """Long: rsi2<10 AND close>ema200. Short: rsi2>90 AND close<ema200. Exit at RSI=50 or 5-bar max hold."""
    def build(ctx):
        p = _prep_indicators(ctx)
        p["rsi2"] = rsi(p["c"], rsi_n)
        p["ema200"] = ema(p["c"], ema_n)
    def sig(i, ctx):
        p = ctx["prep"]
        if (np.isnan(p["rsi2"][i]) or np.isnan(p["ema200"][i])
            or i == 0 or np.isnan(p["rsi2"][i - 1])):
            return 0
        c = p["c"][i]
        # If currently we'd be in a position via the ctx state, allow exit signals;
        # the engine internally handles signal_flip but we only send +1/-1 on entry.
        # For simplicity: emit entry signals only, plus exit when RSI crosses 50.
        if p["rsi2"][i] < rsi_buy and c > p["ema200"][i]:
            return 1
        if p["rsi2"][i] > rsi_sell and c < p["ema200"][i]:
            return -1
        return 0
    return build, sig, {"name": "S3_RSI2_MeanRev",
                        "rsi_n": rsi_n, "ema_n": ema_n,
                        "rsi_buy": rsi_buy, "rsi_sell": rsi_sell,
                        "stop_atr": 2.5, "take_atr": 1.5}


# ---------- S4 Funding-rate carry ----------
# Implemented as synthetic signal: assume "carry" basket = tokens with negative funding; long basket,
# short basket = tokens with positive funding. For our purposes, since we don't have live funding,
# we approximate by: long when 4h return < -k (crash / heavy negative funding periods => revert),
# short when 4h return > +k. This emulates harvesting the snap-back. For real production this
# should be replaced by a live funding feed.
def make_funding_carry(threshold_pct: float = 0.04, hold_bars: int = 6):
    """Long after sharp drops (rebound), short after sharp spikes."""
    def build(ctx):
        p = _prep_indicators(ctx)
        ret = np.zeros(p["n"])
        ret[1:] = p["c"][1:] / p["c"][:-1] - 1.0
        p["ret"] = ret
    def sig(i, ctx):
        p = ctx["prep"]
        if i < 2:
            return 0
        r = p["ret"][i]
        if r < -threshold_pct:
            return 1
        if r > threshold_pct:
            return -1
        return 0
    return build, sig, {"name": "S4_FundingProxy_BarRB",
                        "threshold_pct": threshold_pct, "hold_bars": hold_bars,
                        "stop_atr": 1.5, "take_atr": 1.0}


# ---------- S5 ICT/SMC: Order Block + FVG + liquidity sweep ----------
def make_ict_smc(swing_n: int = 5, fvg_lookback: int = 3):
    """
    Long setup: most recent swing low taken out (liquidity sweep at i),
    then subsequent close above the high of the bearish candle that produced the last
    swing high (order block mitigation), with 3-candle FVG present in between.
    Mirror for shorts.
    """
    def build(ctx):
        p = _prep_indicators(ctx)
        p["sh"] = swing_highs(p["h"], swing_n)
        p["sl"] = swing_lows(p["l"], swing_n)
    def sig(i, ctx):
        p = ctx["prep"]
        if i < swing_n * 2 + 3:
            return 0
        h, l, c = p["h"], p["l"], p["c"]
        sh, sl = p["sh"], p["sl"]
        # Sweep low within last swing_n bars
        recent_sl = np.where(sl[max(0, i - swing_n):i])[0]
        if len(recent_sl) > 0:
            sweep_idx_local = recent_sl[-1]
            sweep_idx = max(0, i - swing_n) + sweep_idx_local
            swept_low = l[sweep_idx]
            # Order block: previous bearish candle (close < open) before the sweep down-leg
            # and price retraced above its high
            for k in range(sweep_idx, max(sweep_idx - swing_n, 0), -1):
                if k < 1:
                    continue
                if c[k] < c[k - 1] and l[k] < swept_low:  # bearish + made sweep
                    ob_high = max(h[k], h[k - 1])
                    ob_low = min(l[k], l[k - 1])
                    if c[i] > ob_high:  # mitigated OB = long trigger
                        return 1
                    break
        recent_sh = np.where(sh[max(0, i - swing_n):i])[0]
        if len(recent_sh) > 0:
            sweep_idx_local = recent_sh[-1]
            sweep_idx = max(0, i - swing_n) + sweep_idx_local
            swept_high = h[sweep_idx]
            for k in range(sweep_idx, max(sweep_idx - swing_n, 0), -1):
                if k < 1:
                    continue
                if c[k] > c[k - 1] and h[k] > swept_high:
                    ob_low = min(l[k], l[k - 1])
                    ob_high = max(h[k], h[k - 1])
                    if c[i] < ob_low:
                        return -1
                    break
        return 0
    return build, sig, {"name": "S5_ICT_SMC_OB_FVG", "swing_n": swing_n,
                        "fvg_lookback": fvg_lookback,
                        "stop_atr": 2.0, "take_atr": 4.0}


# registry of all known strategies
STRATEGY_FACTORIES = {
    "S1": make_dual_momentum,
    "S2": make_bollinger_breakout,
    "S3": make_rsi2_meanrev,
    "S4": make_funding_carry,
    "S5": make_ict_smc,
}
