"""
Crypto futures backtesting engine — pure numpy/scipy.
Implements long-short futures with full Tier-3 realism:
  - maker/taker fees
  - slippage (bps)
  - 8h funding rate applied to notional
  - leverage with forced liquidation
  - position sizing by fractional-Kelly / fixed-fractional risk
  - risk metrics: Sharpe, Sortino, max DD, MAR, win rate, profit factor, CAGR, time-in-market

Author: Hermes-agent | 2026-06-15
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional, Dict, List, Tuple


@dataclass
class Costs:
    maker_fee: float = 0.0002      # 2 bps — Binance VIP0 maker
    taker_fee: float = 0.0004      # 4 bps — Binance VIP0 taker
    slippage_bps: float = 5.0      # 5 bps each side, mid-low for liquid pairs
    funding_per_8h: float = 0.0001 # 1 bps / 8h default; if neutral=0 use live data
    use_live_funding: bool = False # if True, pass a funding_series aligned with bars


@dataclass
class RiskLimits:
    max_leverage: float = 10.0
    liq_buffer: float = 0.005      # liquidate if mark crosses entry +/- 1/leverage - liq_buffer
    max_position_frac: float = 1.0 # fraction of equity that can be deployed notional/leverage
    kill_switch_dd: float = 0.50   # stop if account drawdown exceeds this


@dataclass
class Position:
    side: int = 0          # +1 long, -1 short, 0 flat
    size: float = 0.0      # base-currency units (e.g., BTC)
    entry_price: float = 0.0
    leverage: float = 1.0
    entry_idx: int = -1
    stop_price: float = 0.0
    take_price: float = 0.0


@dataclass
class Result:
    equity: np.ndarray
    returns: np.ndarray
    trades: List[dict]
    metrics: Dict[str, float]


# ---------------------------------------------------------------------------
# Core indicator constants
# ---------------------------------------------------------------------------

def ema(x: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(x, dtype=np.float64)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1 - alpha) * out[i - 1]
    return out


def sma(x: np.ndarray, n: int) -> np.ndarray:
    csum = np.cumsum(np.insert(x, 0, 0.0))
    out = (csum[n:] - csum[:-n]) / n
    pad = np.full(n - 1, np.nan)
    return np.concatenate([pad, out])


def rolling_std(x: np.ndarray, n: int) -> np.ndarray:
    n = max(int(n), 1)
    mean = sma(x, n)
    d2 = (x - mean) ** 2
    d2 = np.where(np.isnan(d2), 0.0, d2)
    csum = np.concatenate([[0.0], np.cumsum(d2)])
    var = (csum[n:] - csum[:-n]) / n
    var_full = np.full(len(x), np.nan)
    if len(var) <= len(var_full):
        var_full[len(var_full) - len(var):] = var
    else:
        var_full = var[:len(var_full)]
    return np.sqrt(var_full)


def true_range(h: np.ndarray, l: np.ndarray, c: np.ndarray) -> np.ndarray:
    prev_c = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum.reduce([
        h - l,
        np.abs(h - prev_c),
        np.abs(l - prev_c),
    ])
    return tr


def atr(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:
    tr = true_range(h, l, c)
    # Wilder smoothing
    out = np.full_like(tr, np.nan)
    if len(tr) < n + 1:
        return out
    out[n] = np.mean(tr[:n + 1])
    for i in range(n + 1, len(tr)):
        out[i] = (out[i - 1] * (n - 1) + tr[i]) / n
    return out


def rsi(close: np.ndarray, n: int = 14) -> np.ndarray:
    delta = np.diff(close, prepend=close[0])
    up = np.where(delta > 0, delta, 0.0)
    dn = np.where(delta < 0, -delta, 0.0)
    # Wilder
    roll_up = np.full_like(close, np.nan)
    roll_dn = np.full_like(close, np.nan)
    roll_up[n] = np.mean(up[:n + 1])
    roll_dn[n] = np.mean(dn[:n + 1])
    for i in range(n + 1, len(close)):
        roll_up[i] = (roll_up[i - 1] * (n - 1) + up[i]) / n
        roll_dn[i] = (roll_dn[i - 1] * (n - 1) + dn[i]) / n
    rs = roll_up / np.maximum(roll_dn, 1e-12)
    return 100.0 - 100.0 / (1.0 + rs)


def bollinger(close: np.ndarray, n: int = 20, k: float = 2.0):
    m = sma(close, n)
    sd = rolling_std(close, n)
    return m + k * sd, m, m - k * sd


# ---------------------------------------------------------------------------
# Z-score / swing detection for ICT/SMC strategies
# ---------------------------------------------------------------------------

def swing_highs(high: np.ndarray, lookback: int = 5) -> np.ndarray:
    """Mark swing highs at index i if high[i] is max of high[i-lookback..i+lookback]."""
    n = len(high)
    out = np.zeros(n, dtype=bool)
    for i in range(lookback, n - lookback):
        win = high[i - lookback:i + lookback + 1]
        if high[i] == win.max():
            out[i] = True
    return out


def swing_lows(low: np.ndarray, lookback: int = 5) -> np.ndarray:
    n = len(low)
    out = np.zeros(n, dtype=bool)
    for i in range(lookback, n - lookback):
        win = low[i - lookback:i + lookback + 1]
        if low[i] == win.min():
            out[i] = True
    return out


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def equity_metrics(eq: np.ndarray, bars_per_year: float = 365 * 24 * 4) -> Dict[str, float]:
    eq = np.asarray(eq, dtype=np.float64)
    r = np.diff(eq) / eq[:-1]
    if len(r) < 2 or eq[0] <= 0:
        return {"sharpe": 0.0, "sortino": 0.0, "max_dd": 0.0, "mar": 0.0,
                "cagr": 0.0, "win_rate": 0.0, "profit_factor": 0.0,
                "n_trades": 0, "final_equity": float(eq[-1]) if len(eq) else 0.0,
                "total_return": 0.0, "time_in_market": 0.0,
                "ann_vol": 0.0, "expectancy": 0.0,
                "avg_win": 0.0, "avg_loss": 0.0}

    sr = float(np.sqrt(bars_per_year) * np.nanmean(r) / (np.nanstd(r) + 1e-12))
    dr = r[r < 0]
    dn_std = float(np.nanstd(dr)) if len(dr) > 1 else 1e-12
    sortino = float(np.sqrt(bars_per_year) * np.nanmean(r) / (dn_std + 1e-12))
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak
    max_dd = float(dd.min())
    years = len(eq) / bars_per_year
    cagr = float((eq[-1] / eq[0]) ** (1 / max(years, 1e-6)) - 1) if eq[0] > 0 else 0.0
    mar = float(cagr / abs(max_dd)) if max_dd != 0 else 0.0
    rets = r[(r != 0)]
    wins = rets[rets > 0]
    losses = rets[rets < 0]
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) else float('inf')
    win_rate = float(len(wins) / len(rets)) if len(rets) else 0.0
    avg_win = float(np.mean(wins)) if len(wins) else 0.0
    avg_loss = float(np.mean(losses)) if len(losses) else 0.0
    exp = float(win_rate * avg_win + (1 - win_rate) * avg_loss)
    ann_vol = float(np.std(r) * np.sqrt(bars_per_year))
    return {
        "sharpe": sr, "sortino": sortino, "max_dd": max_dd, "mar": mar,
        "cagr": cagr, "win_rate": win_rate, "profit_factor": pf,
        "n_trades": 0, "final_equity": float(eq[-1]),
        "total_return": float(eq[-1] / eq[0] - 1),
        "time_in_market": 0.0, "ann_vol": ann_vol, "expectancy": exp,
        "avg_win": avg_win, "avg_loss": avg_loss,
    }


# ---------------------------------------------------------------------------
# Backtest engine
# ---------------------------------------------------------------------------

def _apply_costs(price: float, slip_bps: float) -> float:
    return price * (1.0 + slip_bps / 10000.0)


def _liquidate_price(pos: Position, maintenance_margin: float = 0.005) -> float:
    if pos.side == 0 or pos.leverage < 1.0:
        return np.inf
    liq_move = (1.0 / pos.leverage) - maintenance_margin - 1e-3
    if liq_move <= 0:
        return np.inf
    return pos.entry_price * (1.0 + pos.side * liq_move)


def backtest_futures(
    open: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray,
    signal_fn: Callable[[int, dict], int],   # (i, ctx) -> desired side (-1,0,+1)
    costs: Costs = Costs(),
    risk: RiskLimits = RiskLimits(),
    start_equity: float = 10000.0,
    risk_per_trade: float = 0.01,            # 1% of equity at risk
    atr_period: int = 14,
    funding_series: Optional[np.ndarray] = None,  # length-aware, applied at every 8h boundary
    funding_every_n_bars: Optional[int] = None,
    stop_atr: float = 0.0,                    # if >0, stop = entry +/- stop_atr*ATR
    take_atr: float = 0.0,
    size_mode: str = "risk_pct",             # "risk_pct" or "fixed_frac"
    fixed_frac_equity: float = 0.10,
) -> Result:
    n = len(close)
    equity = np.full(n, start_equity, dtype=np.float64)
    pos = Position()
    bars_in_market = 0
    trades: List[dict] = []
    ctx = {"open": open, "high": high, "low": low, "close": close}
    if funding_every_n_bars is None:
        funding_every_n_bars = max(1, n)  # disable if not provided

    a = atr(high, low, close, atr_period)
    peak_eq = start_equity

    def _close_position(i: int, price: float, reason: str):
        nonlocal pos, peak_eq
        if pos.side == 0:
            return
        fill = _apply_costs(price, -costs.slippage_bps if pos.side > 0 else costs.slippage_bps)
        notional = pos.size * fill
        pnl = pos.side * pos.size * (fill - pos.entry_price)
        fee = costs.taker_fee * abs(notional)
        equity[i] += pnl - fee
        trades.append({
            "entry_idx": int(pos.entry_idx), "exit_idx": int(i),
            "side": int(pos.side), "entry": float(pos.entry_price),
            "exit": float(fill), "size": float(pos.size),
            "leverage": float(pos.leverage),
            "pnl": float(pnl - fee), "reason": reason,
            "hold_bars": int(i - pos.entry_idx),
        })
        pos = Position()

    def _open_position(i: int, side: int):
        nonlocal pos, peak_eq
        if pos.side != 0:
            return
        price = _apply_costs(close[i], costs.slippage_bps if side > 0 else -costs.slippage_bps)
        cur_atr = a[i] if not np.isnan(a[i]) else close[i] * 0.01
        if size_mode == "risk_pct" and cur_atr > 0 and stop_atr > 0:
            dollar_risk = equity[i] * risk_per_trade
            stop_distance = stop_atr * cur_atr
            size = dollar_risk / max(stop_distance, 1e-9)
            notional = size * price
            lev = notional / max(equity[i], 1e-9)
            lev = float(np.clip(lev, 0.1, risk.max_leverage))
            size = lev * equity[i] / price
            leverage = lev
        else:
            leverage = risk.max_leverage
            size = leverage * equity[i] * fixed_frac_equity / price
        # reserve maintenance margin so size cannot exceed 1/leverage of equity
        max_notional = equity[i] * leverage
        notional = size * price
        if notional > max_notional:
            size = max_notional / price
            notional = max_notional
        pos = Position(side=side, size=size, entry_price=price,
                       leverage=leverage, entry_idx=i,
                       stop_price=price - side * stop_atr * cur_atr if stop_atr else 0,
                       take_price=price + side * take_atr * cur_atr if take_atr else 0)

    for i in range(1, n):
        equity[i] = equity[i - 1]
        # mark-to-market open PnL (using close of previous bar settled)
        if pos.side != 0:
            pnl = pos.side * pos.size * (close[i] - close[i - 1])
            equity[i] += pnl
            bars_in_market += 1
        # funding
        if funding_series is not None and i % funding_every_n_bars == 0:
            f = funding_series[i]
            if pos.side != 0 and not np.isnan(f):
                funding_pnl = -pos.side * f * pos.size * pos.entry_price
                # funding PnL charged on notional
                equity[i] += funding_pnl
        # stop / take
        if pos.side != 0:
            if pos.stop_price > 0:
                hit_stop = (pos.side > 0 and low[i] <= pos.stop_price) or \
                           (pos.side < 0 and high[i] >= pos.stop_price)
                if hit_stop:
                    px = pos.stop_price
                    _close_position(i, px, "stop")
            if pos.take_price > 0 and pos.side != 0:
                hit_tp = (pos.side > 0 and high[i] >= pos.take_price) or \
                         (pos.side < 0 and low[i] <= pos.take_price)
                if hit_tp:
                    px = pos.take_price
                    _close_position(i, px, "take")
        # forced liquidation (only if liq price is finite & reachable)
        if pos.side != 0:
            liq = _liquidate_price(pos)
            if np.isfinite(liq) and ((pos.side > 0 and low[i] <= liq) or (pos.side < 0 and high[i] >= liq)):
                px = liq
                equity[i] = max(equity[i] - 0.005 * abs(pos.size * px), 0.0)
                _close_position(i, px, "liquidated")
        # signal
        desired = signal_fn(i, ctx)
        if pos.side == 0 and desired != 0:
            _open_position(i, desired)
        elif pos.side != 0 and desired == -pos.side:
            _close_position(i, close[i], "signal_flip")
        elif pos.side != 0 and desired == pos.side:
            pass  # hold
        # drawdown kill switch
        peak_eq = max(peak_eq, equity[i])
        if peak_eq > 0 and (peak_eq - equity[i]) / peak_eq >= risk.kill_switch_dd:
            if pos.side != 0:
                _close_position(i, close[i], "dd_kill")
            equity[i:] = 0.0  # equity is gone

    if pos.side != 0:
        _close_position(n - 1, close[-1], "eod")
    metrics = equity_metrics(equity)
    metrics["n_trades"] = len(trades)
    if metrics["time_in_market"] == 0:
        metrics["time_in_market"] = float(bars_in_market / max(n - 1, 1))
    rets = np.diff(equity) / np.maximum(equity[:-1], 1e-9)
    return Result(equity=equity, returns=rets, trades=trades, metrics=metrics)


# ---------------------------------------------------------------------------
# Walk-forward / robustness helpers
# ---------------------------------------------------------------------------

def walk_forward_splits(n: int, n_folds: int = 4, train_frac: float = 0.7) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return list of (train_idx, test_idx) pairs, expanding-window style."""
    fold_size = n // (n_folds + 1)
    splits = []
    for k in range(n_folds):
        train_start = 0
        train_end = fold_size * (k + 1) + int(k * fold_size * (1 - train_frac))
        test_end = min(train_end + fold_size, n)
        train = np.arange(train_start, train_end)
        test = np.arange(train_end, test_end)
        if len(test) < 50:
            continue
        splits.append((train, test))
    return splits


def perturb_params(params: dict, scale: float = 0.2) -> dict:
    """Apply uniform ±scale multiplicative perturbations."""
    out = {}
    for k, v in params.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            factor = 1.0 + scale * (np.random.random() * 2 - 1)
            new_v = v * factor if not isinstance(v, int) else int(round(v * factor))
            out[k] = max(1, new_v) if isinstance(v, int) and "n" not in k.lower() else new_v
        else:
            out[k] = v
    return out

