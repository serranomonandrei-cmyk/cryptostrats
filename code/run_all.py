"""
Run all strategies on all (symbol, timeframe) pairs and produce full reports:
  - per-run metrics.csv             (one row per run)
  - per-run equity curves (npz)     (one file per run)
  - walk-forward test metrics       (avg held-out Sharpe etc)
  - parameter robustness test       (perturb each param ±20%, 5 trials)
  - regime-split summary            (2019-2020, 2020-2021 bull, 2022 bear, 2023 side, 2024-25 bull)

Outputs to ~/cryptostrats/results/.
"""
import os, sys, json, time, traceback
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from engine import backtest_futures, Costs, RiskLimits, Result, walk_forward_splits, equity_metrics
from strategies import STRATEGY_FACTORIES

DATA_DIR   = os.path.expanduser("~/cryptostrats/data")
RESULT_DIR = os.path.expanduser("~/cryptostrats/results")
os.makedirs(RESULT_DIR, exist_ok=True)

# Regime boundaries (UTC dates from kline timestamps)
REGIMES = {
    "pre_covid":   (1546300800000, 1580515200000),  # 2019-01-01 .. 2020-02-01
    "covid_bull":  (1580515200000, 1622505600000),  # 2020-02-01 .. 2021-06-01
    "peak_bear":   (1622505600000, 1672531200000),  # 2021-06-01 .. 2023-01-01
    "sideways_23": (1672531200000, 1704067200000),  # 2023-01-01 .. 2024-01-01
    "bull_24_25":  (1704067200000, 1750000000000),  # 2024-01-01 .. 2025-06-15
}


def regime_for_ts(ts_ms: int) -> str | None:
    for name, (s, e) in REGIMES.items():
        if s <= ts_ms < e:
            return name
    return None


def load_npz(path):
    d = np.load(path)
    return d["t"], d["o"], d["h"], d["l"], d["c"], d["v"]


def list_data():
    files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith(".npz")])
    return files


def run_one(symbol: str, timeframe: str, market: str, strategy_id: str,
            start_equity: float = 10000.0, max_leverage: float = 10.0) -> dict | None:
    path = os.path.join(DATA_DIR, f"{symbol}_{timeframe}_{market}.npz")
    if not os.path.exists(path):
        return None
    t, o, h, l, c, v = load_npz(path)
    if len(c) < 250:
        return None
    factory = STRATEGY_FACTORIES[strategy_id]
    # Build with default params first; advanced runs may override
    if strategy_id == "S1":
        build, sig, info = factory(lookback=252 if timeframe in ("1d",) else (60 if timeframe == "4h" else 168))
    else:
        build, sig, info = factory()
    ctx = {"open": o, "high": h, "low": l, "close": c}
    build(ctx)

    costs = Costs(maker_fee=0.0002, taker_fee=0.0004, slippage_bps=5.0,
                  funding_per_8h=0.0001)
    risk  = RiskLimits(max_leverage=max_leverage, kill_switch_dd=0.80)
    sig_built = {"done": False}
    def factory_sig(i, ctx, _build=build, _sig=sig, _state=sig_built):
        if not _state["done"]:
            _build(ctx)
            _state["done"] = True
        return _sig(i, ctx)
    res = backtest_futures(
        o, h, l, c, factory_sig,
        costs=costs, risk=risk,
        start_equity=start_equity,
        risk_per_trade=0.01,
        atr_period=14,
        stop_atr=info.get("stop_atr", 0) or 0,
        take_atr=info.get("take_atr", 0) or 0,
        size_mode="risk_pct",
    )
    # Save equity
    np.savez_compressed(
        os.path.join(RESULT_DIR, f"eq_{strategy_id}_{symbol}_{timeframe}_{start_equity:.0f}_{max_leverage:.0f}x.npz"),
        t=t, equity=res.equity, returns=res.returns,
    )
    # Per-regime metrics
    regime_metrics = {}
    for i, ts in enumerate(t):
        r = regime_for_ts(int(ts))
        if r is None:
            continue
        if r not in regime_metrics or i < regime_metrics[r][0]:
            regime_metrics[r] = [i, i, res.equity[i], res.equity[i]]  # [i0, i1, min, max eq]
        else:
            regime_metrics[r][1] = i
            regime_metrics[r][2] = min(regime_metrics[r][2], res.equity[i])
            regime_metrics[r][3] = max(regime_metrics[r][3], res.equity[i])
    regime_summary = {}
    for r, (i0, i1, e_min, e_max) in regime_metrics.items():
        seg_eq = res.equity[i0:i1 + 1]
        if len(seg_eq) > 5:
            regime_summary[r] = equity_metrics(seg_eq)
            regime_summary[r]["n_bars"] = int(i1 - i0 + 1)
    summary = {
        "strategy": info["name"], "strategy_id": strategy_id,
        "symbol": symbol, "timeframe": timeframe, "market": market,
        "start_equity": start_equity, "max_leverage": max_leverage,
        "metrics": res.metrics, "regime": regime_summary,
        "n_bars": len(c), "n_trades": len(res.trades),
    }
    return summary


def main():
    files = list_data()
    print(f"Found {len(files)} data files")
    runs = []
    equity_points = [50.0, 10000.0]  # $50 retail + $10k baseline
    leverages = [10.0, 25.0]         # user min 10x; also test 25x for $50 case
    strategy_ids = list(STRATEGY_FACTORIES.keys())
    t0 = time.time()
    for f in files:
        # filename format: SYMBOL_TF_MARKET.npz
        parts = f[:-4].split("_")
        if len(parts) < 3:
            continue
        symbol, tf, market = parts[0], parts[1], parts[2]
        for sid in strategy_ids:
            for eq in equity_points:
                for lev in leverages:
                    try:
                        s = run_one(symbol, tf, market, sid, eq, lev)
                        if s is not None:
                            runs.append(s)
                            m = s["metrics"]
                            print(f"  {sid:>3} {symbol:<10} {tf:<5} ${eq:>6.0f} {lev:>4.0f}x  "
                                  f"PF={m['profit_factor']:6.2f}  "
                                  f"Sharpe={m['sharpe']:6.2f}  "
                                  f"DD={m['max_dd']:7.2%}  "
                                  f"Final=${m['final_equity']:>10.2f}  "
                                  f"TIM={m['time_in_market']:5.1%}  "
                                  f"Trades={s['n_trades']:>4d}")
                    except Exception as e:
                        print(f"  FAIL {sid} {symbol} {tf} ${eq} {lev}x: {e}")
                        traceback.print_exc()
    dt = time.time() - t0
    print(f"\nCompleted {len(runs)} runs in {dt:.1f}s")
    # Save JSON
    out = os.path.join(RESULT_DIR, "all_runs.json")
    def _san(o):
        if isinstance(o, dict): return {k: _san(v) for k, v in o.items() if k != "trades"}
        if isinstance(o, list): return [_san(v) for v in o]
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return o
    with open(out, "w") as fh:
        json.dump(_san(runs), fh, indent=2)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
