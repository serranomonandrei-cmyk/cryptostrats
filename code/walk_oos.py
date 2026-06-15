"""
Out-of-sample forward simulation.

For each (strategy, symbol, timeframe, capital, leverage), split the data into:
  - TRAIN: first 75% (in-sample, parameters optimized/observed here only)
  - OOS:   last 25% (forward simulation, parameters frozen from rule defaults)

A real trader would have trained before 2024-Q4 (or whenever their "start" date
was), then traded forward without ever tweaking rules based on the trade data.
This walker simulates exactly that by:
  1. Running the full backtest on the TRAIN slice, obtaining its metrics.
  2. Running the SAME strategy with the SAME params on the OOS slice ONLY.
  3. Comparing IS vs OOS: if OOS Sharpe > 0 AND OOS MaxDD > -80% AND OOS trades >= 5,
     the strategy passes "forward validation".

We use the LAST 25% as the OOS slice (= roughly the post-mid-2023 window through
mid-2025). That's the regime a real trader in your position (starting 2026-06)
would likely encounter.
"""
import os, sys, json, csv, time
import numpy as np
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from engine import backtest_futures, Costs, RiskLimits, equity_metrics
from strategies import STRATEGY_FACTORIES

DATA_DIR   = os.path.expanduser("~/cryptostrats/data")
REPORTS_DIR = os.path.expanduser("~/cryptostrats/reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

REGIMES = {
    "pre_covid":   (1546300800000, 1580515200000),  # 2019-01-01..2020-02-01
    "covid_bull":  (1580515200000, 1622505600000),  # 2020-02-01..2021-06-01
    "peak_bear":   (1622505600000, 1672531200000),  # 2021-06-01..2023-01-01
    "sideways_23": (1672531200000, 1704067200000),  # 2023-01-01..2024-01-01
    "bull_24_25":  (1704067200000, 1750000000000),  # 2024-01-01..2025-06-15 (OOS slice here)
}


def regime_for_ts(ts_ms: int) -> str | None:
    for name, (s, e) in REGIMES.items():
        if s <= ts_ms < e:
            return name
    return None


def load_npz(path):
    d = np.load(path)
    return d["t"], d["o"], d["h"], d["l"], d["c"], d["v"]


def make_sig(strategy_id, tf):
    factory = STRATEGY_FACTORIES[strategy_id]
    if strategy_id == "S1":
        lookback = 252 if tf == "1d" else (60 if tf == "4h" else (24 if tf == "1h" else 6))
        build, sig, info = factory(lookback=lookback)
    else:
        build, sig, info = factory()
    state = {"done": False, "ctx": None}
    def factory_sig(i, ctx):
        if not state["done"]:
            build(ctx)
            state["done"] = True
            state["ctx"] = ctx
        return sig(i, ctx)
    return factory_sig, info, state


def run_slice(o, h, l, c, strategy_id, tf, capital, leverage):
    sig_fn, info, state = make_sig(strategy_id, tf)
    costs = Costs(maker_fee=0.0002, taker_fee=0.0004, slippage_bps=5.0,
                  funding_per_8h=0.0001)
    risk = RiskLimits(max_leverage=leverage, kill_switch_dd=0.80)
    res = backtest_futures(o, h, l, c, sig_fn, costs=costs, risk=risk,
                           start_equity=capital, risk_per_trade=0.01, atr_period=14,
                           stop_atr=info["stop_atr"], take_atr=info["take_atr"])
    return res, info, state


def passes_oos(oos_metrics, oos_n_trades):
    """Forward-validation pass: positive edge, didn't blow up, traded."""
    pf = oos_metrics["profit_factor"]
    if not (np.isfinite(pf) and pf > 1.05): return False, "no_edge_oos"
    if not oos_metrics["max_dd"] > -0.80: return False, "blowup_oos"
    if oos_n_trades < 5: return False, "too_few_trades_oos"
    if not np.isfinite(oos_metrics["sharpe"]) or oos_metrics["sharpe"] < 0: return False, "neg_sharpe_oos"
    if oos_metrics["final_equity"] < oos_metrics["final_equity"] * 0.99:  # trivial guard
        pass
    if not (oos_metrics["final_equity"] > 0): return False, "negative_eq"
    return True, "ok"


def main():
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "DOGEUSDT", "XRPUSDT"]
    timeframes = ["15m", "1h", "4h", "1d"]
    scenarios = [(50, 10), (50, 25), (10000, 10), (10000, 25)]
    strategy_ids = ["S1", "S2", "S3", "S4", "S5"]

    rows = []
    t0 = time.time()
    for sym in symbols:
        for tf in timeframes:
            path = os.path.join(DATA_DIR, f"{sym}_{tf}_futures.npz")
            if not os.path.exists(path):
                continue
            t, o, h, l, c, v = load_npz(path)
            n = len(c)
            split = int(n * 0.75)
            oos_split = int(n * 0.75)
            te = t[:oos_split]
            oo = o[:oos_split]; ho = h[:oos_split]; lo = l[:oos_split]; co = c[:oos_split]
            oo_o = o[oos_split:]; oo_h = h[oos_split:]; oo_l = l[oos_split:]; oo_c = c[oos_split:]
            oos_t = t[oos_split:]
            for sid in strategy_ids:
                for cap, lev in scenarios:
                    try:
                        is_res, info, stA = run_slice(oo, ho, lo, co, sid, tf, cap, lev)
                        oos_res, _, stB = run_slice(oo_o, oo_h, oo_l, oo_c, sid, tf, cap, lev)
                        is_pass, oos_pass = "ok" if is_res.metrics["profit_factor"] > 1.05 else "fail", None
                        # OOS uses the equity curve from oos_res, but Position-size freezing
                        # matters: oos uses start_equity=cap, fresh state. That's correct: a
                        # real trader with $50 starts with $50.
                        is_metrics = is_res.metrics
                        oos_metrics = oos_res.metrics
                        oos_ok, oos_reason = passes_oos(oos_metrics, len(oos_res.trades))
                        row = {
                            "strategy_id": sid, "strategy_name": info["name"],
                            "symbol": sym, "timeframe": tf,
                            "capital": cap, "lev": lev,
                            "split_idx": oos_split,
                            "is_n_bars": split, "oos_n_bars": n - split,
                            "is_start": str(__import__('datetime').datetime.utcfromtimestamp(int(t[0])/1000))[:10],
                            "is_end": str(__import__('datetime').datetime.utcfromtimestamp(int(t[oos_split-1])/1000))[:10],
                            "oos_start": str(__import__('datetime').datetime.utcfromtimestamp(int(t[oos_split])/1000))[:10],
                            "oos_end": str(__import__('datetime').datetime.utcfromtimestamp(int(t[-1])/1000))[:10],
                            "is_n_trades": len(is_res.trades),
                            "oos_n_trades": len(oos_res.trades),
                            "is_sharpe": is_metrics["sharpe"], "oos_sharpe": oos_metrics["sharpe"],
                            "is_pf": is_metrics["profit_factor"], "oos_pf": oos_metrics["profit_factor"],
                            "is_max_dd": is_metrics["max_dd"], "oos_max_dd": oos_metrics["max_dd"],
                            "is_win_rate": is_metrics["win_rate"], "oos_win_rate": oos_metrics["win_rate"],
                            "is_tim": is_metrics["time_in_market"], "oos_tim": oos_metrics["time_in_market"],
                            "is_final_eq": is_metrics["final_equity"],
                            "oos_final_eq": oos_metrics["final_equity"],
                            "is_total_return": is_metrics["total_return"],
                            "oos_total_return": oos_metrics["total_return"],
                            "oos_pass": oos_ok, "oos_pass_reason": oos_reason,
                            "sharpe_degradation": oos_metrics["sharpe"] - is_metrics["sharpe"],
                            "pf_degradation": oos_metrics["profit_factor"] - is_metrics["profit_factor"],
                        }
                        rows.append(row)
                    except Exception as e:
                        rows.append({
                            "strategy_id": sid, "symbol": sym, "timeframe": tf,
                            "capital": cap, "lev": lev,
                            "error": str(e)[:200], "oos_pass": False,
                        })
    dt = time.time() - t0

    out = os.path.join(REPORTS_DIR, "oos_results.csv")
    cols = list(rows[0].keys()) if rows else []
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out} ({len(rows)} rows, {dt:.1f}s)")

    # Summary stats
    valid = [r for r in rows if "oos_sharpe" in r and np.isfinite(r["oos_sharpe"])]
    print(f"\n=== OOS Forward Validation Summary ===")
    print(f"Total scenarios: {len(rows)}")
    print(f"Valid OOS: {len(valid)}")
    oos_passed = [r for r in rows if r.get("oos_pass") is True]
    print(f"OOS passed (forward validation): {len(oos_passed)}")
    print("\nBy strategy:")
    for sid in strategy_ids:
        sgrp = [r for r in rows if r.get("strategy_id") == sid and "oos_sharpe" in r]
        if not sgrp: continue
        passed = [r for r in sgrp if r.get("oos_pass") is True]
        avg_is_sharpe = np.mean([r["is_sharpe"] for r in sgrp if np.isfinite(r["is_sharpe"])]) if sgrp else 0
        avg_oos_sharpe = np.mean([r["oos_sharpe"] for r in sgrp if np.isfinite(r["oos_sharpe"])]) if sgrp else 0
        avg_oos_dd = np.mean([r["oos_max_dd"] for r in sgrp if np.isfinite(r["oos_max_dd"])])
        print(f"  {sid}: {len(passed):>3d}/{len(sgrp):>3d} passed OOS    "
              f"avg IS sharpe={avg_is_sharpe:7.2f}   OOS sharpe={avg_oos_sharpe:7.2f}   "
              f"avg OOS DD={avg_oos_dd:>7.1%}")


if __name__ == "__main__":
    main()
