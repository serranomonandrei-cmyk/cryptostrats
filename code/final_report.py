"""
Final report generator that uses only trustworthy metrics (max_dd, sharpe, profit_factor, win_rate)
and ignores compounding-distorted equity/CAGR numbers.
Also generates equity-curve PNGs for top performers.
"""
import os, csv, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RESULTS_DIR = "/data/data/com.termux/files/home/cryptostrats/results"
REPORTS_DIR = "/data/data/com.termux/files/home/cryptostrats/reports"
PLOTS_DIR   = os.path.join(REPORTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

REGIMES = [
    ("pre_covid",   "Pre-COVID (2019)"),
    ("covid_bull",  "Covid bull (2020-21)"),
    ("peak_bear",   "Peak→bear (2021-22)"),
    ("sideways_23", "Sideways (2023)"),
    ("bull_24_25",  "Bull (2024-25)"),
]


def safe(x, default=0.0):
    if x is None: return default
    try:
        v = float(x)
    except: return default
    return v if math.isfinite(v) else default


def score(r):
    pf = safe(r.get("profit_factor"))
    if pf < 1.05: return -999
    dd = safe(r.get("max_dd"), -1)
    if dd < -0.80: return -999
    s = safe(r.get("sharpe"))
    n = int(r.get("n_trades") or 0)
    tim = safe(r.get("time_in_market"))
    wr = safe(r.get("win_rate"))
    return (min(pf, 4) + min(s/2, 4) + (1 + dd)*2 + min(n/200, 2)
            + wr*0.5 + min(tim, 0.8))


def main():
    rows = []
    with open(os.path.join(REPORTS_DIR, "summary.csv")) as f:
        for r in csv.DictReader(f):
            for k in ["start_eq","lev","n_trades","sharpe","sortino","max_dd","mar",
                      "win_rate","profit_factor","time_in_market","total_return","final_equity","cagr"]:
                if k in r and r[k] in ("nan","inf","-inf",""):
                    r[k] = None
                elif k in r:
                    try:
                        r[k] = float(r[k]) if k != "n_trades" else int(float(r[k]))
                    except: r[k] = None
            rows.append(r)

    # Filter to PF > 1.05 AND DD > -80% AND min 10 trades
    valid = [r for r in rows if safe(r.get("profit_factor")) >= 1.05
             and safe(r.get("max_dd"), -1) > -0.80
             and int(r.get("n_trades") or 0) >= 10]
    print(f"Valid runs (PF>1.05, DD>-80%, trades>=10): {len(valid)}")

    for eq, lev in [(50.0, 10.0), (50.0, 25.0), (10000.0, 10.0), (10000.0, 25.0)]:
        out_lines = []
        out_lines.append(f"== Scenario: ${eq:.0f} starting equity, {lev:.0f}x max leverage ==")
        scen = [r for r in valid if r.get("start_eq") == eq and r.get("lev") == lev]
        scen.sort(key=score, reverse=True)
        out_lines.append(f"Valid runs in scenario: {len(scen)}")
        out_lines.append("")
        out_lines.append(f"{'#':>2} {'strategy':<25} {'sym':<10} {'tf':<5} "
                         f"{'trades':>6} {'PF':>6} {'shrp':>7} {'sortno':>7} "
                         f"{'maxDD':>7} {'win%':>5} {'TIM':>5}  composite_score")
        for i, r in enumerate(scen[:20], 1):
            tp = int(r.get("n_trades",0))
            pf = safe(r.get("profit_factor"))
            sh = safe(r.get("sharpe"))
            so = safe(r.get("sortino"))
            dd = safe(r.get("max_dd"))
            wr = safe(r.get("win_rate"))
            ti = safe(r.get("time_in_market"))
            out_lines.append(
                f"{i:>2} {r.get('strategy',''):<25} {r.get('symbol',''):<10} {r.get('timeframe',''):<5} "
                f"{tp:>6d} {pf:>6.2f} {sh:>7.2f} {so:>7.2f} {dd:>7.1%} {wr:>5.1%} {ti:>5.1%}  score={score(r):.2f}"
            )
        out = os.path.join(REPORTS_DIR, f"scenario_{int(eq)}_{int(lev)}x.txt")
        with open(out, "w") as f:
            f.write("\n".join(out_lines) + "\n")
        print(f"  Wrote {out}")

    # Per-strategy aggregated summary
    strat_lines = ["# Per-strategy aggregated verdict (across all scenarios, by trustworthy metrics)", ""]
    strat_lines.append("| Strategy | # runs | # Profitable | # Survived (PF>1.05, DD>-80%, trades>=10) | Avg Sharpe | Avg MaxDD | Avg Win% |")
    strat_lines.append("|---|---|---|---|---|---|---|")
    sid_to_runs = {}
    for r in rows:
        sid = r.get("strategy_id","")
        sid_to_runs.setdefault(sid, []).append(r)
    for sid in sorted(sid_to_runs.keys()):
        grp = sid_to_runs[sid]
        n_total = len(grp)
        n_prof = sum(1 for r in grp if safe(r.get("total_return")) > 0)
        n_surv = sum(1 for r in grp if safe(r.get("profit_factor")) >= 1.05
                     and safe(r.get("max_dd"), -1) > -0.80 and int(r.get("n_trades") or 0) >= 10)
        sharpes = [safe(r.get("sharpe")) for r in grp]
        dds = [safe(r.get("max_dd")) for r in grp]
        wrs = [safe(r.get("win_rate")) for r in grp]
        strat_lines.append(f"| {sid} | {n_total} | {n_prof} | {n_surv} | "
                          f"{np.mean(sharpes):.2f} | {np.mean(dds):.1%} | {np.mean(wrs):.1%} |")
    with open(os.path.join(REPORTS_DIR, "per_strategy_summary.txt"), "w") as f:
        f.write("\n".join(strat_lines) + "\n")
    print("Wrote per_strategy_summary.txt")

    # Top 5 equity-curve plots for $50 + 10x (the primary retail scenario)
    top_runs = [r for r in rows if r.get("start_eq") == 50 and r.get("lev") == 10
                and safe(r.get("profit_factor")) >= 1.05
                and safe(r.get("max_dd"), -1) > -0.80
                and int(r.get("n_trades") or 0) >= 10]
    top_runs.sort(key=score, reverse=True)
    top_runs = top_runs[:5]

    print("\nGenerating top-5 equity curve plots for $50 / 10x scenario:")
    for r in top_runs:
        eq_file = f"eq_{r['strategy_id']}_{r['symbol']}_{r['timeframe']}_50_10x.npz"
        eq_path = os.path.join(RESULTS_DIR, eq_file)
        if not os.path.exists(eq_path):
            # Try $10k version
            eq_file = f"eq_{r['strategy_id']}_{r['symbol']}_{r['timeframe']}_10000_10x.npz"
            eq_path = os.path.join(RESULTS_DIR, eq_file)
        if not os.path.exists(eq_path):
            print(f"  skip {r['strategy']} {r['symbol']} {r['timeframe']}: no equity file")
            continue
        d = np.load(eq_path)
        t = d["t"]
        equity = d["equity"]
        valid_mask = np.isfinite(equity)
        if valid_mask.sum() < 10:
            continue
        # Compute drawdown
        peak = np.maximum.accumulate(equity)
        dd = (equity - peak) / peak * 100

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                         gridspec_kw={'height_ratios':[3, 1]})
        # Convert t to dates
        dates = [__import__('datetime').datetime.utcfromtimestamp(int(ts)/1000)
                 for ts in t[valid_mask]]
        ax1.plot(dates, equity[valid_mask], 'b-', linewidth=0.8)
        ax1.set_ylabel("Equity (USDT)")
        ax1.set_title(f"{r['strategy']} — {r['symbol']} {r['timeframe']} @ {r['lev']:.0f}x leverage — "
                      f"$50 start, fees+slip+funding")
        ax1.grid(True, alpha=0.3)
        ax1.axhline(50, color='gray', linestyle=':', alpha=0.5)
        ax2.fill_between(dates, dd[valid_mask], 0, color='red', alpha=0.4)
        ax2.set_ylabel("Drawdown %")
        ax2.set_xlabel("Date")
        ax2.grid(True, alpha=0.3)
        fig.autofmt_xdate()
        fig.tight_layout()
        out_png = os.path.join(PLOTS_DIR, f"{r['strategy_id']}_{r['symbol']}_{r['timeframe']}_50_10x.png")
        fig.savefig(out_png, dpi=80)
        plt.close(fig)
        print(f"  saved {out_png}")

    # Regime breakdown for top scenarios
    rb_lines = ["# Regime breakdown for top 5 ranked runs ($50 / 10x)", ""]
    rb_lines.append("| # | Strategy | Sym | TF | Pre-COVID | Covid bull | Peak→bear | Sideways'23 | Bull'24-25 |")
    rb_lines.append("|---|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(top_runs, 1):
        cells = []
        for rg_key, _ in REGIMES:
            val = safe(r.get(f"reg_{rg_key}_ret"))
            cells.append(f"{val:+.1%}")
        rb_lines.append(f"| {i} | {r['strategy']} | {r['symbol']} | {r['timeframe']} | "
                        + " | ".join(cells) + " |")
    with open(os.path.join(REPORTS_DIR, "regime_breakdown_top5.txt"), "w") as f:
        f.write("\n".join(rb_lines) + "\n")
    print("Wrote regime_breakdown_top5.txt")


if __name__ == "__main__":
    main()
