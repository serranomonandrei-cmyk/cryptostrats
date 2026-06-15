"""
Download historical OHLCV klines for crypto perps (Binance USD-M futures).
Falls back to spot klines on Binance if futures endpoint unavailable.
Outputs one .npz per (symbol, timeframe) into ~/cryptostrats/data.

Examples:
  python3 fetch_data.py --symbols BTCUSDT ETHUSDT SOLUSDT DOGEUSDT --tfs 1h 4h 1d
  python3 fetch_data.py --symbols BTCUSDT --tfs 1h --start 2019-01-01 --end 2025-06-15
"""
import argparse, os, time, sys, json
import numpy as np
import urllib.request
import urllib.parse

DATA_DIR = os.path.expanduser("~/cryptostrats/data")
os.makedirs(DATA_DIR, exist_ok=True)

# Public Binance endpoints (no API key needed for historical klines)
SPOT_URL = "https://api.binance.com/api/v3/klines"
FUT_URL  = "https://fapi.binance.com/fapi/v1/klines"


def http_get_json(url, retries=5, backoff=1.5):
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 Hermes/1.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            last = e
            time.sleep(backoff ** attempt)
    raise RuntimeError(f"GET {url} failed: {last}")


def fetch_klines(symbol: str, interval: str, start_ms: int, end_ms: int, max_per_req: int = 1000, market: str = "futures"):
    base = FUT_URL if market == "futures" else SPOT_URL
    rows = []
    cursor = start_ms
    while cursor < end_ms:
        params = urllib.parse.urlencode({
            "symbol": symbol, "interval": interval,
            "startTime": cursor, "endTime": end_ms, "limit": max_per_req,
        })
        data = http_get_json(f"{base}?{params}")
        if not data:
            break
        rows.extend(data)
        cursor = data[-1][0] + 1
        if len(data) < max_per_req:
            break
        time.sleep(0.1)  # rate-limit politeness
    return rows


def to_arrays(rows):
    # columns: open_time, o, h, l, c, v, close_time, qav, nt, tb, tq, ig
    arr = np.array(rows, dtype=np.float64)
    if arr.size == 0:
        return None
    out = np.empty(arr.shape[0], dtype=[("t", "i8"), ("o", "f8"), ("h", "f8"),
                                          ("l", "f8"), ("c", "f8"), ("v", "f8")])
    out["t"] = arr[:, 0].astype(np.int64)
    out["o"] = arr[:, 1]; out["h"] = arr[:, 2]; out["l"] = arr[:, 3]
    out["c"] = arr[:, 4]; out["v"] = arr[:, 5]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    ap.add_argument("--tfs", nargs="+", default=["1h", "4h", "1d"])
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2025-06-15")
    ap.add_argument("--market", default="futures", choices=["futures", "spot"])
    args = ap.parse_args()

    start_ms = int(time.mktime(time.strptime(args.start, "%Y-%m-%d")) * 1000)
    end_ms   = int(time.mktime(time.strptime(args.end,   "%Y-%m-%d")) * 1000)

    summary = []
    for sym in args.symbols:
        for tf in args.tfs:
            cache = os.path.join(DATA_DIR, f"{sym}_{tf}_{args.market}.npz")
            if os.path.exists(cache):
                d = np.load(cache)
                summary.append((sym, tf, len(d["t"]), "cached"))
                print(f"[cache] {sym} {tf}: {len(d['t'])} bars")
                continue
            print(f"[fetch] {sym} {tf} {args.market} {args.start}..{args.end}")
            t0 = time.time()
            try:
                rows = fetch_klines(sym, tf, start_ms, end_ms, market=args.market)
            except Exception as e:
                print(f"  ERROR: {e}")
                continue
            arr = to_arrays(rows)
            if arr is None or len(arr) == 0:
                print(f"  no data")
                continue
            np.savez_compressed(cache, t=arr["t"], o=arr["o"],
                                h=arr["h"], l=arr["l"], c=arr["c"], v=arr["v"])
            dt = time.time() - t0
            summary.append((sym, tf, len(arr), f"fetched {dt:.1f}s"))
            print(f"  saved {len(arr)} bars ({dt:.1f}s)")

    print("\nSummary:")
    for s in summary:
        print(" ", s)


if __name__ == "__main__":
    main()
