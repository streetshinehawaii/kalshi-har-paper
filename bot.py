"""Live PAPER bot: HAR volatility vs Kalshi KXBTC15M, polled every second.
No orders are ever sent. Writes data/trades.csv, data/open.json, data/snap/*.csv."""
import os, sys, time, json, csv, math, subprocess, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests
import model as M

K_API = "https://api.elections.kalshi.com/trade-api/v2"
CB = "https://api.exchange.coinbase.com"
RUN_SECONDS = int(os.getenv("RUN_SECONDS", str(5 * 3600 + 50 * 60)))
PUSH_EVERY = int(os.getenv("PUSH_EVERY", "1800"))
STAKE = 65.32
BOOKS = {"edge3c": 0.03, "edge5c": 0.05, "edge8c": 0.08}
MIN_TAU, MAX_TAU = 1.5, 14.0
D = "data"; os.makedirs(f"{D}/snap", exist_ok=True)
S = requests.Session(); S.headers["User-Agent"] = "har-paper-bot"
START = time.time()
STOP_UTC = os.getenv("STOP_UTC", "2026-12-05T16:30:00+00:00")
if time.time() > dt.datetime.fromisoformat(STOP_UTC).timestamp():
    print("test window over", flush=True); sys.exit(0)
RUN_SECONDS = int(min(RUN_SECONDS, dt.datetime.fromisoformat(STOP_UTC).timestamp() - START))
SNAP = f"{D}/snap/{dt.datetime.utcfromtimestamp(START):%Y%m%dT%H%M}.csv"
TRADES = f"{D}/trades.csv"; OPEN = f"{D}/open.json"
TFIELDS = ["book", "ticker", "entry_ts", "entry_utc", "side", "px", "n", "fee", "p_model", "edge",
           "S", "K", "tau_min", "sigma_tau", "yes_bid", "yes_ask", "top_qty", "quote_age_ms",
           "result", "pnl", "settled_utc"]

def iso(s): return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
def utc(t): return dt.datetime.utcfromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S")
def get(url, **p):
    for k in range(3):
        try:
            r = S.get(url, params=p, timeout=4)
            if r.status_code == 200: return r.json()
        except Exception: pass
        time.sleep(0.3 * (k + 1))
    return None

# ---------- fit HAR on recent history ----------
def fetch_candles(days):
    end = int(time.time()) // 60 * 60; t = end - days * 86400; rows = []
    while t < end:
        e = min(t + 18000, end)
        j = get(f"{CB}/products/BTC-USD/candles", granularity=60, start=t, end=e)
        if j: rows += j
        t = e; time.sleep(0.15)
    df = pd.DataFrame(rows, columns=["t", "low", "high", "open", "close", "vol"]).drop_duplicates("t").sort_values("t")
    return df

hist = fetch_candles(int(os.getenv("FIT_DAYS", "14")))
hist.to_csv("/tmp/btc_1m.csv", index=False)
df = M.load_btc("/tmp/btc_1m.csv"); X = M.features(df)
mdl, smear = M.fit(X, M.COLS_ADJ)
v = M.per_min_var(mdl, smear, X, M.COLS_ADJ)
nu = M.fit_df((df.r.shift(-1) / np.sqrt(v)).dropna().values)
params = {"fit_utc": utc(time.time()), "params": mdl.params.round(5).to_dict(), "smear": smear, "nu": nu, "r2": mdl.rsquared}
json.dump(params, open(f"{D}/params_latest.json", "w"), indent=1)
print("fit", params, flush=True)
beta = mdl.params

# per-second price buffer seeded from candle closes (candle t closes at t+60)
buf = {}
for t, c in zip(hist.t.values[-70:], hist.close.values[-70:]):
    for s in range(60): buf[int(t) + 60 + s] = float(c)

def price_at(t):
    for d in range(0, 30):
        if t - d in buf: return buf[t - d]
    return None

def var_per_min(now):
    p0 = price_at(now)
    rs = []
    for k in range(60):
        a, b = price_at(now - 60 * k), price_at(now - 60 * (k + 1))
        if a is None or b is None: return None
        rs.append(math.log(a / b))
    r2 = np.array(rs) ** 2; e = M.EPS
    hod = (now // 3600) % 24
    x = {"const": 1, "l1": math.log(r2[0] + e), "l5": math.log(r2[:5].mean() + e),
         "l15": math.log(r2[:15].mean() + e), "l60": math.log(r2.mean() + e),
         "hs": math.sin(2 * math.pi * hod / 24), "hc": math.cos(2 * math.pi * hod / 24)}
    return math.exp(sum(beta[k] * x[k] for k in beta.index)) * smear

# ---------- state ----------
open_trades = json.load(open(OPEN)) if os.path.exists(OPEN) else []
if not os.path.exists(TRADES):
    with open(TRADES, "w", newline="") as f: csv.DictWriter(f, TFIELDS).writeheader()
taken = {(t["book"], t["ticker"]) for t in open_trades}
mkt = None

def refresh_market(now):
    j = get(f"{K_API}/markets", series_ticker="KXBTC15M", status="open", limit=5)
    if not j or not j.get("markets"): return None
    ms = sorted(j["markets"], key=lambda m: iso(m["close_time"]))
    m = ms[0]
    return {"ticker": m["ticker"], "close": iso(m["close_time"]), "open": iso(m["open_time"]), "K": m.get("floor_strike")}

def book_top(tk):
    t0 = time.time(); j = get(f"{K_API}/markets/{tk}/orderbook", depth=10)
    if not j: return None
    ob = j.get("orderbook_fp") or {}
    yes = [(float(p), float(q)) for p, q in (ob.get("yes_dollars") or [])]
    no = [(float(p), float(q)) for p, q in (ob.get("no_dollars") or [])]
    if not yes or not no: return None
    yb = max(yes); nb = max(no)
    return {"yes_bid": yb[0], "yes_bid_q": yb[1], "yes_ask": round(1 - nb[0], 4), "yes_ask_q": nb[1],
            "ms": int((time.time() - t0) * 1000)}

def settle(now):
    global open_trades
    keep = []
    for t in open_trades:
        if now < t["close"] + 90: keep.append(t); continue
        j = get(f"{K_API}/markets/{t['ticker']}")
        res = (j or {}).get("market", {}).get("result")
        if res not in ("yes", "no"): keep.append(t); continue
        win = (res == "yes") == (t["side"] == "YES")
        t["result"] = res; t["pnl"] = round(t["n"] * ((1 - t["px"]) if win else -t["px"]) - t["fee"], 2)
        t["settled_utc"] = utc(now)
        with open(TRADES, "a", newline="") as f:
            csv.DictWriter(f, TFIELDS, extrasaction="ignore").writerow(t)
        print("SETTLED", t["book"], t["ticker"], t["side"], res, t["pnl"], flush=True)
    open_trades = keep
    json.dump(open_trades, open(OPEN, "w"), indent=1)

def push():
    if not os.getenv("GITHUB_ACTIONS"): return
    cmds = ["git add -A data", "git -c user.name=har-bot -c user.email=har-bot@users.noreply.github.com commit -qm 'paper log'",
            "git pull -q --rebase -X theirs", "git push -q"]
    for c in cmds: subprocess.run(c, shell=True)

snapf = open(SNAP, "w", newline=""); sw = csv.writer(snapf)
sw.writerow(["utc", "ticker", "S", "K", "tau_min", "sigma_tau_pct", "p_up", "yes_bid", "yes_ask"])
ex = ThreadPoolExecutor(2); last_push = time.time(); last_settle = 0
print("running", RUN_SECONDS, "s", flush=True)
while time.time() - START < RUN_SECONDS:
    loop0 = time.time(); now = int(loop0)
    if mkt is None or now >= mkt["close"] or mkt["K"] is None:
        mkt = refresh_market(now)
    fp = ex.submit(get, f"{CB}/products/BTC-USD/ticker")
    fb = ex.submit(book_top, mkt["ticker"]) if mkt else None
    tk = fp.result(); bk = fb.result() if fb else None
    if tk and "price" in tk: buf[now] = float(tk["price"])
    for k in [k for k in buf if k < now - 3700]: del buf[k]
    if now - last_settle >= 30: settle(now); last_settle = now
    if mkt and mkt["K"] and bk and buf.get(now):
        Sp = buf[now]; K = float(mkt["K"]); tau = (mkt["close"] - now) / 60
        vm = var_per_min(now)
        if vm:
            p = float(M.p_up(Sp, K, vm, tau, nu))
            sig = math.sqrt(vm * max(tau - 2 / 3, 1 / 3))
            if now % 5 == 0:
                sw.writerow([utc(now), mkt["ticker"], Sp, K, round(tau, 3), round(sig * 100, 4), round(p, 4), bk["yes_bid"], bk["yes_ask"]]); snapf.flush()
            if MIN_TAU <= tau <= MAX_TAU:
                ya, yb = bk["yes_ask"], bk["yes_bid"]; na = round(1 - yb, 4)
                ey = p - ya - float(M.kalshi_fee(ya)); en = (1 - p) - na - float(M.kalshi_fee(na))
                for book, th in BOOKS.items():
                    if (book, mkt["ticker"]) in taken: continue
                    if max(ey, en) < th: continue
                    side, px, q = ("YES", ya, bk["yes_ask_q"]) if ey >= en else ("NO", na, bk["yes_bid_q"])
                    if not (0.01 <= px <= 0.99): continue
                    n = int(min(math.floor(STAKE / px), q))
                    if n < 1: continue
                    t = {"book": book, "ticker": mkt["ticker"], "close": mkt["close"], "entry_ts": now, "entry_utc": utc(now),
                         "side": side, "px": px, "n": n, "fee": float(M.kalshi_fee(px, n)), "p_model": round(p, 4),
                         "edge": round(max(ey, en), 4), "S": Sp, "K": K, "tau_min": round(tau, 3), "sigma_tau": round(sig, 6),
                         "yes_bid": yb, "yes_ask": ya, "top_qty": q, "quote_age_ms": bk["ms"]}
                    open_trades.append(t); taken.add((book, mkt["ticker"]))
                    json.dump(open_trades, open(OPEN, "w"), indent=1)
                    print("PAPER", book, side, mkt["ticker"], px, n, "edge", t["edge"], flush=True)
    if time.time() - last_push > PUSH_EVERY: push(); last_push = time.time()
    time.sleep(max(0, 1 - (time.time() - loop0)))
settle(int(time.time())); snapf.close(); push(); print("done", flush=True)
