# kalshi-har-paper
PAPER ONLY. No orders are ever sent to Kalshi.
Every second: Coinbase BTC-USD price + Kalshi KXBTC15M order book. HAR volatility (1/5/15/60-min realized variance + hour of day, refit each run on 14 days of 1-min candles), Student-t tails, Kalshi 60-second settlement averaging and taker fees.
Three paper books trade when model edge after fees beats 3c / 5c / 8c, one trade per book per market, $65.32 stake capped at top-of-book size.
Logs: data/trades.csv (settled), data/open.json, data/snap/ (5-second snapshots), data/params_latest.json.
Runs back-to-back ~6h GitHub Actions jobs until STOP_UTC.
