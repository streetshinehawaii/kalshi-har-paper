import pandas as pd, sys
t = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "data/trades.csv")
if t.empty: print("no settled trades"); sys.exit()
t["win"] = t.pnl > 0
g = t.groupby("book").agg(trades=("pnl", "size"), win=("win", "mean"), pnl=("pnl", "sum"), per_trade=("pnl", "mean"), avg_edge=("edge", "mean"))
print(g.round(3).to_string())
