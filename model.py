"""HAR volatility -> Kalshi KXBTC15M fair value. Paper/backtest only."""
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats

EPS = 1e-12

def load_btc(path="btc_1m.csv"):
    df = pd.read_csv(path).sort_values("t").set_index("t")
    full = np.arange(df.index.min(), df.index.max() + 60, 60)
    df = df.reindex(full).ffill()
    df["r"] = np.log(df.close).diff()
    return df.dropna()

def features(df):
    r2 = df.r ** 2
    X = pd.DataFrame(index=df.index)
    X["l1"] = np.log(r2 + EPS)
    X["l5"] = np.log(r2.rolling(5).mean() + EPS)
    X["l15"] = np.log(r2.rolling(15).mean() + EPS)
    X["l60"] = np.log(r2.rolling(60).mean() + EPS)      # adjustment: 1h anchor
    hod = ((df.index // 3600) % 24).values               # adjustment: hour-of-day seasonality (UTC)
    X["hs"] = np.sin(2 * np.pi * hod / 24)
    X["hc"] = np.cos(2 * np.pi * hod / 24)
    # target: log mean per-minute variance over the next 15 minutes
    fwd = r2[::-1].rolling(15).mean()[::-1].shift(-1)
    X["y"] = np.log(fwd + EPS)
    return X

COLS_CLASSIC = ["l1", "l5", "l15"]
COLS_ADJ = ["l1", "l5", "l15", "l60", "hs", "hc"]

def fit(X, cols):
    d = X.dropna()
    m = sm.OLS(d.y, sm.add_constant(d[cols])).fit()
    smear = float(np.mean(np.exp(m.resid)))               # log-to-level bias correction
    return m, smear

def per_min_var(m, smear, X, cols):
    return np.exp(m.predict(sm.add_constant(X[cols], has_constant="add"))) * smear

def fit_df(z):
    """Student-t df for standardized 1-min returns (fat tails)."""
    z = z[np.isfinite(z)]
    nu, loc, sc = stats.t.fit(z, floc=0)
    return max(nu, 2.5)

def p_up(S, K, var_min, tau_min, nu=None):
    """P(settle avg >= K). Settlement = 60s average, so last minute counts 1/3."""
    v = var_min * max(tau_min - 2.0 / 3.0, 1.0 / 3.0)
    d = np.log(S / K) / np.sqrt(v)
    if nu is None:
        return stats.norm.cdf(d)
    scale = np.sqrt((nu - 2) / nu)                         # unit-variance t
    return stats.t.cdf(d / scale, nu)

def kalshi_fee(price, contracts=1):
    """Kalshi taker fee: ceil to cent of 0.07*C*P*(1-P)."""
    return np.ceil(0.07 * contracts * price * (1 - price) * 100) / 100
