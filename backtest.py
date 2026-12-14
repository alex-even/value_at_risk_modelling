import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import chi2, norm

MODELS = ("historical", "parametric", "garch", "egarch")


def kupiec_pof(n_obs, n_breaches, confidence):
    p = 1 - confidence
    x, n = n_breaches, n_obs
    if x == 0:
        lr = -2 * n * np.log(1 - p)
    else:
        p_hat = x / n
        lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p)) + 2 * (
            (n - x) * np.log(1 - p_hat) + x * np.log(p_hat)
        )
    return lr, 1 - chi2.cdf(lr, df=1)


def rolling_var(returns, confidence=0.99, window=500, test_days=750, method="historical"):
    r = returns.dropna().astype(float)
    start = max(window, len(r) - test_days)
    z = norm.ppf(1 - confidence)
    index, values = [], []
    for t in range(start, len(r)):
        train = r.iloc[t - window:t]
        if method == "historical":
            v = -np.percentile(train, (1 - confidence) * 100)
        elif method == "parametric":
            v = -(train.mean() + z * train.std())
        elif method in ("garch", "egarch"):
            kwargs = {"o": 1} if method == "egarch" else {}
            res = arch_model(train, mean="Zero", vol=method.upper(), p=1, q=1, **kwargs).fit(disp="off")
            sigma = np.sqrt(res.forecast(horizon=1).variance.values[-1, 0])
            v = -z * sigma
        else:
            raise ValueError(f"Unknown method: {method}")
        index.append(r.index[t])
        values.append(v)
    return pd.Series(values, index=index, name=method)


def backtest_table(returns, confidence=0.99, **kwargs):
    rows = []
    for method in MODELS:
        var = rolling_var(returns, confidence, method=method, **kwargs)
        actual = returns.loc[var.index]
        breaches = int((actual < -var).sum())
        lr, p_value = kupiec_pof(len(var), breaches, confidence)
        rows.append({
            "model": method, "observations": len(var), "breaches": breaches,
            "expected": round(len(var) * (1 - confidence), 1),
            "kupiec_LR": round(lr, 2), "p_value": round(p_value, 3),
            "result": "reject" if p_value < 0.05 else "do not reject",
        })
    return pd.DataFrame(rows)