# Value at Risk Dashboard

Streamlit app that estimates 1-day and 5-day Value at Risk for large-cap stocks using four models, plus a Kupiec backtest to check which ones hold up.

![App screenshot](docs/screenshot.png)

## Models

| Model | Assumption |
|---|---|
| Historical | Past returns represent future risk |
| Parametric | Returns are normally distributed |
| GARCH(1,1) | Volatility clusters; normal errors, zero mean |
| EGARCH(1,1) | As GARCH, plus asymmetric response to negative returns |

Multi-day VaR uses square-root-of-time scaling.

## Backtest

`python backtest.py AAPL` runs a rolling 500-day window over the last 750 days and applies the Kupiec proportion-of-failures test at 99%.

[Paste your real output table here.]

## Limitations

- Normal errors in GARCH/EGARCH understate fat tails.
- Zero-mean model; single asset only, no portfolio.
- Square-root-of-time scaling is an approximation.
- Backtest covers one ticker and one window; it is not a full validation.

## Run

    pip install -r requirements.txt
    streamlit run app.py
    pytest

Background: extends the VaR methods from my BSc Industrial Applied Research Project on AIG and Chubb.