import numpy as np
import streamlit as st
from scipy.stats import norm

from var_garch_egarch import download_returns, garch_var, egarch_var

st.set_page_config(page_title="Value at Risk Dashboard", layout="centered")
st.title("Value at Risk Dashboard")
st.caption("Historical, parametric, GARCH(1,1) and EGARCH(1,1) VaR on live market data.")

st.sidebar.header("Inputs")
tickers = ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN", "META", "NVDA", "JPM", "BAC", "NFLX"]
ticker = st.sidebar.selectbox("Stock", tickers)
confidence = st.sidebar.slider("Confidence level", 0.90, 0.99, 0.95, step=0.01)
investment = st.sidebar.number_input("Investment ($)", min_value=1000, value=1_000_000, step=1000)
horizon = st.sidebar.selectbox("Horizon (days)", [1, 5])
period = st.sidebar.selectbox("History used", ["1y", "3y", "5y"], index=1)


@st.cache_data(ttl=3600)
def load_returns(ticker, period):
    return download_returns(ticker, period)


if st.button("Calculate VaR"):
    try:
        returns = load_returns(ticker, period)
        scale = np.sqrt(horizon)

        hist = -np.percentile(returns, (1 - confidence) * 100)
        param = -norm.ppf(1 - confidence, returns.mean(), returns.std())
        results = {
            "Historical": hist,
            "Parametric": param,
            "GARCH(1,1)": garch_var(returns, confidence),
            "EGARCH(1,1)": egarch_var(returns, confidence),
        }

        st.subheader(f"{horizon}-day VaR at {confidence:.0%} for {ticker}")
        cols = st.columns(2)
        for i, (name, pct) in enumerate(results.items()):
            cols[i % 2].metric(name, f"${pct * scale * investment / 100:,.0f}")
        if horizon > 1:
            st.caption("Multi-day figures use square-root-of-time scaling, which assumes independent daily returns.")
        st.caption(f"Based on {len(returns)} daily log returns over {period}.")
    except ValueError as e:
        st.error(str(e))
    except Exception as e:
        st.error(f"Unexpected error: {e}")