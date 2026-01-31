import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from data import get_stock_data
from monte_carlo import simulate_price_paths, get_price_statistics, time_to_target

st.set_page_config(
    page_title="Monte Carlo Stock Simulator",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    "<h1 style='text-align: center; color: #1f77b4;'>Monte Carlo Stock Price Simulator</h1>",
    unsafe_allow_html=True
)
st.markdown("---")

# Sidebar parameters
st.sidebar.markdown("<h2 style='color: #1f77b4;'>Simulation Parameters</h2>", unsafe_allow_html=True)
ticker = st.sidebar.text_input("Stock Ticker", "AAPL").upper()
lookback_days = st.sidebar.slider("Lookback Days", 30, 252, 60, 1)
future_days = st.sidebar.slider("Days to Forecast", 5, 180, 30, 1)
sims = st.sidebar.slider("Number of Simulations", 1000, 20000, 5000, 1000)
target_price = st.sidebar.number_input("Target Price (Optional)", min_value=0.0, step=0.01)
shock_multiplier = st.sidebar.slider(
    "Volatility Shock",
    min_value=1.0,
    max_value=5.0,
    value=1.0,
    step=0.1,
    help="1.0 = normal volatility, increase to simulate high-volatility scenarios"
)

# Fetch data
try:
    S0, returns = get_stock_data(ticker, lookback_days)
    S0 = float(S0)
    mu = float(returns.mean())
    sigma = float(returns.std())
except Exception as e:
    st.error(f"Error fetching data: {e}")
    st.stop()

st.metric(label="Current Price", value=f"${S0:.2f}")

# Monte Carlo simulation
paths = simulate_price_paths(S0, mu, sigma * shock_multiplier, future_days, sims)
stats = get_price_statistics(paths)

# Calculate deltas for arrows
delta_mean = stats['mean'] - S0
delta_median = stats['median'] - S0

# Display metrics with arrows
col1, col2, col3, col4 = st.columns(4)
col1.metric("Mean Price", f"${stats['mean']:.2f}", delta=f"${delta_mean:.2f}",
            delta_color="normal" if delta_mean >= 0 else "inverse")
col2.metric("Median Price", f"${stats['median']:.2f}", delta=f"${delta_median:.2f}",
            delta_color="normal" if delta_median >= 0 else "inverse")
col3.metric("5th Percentile", f"${stats['p5']:.2f}")
col4.metric("95th Percentile", f"${stats['p95']:.2f}")

# Monte Carlo paths
median = np.median(paths, axis=1)
p5 = np.percentile(paths, 5, axis=1)
p95 = np.percentile(paths, 95, axis=1)
color = '#1f77b4' if shock_multiplier <= 2 else '#d62728'

st.subheader("Monte Carlo Simulation Paths")
fig, ax = plt.subplots(figsize=(14,6))
ax.plot(median, color=color, label="Median")
ax.fill_between(range(future_days), p5, p95, color=color, alpha=0.2, label="5-95% CI")
ax.set_title(f"Simulated Price Paths for {ticker} (Shock x{shock_multiplier})", fontsize=14)
ax.set_xlabel("Days")
ax.set_ylabel("Price ($)")
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend()
ax.set_facecolor('#f5f5f5')
st.pyplot(fig, use_container_width=True)

# Full-width histogram of final prices
st.subheader("Distribution of Final Prices")
fig2, ax2 = plt.subplots(figsize=(14,8))
ax2.hist(paths[-1], bins=50, color='#2ca02c', alpha=0.7)
ax2.axvline(stats['p5'], color='red', linestyle='--', label="5th Percentile")
ax2.axvline(stats['median'], color='black', linestyle='-', label="Median")
ax2.axvline(stats['p95'], color='red', linestyle='--', label="95th Percentile")
ax2.set_xlabel("Price ($)")
ax2.set_ylabel("Frequency")
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.set_facecolor('#f5f5f5')
ax2.legend()
st.pyplot(fig2, use_container_width=True)

# Download button
csv = pd.DataFrame(paths).to_csv(index=False)
st.download_button(
    label="Download Simulation Data",
    data=csv,
    file_name=f"{ticker}_monte_carlo.csv",
    mime="text/csv"
)

# Target price probability
if target_price > 0:
    hit_days = time_to_target(paths, target_price)
    probability = len(hit_days) / sims * 100
    st.subheader(f"Probability of reaching ${target_price:.2f}")
    st.write(f"Probability: {probability:.2f}%")
    if hit_days:
        st.write(f"Average days to hit target: {pd.Series(hit_days).mean():.1f}")
        fig3, ax3 = plt.subplots(figsize=(14,8))
        ax3.hist(hit_days, bins=30, color='#ff7f0e', alpha=0.7)
        ax3.set_xlabel("Days to Hit Target")
        ax3.set_ylabel("Frequency")
        ax3.set_title(f"Time to reach ${target_price:.2f}")
        ax3.grid(True, linestyle='--', alpha=0.5)
        st.pyplot(fig3, use_container_width=True)
    else:
        st.write("Target not reached in any simulation path.")
