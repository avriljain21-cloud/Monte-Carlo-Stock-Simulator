import numpy as np

def simulate_price_paths(S0, mu, sigma, days, sims):
    """
    Simulate future stock prices using Geometric Brownian Motion.

    Parameters:
    - S0: float, current stock price
    - mu: float, mean daily log return
    - sigma: float, daily volatility (std dev of log returns)
    - days: int, number of days to simulate
    - sims: int, number of simulation paths

    Returns:
    - paths: 2D numpy array (days x sims) of simulated prices
    """
    S0 = float(S0)
    mu = float(mu)
    sigma = float(sigma)

    dt = 1  # daily steps
    paths = np.zeros((days, sims))
    paths[0] = S0

    for t in range(1, days):
        z = np.random.standard_normal(sims)
        paths[t] = paths[t-1] * np.exp((mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)

    return paths


def get_price_statistics(paths):
    """
    Calculate median, mean, and 5% / 95% confidence interval of final prices.
    """
    final_prices = paths[-1]
    stats = {
        "mean": float(np.mean(final_prices)),
        "median": float(np.median(final_prices)),
        "p5": float(np.percentile(final_prices, 5)),
        "p95": float(np.percentile(final_prices, 95))
    }
    return stats


def time_to_target(paths, target):
    """
    Estimate how long it takes for each simulation path to reach a target price.
    """
    target = float(target)
    hit_days = []
    for sim in range(paths.shape[1]):
        hits = np.where(paths[:, sim] >= target)[0]
        if len(hits) > 0:
            hit_days.append(hits[0])
    return hit_days
