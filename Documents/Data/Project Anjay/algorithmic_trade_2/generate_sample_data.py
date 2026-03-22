"""Generate synthetic XAUUSD H1 OHLCV data for testing."""
import numpy as np
import pandas as pd

np.random.seed(42)

N = 3000  # ~125 trading days of H1 data
start = pd.Timestamp("2023-01-02 00:00:00")
dates = pd.date_range(start, periods=N, freq="h")

price = 1900.0
rows = []
for dt in dates:
    ret = np.random.normal(0, 0.002)
    o = price
    c = o * (1 + ret)
    h = max(o, c) * (1 + abs(np.random.normal(0, 0.001)))
    l = min(o, c) * (1 - abs(np.random.normal(0, 0.001)))
    vol = np.random.randint(100, 10000)
    rows.append({"datetime": dt, "open": round(o, 2), "high": round(h, 2),
                 "low": round(l, 2), "close": round(c, 2), "volume": vol})
    price = c

df = pd.DataFrame(rows)
df.to_csv("data/XAUUSD_H1.csv", index=False)
print(f"Generated {len(df)} bars → data/XAUUSD_H1.csv")
print(df.head())
