
import requests
import pandas as pd

url = "https://biquote.io/api/XAUUSD/ohlc"

params = {
    "interval": "15m",
    "from": "2026-12-01T00:00:00Z",
    "to": "2026-12-03T00:00:00Z",
    "limit": 1000
}

response = requests.get(url, params=params, timeout=30)

print("HTTP:", response.status_code)
response.raise_for_status()

data = response.json()
bars = data.get("bars", [])

print("Candles received:", len(bars))

if bars:
    df = pd.DataFrame(bars)
    print("Oldest:", df["openTime"].min())
    print("Newest:", df["openTime"].max())
    print(df.head(3))
