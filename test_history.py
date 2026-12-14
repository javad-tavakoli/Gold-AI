
import requests
import json

url = "https://biquote.io/api/XAUUSD/ohlc"

params = {
    "interval": "15m",
    "from": "2026-12-13T00:00:00Z",
    "to": "2026-12-14T00:00:00Z",
    "limit": 192
}

print("Connecting to Biquote...")

try:
    response = requests.get(
        url,
        params=params,
        timeout=30
    )

    print("\nHTTP Status:", response.status_code)
    print("Request URL:", response.url)

    print("\n========== SERVER RESPONSE ==========")

    print(response.text[:10000])

    print("\n========== ANALYSIS ==========")

    response.raise_for_status()

    data = response.json()

    if isinstance(data, dict):
        bars = data.get("bars", [])
        print("Response keys:", list(data.keys()))
        print("Candles received:", len(bars))

        if bars:
            print("First candle:")
            print(json.dumps(bars[0], indent=2))
    else:
        print("Unexpected response format.")

except Exception as error:
    print("ERROR:", error)
