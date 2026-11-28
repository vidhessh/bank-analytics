"""Build the monthly series used for forecasting.

Output: monthly_data.csv  (month, volume, transactions, accounts, volume_per_account)
Run:    python export_monthly.py
"""
from database import run_query

sql = """
SELECT DATE_TRUNC('month', t.date)::date AS month,
       SUM(t.amount) AS volume,
       COUNT(*)      AS transactions,
       (SELECT COUNT(*) FROM account a
         WHERE a.date <= DATE_TRUNC('month', MIN(t.date)) + INTERVAL '1 month - 1 day') AS accounts
FROM trans t
GROUP BY 1
ORDER BY 1
"""
df = run_query(sql)
df["volume"] = df["volume"].astype(float)
df["month"] = df["month"].astype(str)

# 2020 is the start-up year (only 96 accounts in January), so preserve the
# original logic and start forecasting in January 2021. Shifted data ends 2025.
df = df[df["month"] >= "2021-01-01"].reset_index(drop=True)

# Volume grows mostly because new accounts keep opening (all 4,500 are open by Dec 1997).
# Volume per open account removes that effect, so it is easier to forecast.
df["volume_per_account"] = (df["volume"] / df["accounts"]).round(2)

df.to_csv("monthly_data.csv", index=False)
print(f"Saved monthly_data.csv: {len(df)} months, {df['month'].iloc[0]} to {df['month'].iloc[-1]}")
print(df.tail(6).to_string(index=False))
