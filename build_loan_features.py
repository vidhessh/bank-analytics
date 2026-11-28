"""Build the loan feature table: one row per loan, using ONLY information
that existed before the loan date (no data leakage).

Output: loan_features.csv

Rules used to keep the features honest
  * Behaviour features use transactions in the 6 months BEFORE the loan date
    (date >= loan date - 6 months AND date < loan date).
  * Undated tables are NOT used: standing orders and authorised users (disp)
    have no date, so they are snapshots from the end of the data, after the loan
    outcome. In testing they raised the ROC-AUC from about 0.88 to 0.93, which
    is a sign of leakage, so they are excluded. Cards are dated, so has_card is kept.
  * Target: bad = 1 if status is B or D, else 0.

Usage:  python build_loan_features.py
"""
import numpy as np
import pandas as pd

from database import run_query

OUT_FILE = "loan_features.csv"

SQL = """
SELECT
    l.loan_id, l.account_id, l.date AS loan_date, l.status,
    (l.status IN ('B','D'))::int                         AS bad,

    -- loan terms
    l.amount, l.duration, l.payments,

    -- account
    (l.date - a.date)                                    AS account_age_days,
    a.frequency,
    EXISTS (SELECT 1 FROM card cd JOIN disp p ON p.disp_id = cd.disp_id
             WHERE p.account_id = l.account_id AND cd.issued < l.date)::int AS has_card,

    -- client (the account owner)
    DATE_PART('year', AGE(l.date - INTERVAL '27 years', c.birth_date)) AS client_age,
    c.gender,

    -- district
    d.avg_salary, d.unemployment_95, d.population, d.urban_ratio,
    d.entrepreneurs_per_1000,
    d.crimes_95::float / d.population                    AS crime_rate_95,

    -- behaviour in the 6 months before the loan
    COALESCE(w.n_trans, 0)                               AS n_trans_6m,
    w.avg_balance                                        AS avg_balance_6m,
    w.min_balance                                        AS min_balance_6m,
    COALESCE(w.credits, 0)                               AS credits_6m,
    COALESCE(w.withdrawals, 0)                           AS withdrawals_6m,
    COALESCE(w.n_negative, 0)                            AS n_negative_balance_6m,
    lb.balance                                           AS balance_before_loan
FROM loan l
JOIN account  a ON a.account_id  = l.account_id
JOIN district d ON d.district_id = a.district_id
JOIN disp     p ON p.account_id  = l.account_id AND p.type = 'OWNER'
JOIN client   c ON c.client_id   = p.client_id
LEFT JOIN LATERAL (
    SELECT COUNT(*)                                       AS n_trans,
           AVG(t.balance)                                 AS avg_balance,
           MIN(t.balance)                                 AS min_balance,
           SUM(t.amount) FILTER (WHERE t.type = 'Credit')  AS credits,
           SUM(t.amount) FILTER (WHERE t.type <> 'Credit') AS withdrawals,
           COUNT(*) FILTER (WHERE t.balance < 0)          AS n_negative
    FROM trans t
    WHERE t.account_id = l.account_id
      AND t.date <  l.date
      AND t.date >= l.date - INTERVAL '6 months'
) w ON TRUE
LEFT JOIN LATERAL (
    SELECT t.balance FROM trans t
    WHERE t.account_id = l.account_id AND t.date < l.date
    ORDER BY t.date DESC, t.trans_id DESC LIMIT 1
) lb ON TRUE
ORDER BY l.loan_id
"""


def build():
    df = run_query(SQL)
    for col in df.columns:  # Decimal -> float
        if df[col].dtype == object and col not in ("frequency", "gender", "status", "loan_date"):
            df[col] = pd.to_numeric(df[col])
    df["loan_date"] = pd.to_datetime(df["loan_date"])

    # derived ratios (still only pre-loan information)
    months = np.clip(df["account_age_days"] / 30.4, 1, 6)  # months of history in the window
    df["monthly_credits"] = df["credits_6m"] / months
    df["monthly_withdrawals"] = df["withdrawals_6m"] / months
    df["payment_to_income"] = (df["payments"] / df["monthly_credits"]).replace([np.inf, -np.inf], np.nan)
    df["payment_to_salary"] = df["payments"] / df["avg_salary"]
    return df


def audit(df, n=5, seed=1):
    """Recompute the behaviour features by hand for a few loans, with an
    independent query, and check that no transaction on/after the loan date
    was used."""
    sample = df.sample(n, random_state=seed)
    ids = ",".join(str(int(a)) for a in sample["account_id"])
    t = run_query(f"SELECT account_id, date, type, amount, balance FROM trans WHERE account_id IN ({ids})")
    t["date"] = pd.to_datetime(t["date"])
    for c in ("amount", "balance"):
        t[c] = t[c].astype(float)
    ok = True
    for _, r in sample.iterrows():
        start = r["loan_date"] - pd.DateOffset(months=6)
        w = t[(t["account_id"] == r["account_id"]) & (t["date"] >= start) & (t["date"] < r["loan_date"])]
        same = (len(w) == r["n_trans_6m"]
                and np.isclose(w.loc[w["type"] == "Credit", "amount"].sum(), r["credits_6m"]))
        ok &= same
        print(f"  loan {int(r['loan_id']):>5}  window {start.date()} .. {r['loan_date'].date()} (exclusive)  "
              f"trans {len(w):>4} vs {int(r['n_trans_6m']):>4}  {'OK' if same else 'MISMATCH'}")
    return ok


if __name__ == "__main__":
    pd.set_option("display.width", 170, "display.max_columns", 40)
    df = build()
    df.to_csv(OUT_FILE, index=False)
    print(f"Saved {OUT_FILE}: {len(df)} loans, {df.shape[1]} columns")
    print(f"Bad loans: {int(df['bad'].sum())} ({100 * df['bad'].mean():.1f}%)")
    print(f"Loans with no transactions in the 6 months before: {(df['n_trans_6m'] == 0).sum()}")
    print(f"Loans with under 6 months of account history: {(df['account_age_days'] < 182).sum()}")
    print("\nMissing values:")
    miss = df.isna().sum()
    print(miss[miss > 0].to_string() if miss.any() else "  none")
    print("\nLeakage audit (independent recomputation):")
    print("PASSED" if audit(df) else "FAILED - check the SQL")
    print("\nMean of each feature, good vs bad loans:")
    num = df.select_dtypes("number").drop(columns=["loan_id", "account_id"])
    print(num.groupby("bad").mean().T.round(2).to_string())
