"""Data layer: one function per dashboard panel.

Every function runs a SQL query on PostgreSQL and returns a pandas DataFrame
(or a dict for the KPI cards). Nothing here depends on Streamlit, so each
function can be tested on its own:  python data_processing.py

A "bad" loan is status B (finished, not paid) or D (running, client in debt).
"""
from decimal import Decimal

import pandas as pd

from database import run_query

BAD = "('B','D')"
AS_OF = "(DATE '2025-12-31' - INTERVAL '27 years')"  # preserve original customer ages


def _q(sql):
    """Run a query; turn Decimal columns into floats so charts work."""
    df = run_query(sql)
    for col in df.columns:
        s = df[col].dropna()
        if len(s) and isinstance(s.iloc[0], Decimal):
            df[col] = df[col].astype(float)
    return df


# The data is in Czech koruna (Kc). We show US dollars, using one fixed exchange rate.
# This is an approximate rate for the 1990s. Change it here and the whole app follows.
KC_PER_USD = 30


def format_usd(amount_kc):
    """Czech koruna -> US dollars as text: 6257793560 -> '$208.6 M'."""
    if amount_kc is None or pd.isna(amount_kc):
        return "n/a"
    usd = float(amount_kc) / KC_PER_USD
    sign = "-" if usd < 0 else ""
    v = abs(usd)
    if v >= 1e9:
        return f"{sign}${v / 1e9:.1f} B"
    if v >= 1e6:
        return f"{sign}${v / 1e6:.1f} M"
    if v >= 1e3:
        return f"{sign}${v / 1e3:.1f} K"
    return f"{sign}${v:,.0f}"


# 1. KPI cards ---------------------------------------------------------------
def get_kpis():
    df = _q(f"""
        SELECT
          (SELECT COUNT(*) FROM account)                         AS accounts,
          (SELECT COUNT(*) FROM client)                          AS clients,
          (SELECT COUNT(*) FROM loan)                            AS loans,
          (SELECT SUM(amount) FROM loan)                         AS total_loan_amount,
          (SELECT COUNT(*) FROM loan WHERE status IN {BAD})      AS bad_loans,
          (SELECT ROUND(100.0 * COUNT(*) FILTER (WHERE status IN {BAD}) / COUNT(*), 1)
             FROM loan)                                          AS bad_loan_rate_pct,
          (SELECT COUNT(*) FROM trans)                           AS transactions,
          (SELECT SUM(amount) FROM trans)                        AS transaction_volume
    """)
    row = df.astype(object).iloc[0].to_dict()
    return {k: (int(v) if k in ('accounts','clients','loans','bad_loans','transactions') else float(v)) for k, v in row.items()}


# 2. Monthly transaction volume ----------------------------------------------
def get_monthly_volume():
    df = _q("""
        SELECT DATE_TRUNC('month', date)::date AS month,
               SUM(amount) FILTER (WHERE type = 'Credit')  AS credits,
               SUM(amount) FILTER (WHERE type <> 'Credit') AS withdrawals,
               SUM(amount)                                 AS total_volume,
               COUNT(*)                                    AS transactions
        FROM trans
        GROUP BY 1 ORDER BY 1
    """)
    df["month"] = pd.to_datetime(df["month"])
    return df


# 3. Loans by status ---------------------------------------------------------
def get_loans_by_status():
    return _q("""
        SELECT status,
               CASE status WHEN 'A' THEN 'Finished, paid'
                           WHEN 'B' THEN 'Finished, not paid'
                           WHEN 'C' THEN 'Running, OK'
                           WHEN 'D' THEN 'Running, in debt' END AS status_label,
               COUNT(*)                 AS loans,
               SUM(amount)              AS total_amount,
               ROUND(AVG(amount))       AS avg_amount
        FROM loan GROUP BY status ORDER BY status
    """)


# 4. Loans and defaults by region --------------------------------------------
def get_loans_by_region():
    return _q(f"""
        SELECT d.region,
               COUNT(*)                                          AS loans,
               COUNT(*) FILTER (WHERE l.status IN {BAD})         AS bad_loans,
               ROUND(100.0 * COUNT(*) FILTER (WHERE l.status IN {BAD}) / COUNT(*), 1)
                                                                 AS bad_rate_pct,
               SUM(l.amount)                                     AS total_amount
        FROM loan l
        JOIN account  a ON a.account_id  = l.account_id
        JOIN district d ON d.district_id = a.district_id
        GROUP BY d.region
        ORDER BY bad_rate_pct DESC, loans DESC
    """)


# 5. Salary and unemployment vs default --------------------------------------
def get_default_by_district():
    """One row per district that has loans (small counts: read with care)."""
    return _q(f"""
        SELECT d.name AS district, d.region, d.avg_salary, d.unemployment_96,
               COUNT(*)                                  AS loans,
               COUNT(*) FILTER (WHERE l.status IN {BAD}) AS bad_loans,
               ROUND(100.0 * COUNT(*) FILTER (WHERE l.status IN {BAD}) / COUNT(*), 1)
                                                         AS bad_rate_pct
        FROM loan l
        JOIN account  a ON a.account_id  = l.account_id
        JOIN district d ON d.district_id = a.district_id
        GROUP BY d.district_id, d.name, d.region, d.avg_salary, d.unemployment_96
        ORDER BY d.avg_salary
    """)


def get_default_by_salary_band():
    """Loans split into four equal groups by the district's average salary."""
    return _q(f"""
        WITH x AS (
            SELECT l.status, d.avg_salary,
                   NTILE(4) OVER (ORDER BY d.avg_salary) AS band
            FROM loan l
            JOIN account  a ON a.account_id  = l.account_id
            JOIN district d ON d.district_id = a.district_id
        )
        SELECT band,
               MIN(avg_salary) || ' - ' || MAX(avg_salary) AS salary_range,
               COUNT(*)                                    AS loans,
               COUNT(*) FILTER (WHERE status IN {BAD})     AS bad_loans,
               ROUND(100.0 * COUNT(*) FILTER (WHERE status IN {BAD}) / COUNT(*), 1)
                                                           AS bad_rate_pct
        FROM x GROUP BY band ORDER BY band
    """)


# 6. Spending by transaction type --------------------------------------------
def get_spending_by_category():
    """Money going out, grouped by purpose (k_symbol) or, if none, by operation."""
    return _q("""
        SELECT COALESCE(k_symbol, operation, 'Other') AS category,
               COUNT(*)    AS transactions,
               SUM(amount) AS total_amount
        FROM trans
        WHERE type <> 'Credit'
        GROUP BY 1 ORDER BY total_amount DESC
    """)


# 7. Clients by age group and gender -----------------------------------------
def get_clients_by_age_gender():
    return _q(f"""
        WITH c AS (
            SELECT gender, DATE_PART('year', AGE({AS_OF}, birth_date)) AS age FROM client
        )
        SELECT CASE WHEN age < 25 THEN '1: Under 25'
                    WHEN age < 35 THEN '2: 25-34'
                    WHEN age < 45 THEN '3: 35-44'
                    WHEN age < 55 THEN '4: 45-54'
                    WHEN age < 65 THEN '5: 55-64'
                    ELSE '6: 65+' END AS age_group,
               gender, COUNT(*) AS clients
        FROM c GROUP BY 1, 2 ORDER BY 1, 2
    """)


# 8. Card types --------------------------------------------------------------
def get_card_types():
    return _q("SELECT type, COUNT(*) AS cards FROM card GROUP BY type ORDER BY cards DESC")


# 9. Account statement frequency ---------------------------------------------
def get_account_frequency():
    return _q("SELECT frequency, COUNT(*) AS accounts FROM account GROUP BY frequency ORDER BY accounts DESC")


# 10. Top districts by balance -----------------------------------------------
def get_top_districts_by_balance(limit=10):
    """Sum of each account's latest balance, grouped by district."""
    return _q(f"""
        WITH last_bal AS (
            SELECT DISTINCT ON (account_id) account_id, balance
            FROM trans ORDER BY account_id, date DESC, trans_id DESC
        )
        SELECT d.name AS district, d.region,
               COUNT(*)        AS accounts,
               SUM(b.balance)  AS total_balance,
               ROUND(AVG(b.balance)) AS avg_balance
        FROM last_bal b
        JOIN account  a ON a.account_id  = b.account_id
        JOIN district d ON d.district_id = a.district_id
        GROUP BY d.district_id, d.name, d.region
        ORDER BY total_balance DESC
        LIMIT {int(limit)}
    """)


# District list (used by the loan prediction form) ----------------------------
def get_districts():
    return _q("""
        SELECT district_id, name, region, population, urban_ratio, avg_salary,
               unemployment_95, entrepreneurs_per_1000,
               crimes_95::float / population AS crime_rate_95
        FROM district ORDER BY name
    """)


# Self-test: run every function and check that totals agree --------------------
if __name__ == "__main__":
    pd.set_option("display.width", 160, "display.max_columns", 20)
    k = get_kpis()
    print("KPIs:", {key: (format_usd(v) if "amount" in key or "volume" in key else v) for key, v in k.items()})

    panels = {
        "monthly volume": get_monthly_volume, "loans by status": get_loans_by_status,
        "loans by region": get_loans_by_region, "default by district": get_default_by_district,
        "default by salary band": get_default_by_salary_band, "spending": get_spending_by_category,
        "clients by age/gender": get_clients_by_age_gender, "card types": get_card_types,
        "account frequency": get_account_frequency, "top districts": get_top_districts_by_balance,
    }
    data = {}
    for name, fn in panels.items():
        data[name] = fn()
        print(f"\n--- {name} ({len(data[name])} rows)")
        print(data[name].head(6).to_string(index=False))

    checks = [
        ("loans by status = total loans", data["loans by status"]["loans"].sum(), k["loans"]),
        ("loans by region = total loans", data["loans by region"]["loans"].sum(), k["loans"]),
        ("loans by district = total loans", data["default by district"]["loans"].sum(), k["loans"]),
        ("loans by salary band = total loans", data["default by salary band"]["loans"].sum(), k["loans"]),
        ("bad loans by region = KPI bad loans", data["loans by region"]["bad_loans"].sum(), k["bad_loans"]),
        ("clients by age/gender = clients", data["clients by age/gender"]["clients"].sum(), k["clients"]),
        ("card types = cards", data["card types"]["cards"].sum(), 892),
        ("frequency = accounts", data["account frequency"]["accounts"].sum(), k["accounts"]),
        ("monthly transactions = total", data["monthly volume"]["transactions"].sum(), k["transactions"]),
        ("monthly volume = total volume", round(data["monthly volume"]["total_volume"].sum()), round(k["transaction_volume"])),
    ]
    print("\nConsistency checks:")
    ok = True
    for label, a, b in checks:
        good = a == b
        ok &= good
        print(f"  {'OK ' if good else 'BAD'} {label}: {a} vs {b}")
    print("\nAll panels agree." if ok else "\nMismatch found.")
