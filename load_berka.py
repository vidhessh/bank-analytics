"""Load the Berka CSVs into PostgreSQL.

- reads the semicolon-separated CSVs from data/
- converts YYMMDD dates, decodes birth_number into birth_date + gender
- renames district columns A1..A16, translates Czech codes to English
- turns blanks and '?' into NULL
- bulk-loads with COPY, in foreign-key order
- re-runnable: empties the tables first

Usage:  python load_berka.py [data_dir]
"""
import io
import sys
from pathlib import Path
import pandas as pd
from database import get_connection

DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")

EXPECTED = {
    "district": 77, "account": 4500, "client": 5369, "disp": 5369,
    "card": 892, "loan": 682, "orders": 6471, "trans": 1056320,
}

# ---- Czech -> English labels -------------------------------------------------
FREQUENCY = {
    "POPLATEK MESICNE": "Monthly",
    "POPLATEK TYDNE": "Weekly",
    "POPLATEK PO OBRATU": "After transaction",
}
TRANS_TYPE = {"PRIJEM": "Credit", "VYDAJ": "Withdrawal", "VYBER": "Cash withdrawal"}
OPERATION = {
    "VKLAD": "Cash deposit",
    "VYBER": "Cash withdrawal",
    "VYBER KARTOU": "Card withdrawal",
    "PREVOD Z UCTU": "Transfer in",
    "PREVOD NA UCET": "Transfer out",
}
K_SYMBOL = {
    "POJISTNE": "Insurance",
    "SLUZBY": "Statement fee",
    "UROK": "Interest credited",
    "SANKC. UROK": "Penalty interest",
    "SIPO": "Household payment",
    "DUCHOD": "Pension",
    "UVER": "Loan payment",
    "LEASING": "Leasing",
}


def read(name):
    """Read one CSV as text (so numbers keep their exact form); blanks -> NaN."""
    df = pd.read_csv(DATA_DIR / f"{name}.csv", sep=";", dtype=str, keep_default_na=False)
    df = df.apply(lambda s: s.str.strip())
    return df.replace({"": pd.NA, "?": pd.NA})


def translate(series, mapping, label):
    """Map Czech codes to English; fail loudly on a code we did not expect."""
    unknown = set(series.dropna().unique()) - set(mapping)
    if unknown:
        raise ValueError(f"Unexpected values in {label}: {sorted(unknown)}")
    return series.map(mapping)


DATE_SHIFT_YEARS = 27


def yymmdd(series):
    """Convert source YYMMDD dates and shift operational dates forward by 27 years.

    Example: 930101 -> 2020-01-01; 981231 -> 2025-12-31.
    Used for account/card/loan/transaction dates only. Client birth dates are
    deliberately not shifted, preserving customer ages.
    """
    s = series.str[:6]
    original = pd.to_datetime("19" + s, format="%Y%m%d")
    shifted = original + pd.DateOffset(years=DATE_SHIFT_YEARS)
    return shifted.dt.strftime("%Y-%m-%d")


def decode_birth_number(series):
    """YYMMDD where the month has +50 for women. Returns (birth_date, gender)."""
    yy, mm, dd = series.str[0:2], series.str[2:4].astype(int), series.str[4:6]
    female = mm > 50
    month = (mm - 50 * female).astype(str).str.zfill(2)
    birth = pd.to_datetime("19" + yy + month + dd, format="%Y%m%d").dt.strftime("%Y-%m-%d")
    return birth, female.map({True: "F", False: "M"})


# ---- table builders ----------------------------------------------------------
def build_district():
    d = read("district")
    d.columns = [
        "district_id", "name", "region", "population",
        "municipalities_lt_500", "municipalities_500_1999",
        "municipalities_2000_9999", "municipalities_gt_10000",
        "num_cities", "urban_ratio", "avg_salary",
        "unemployment_95", "unemployment_96", "entrepreneurs_per_1000",
        "crimes_95", "crimes_96",
    ]
    return d


def build_account():
    a = read("account")
    a["frequency"] = translate(a["frequency"], FREQUENCY, "account.frequency")
    a["date"] = yymmdd(a["date"])
    return a[["account_id", "district_id", "frequency", "date"]]


def build_client():
    c = read("client")
    c["birth_date"], c["gender"] = decode_birth_number(c["birth_number"])
    return c[["client_id", "district_id", "birth_date", "gender"]]


def build_disp():
    return read("disp")[["disp_id", "client_id", "account_id", "type"]]


def build_card():
    c = read("card")
    c["issued"] = yymmdd(c["issued"])
    return c[["card_id", "disp_id", "type", "issued"]]


def build_loan():
    l = read("loan")
    l["date"] = yymmdd(l["date"])
    return l[["loan_id", "account_id", "date", "amount", "duration", "payments", "status"]]


def build_orders():
    o = read("order")
    o["k_symbol"] = translate(o["k_symbol"], K_SYMBOL, "orders.k_symbol")
    return o[["order_id", "account_id", "bank_to", "account_to", "amount", "k_symbol"]]


def build_trans():
    t = read("trans")
    t["date"] = yymmdd(t["date"])
    t["type"] = translate(t["type"], TRANS_TYPE, "trans.type")
    t["operation"] = translate(t["operation"], OPERATION, "trans.operation")
    t["k_symbol"] = translate(t["k_symbol"], K_SYMBOL, "trans.k_symbol")
    return t[["trans_id", "account_id", "date", "type", "operation", "amount",
              "balance", "k_symbol", "bank", "account"]]


# FK order: parents before children
TABLES = [
    ("district", build_district), ("account", build_account),
    ("client", build_client), ("disp", build_disp), ("card", build_card),
    ("loan", build_loan), ("orders", build_orders), ("trans", build_trans),
]


def copy_df(cur, table, df):
    buf = io.StringIO()
    df.to_csv(buf, index=False, header=False, na_rep="")
    buf.seek(0)
    cols = ", ".join(df.columns)
    cur.copy_expert(f"COPY {table} ({cols}) FROM STDIN WITH (FORMAT csv, NULL '')", buf)


def main():
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE trans, orders, loan, card, disp, client, account, district")
            for table, builder in TABLES:
                df = builder()
                copy_df(cur, table, df)
                print(f"loaded {table:<9} {len(df):>9,} rows")
        conn.commit()

        # ---- checks ----
        print("\nChecks:")
        ok = True
        with conn.cursor() as cur:
            for table, expected in EXPECTED.items():
                cur.execute(f"SELECT COUNT(*) FROM {table}")
                n = cur.fetchone()[0]
                flag = "OK " if n == expected else "BAD"
                ok &= n == expected
                print(f"  {flag} {table:<9} {n:>9,} (expected {expected:,})")
            cur.execute("SELECT status, COUNT(*) FROM loan GROUP BY 1 ORDER BY 1")
            print("  loan status:", dict(cur.fetchall()))
            cur.execute("SELECT MIN(date), MAX(date) FROM trans")
            print("  trans dates:", cur.fetchone())
            cur.execute("SELECT DISTINCT operation FROM trans ORDER BY 1")
            print("  operations:", [r[0] for r in cur.fetchall()])
            cur.execute("SELECT gender, COUNT(*), MIN(birth_date), MAX(birth_date) FROM client GROUP BY 1")
            print("  clients:", cur.fetchall())
        print("\nAll counts match." if ok else "\nSome counts differ - check the data files.")
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    main()
