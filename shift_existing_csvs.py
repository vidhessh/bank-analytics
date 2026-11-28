"""Optional one-time shift for already-exported CSVs. Prefer database reload instead."""
from pathlib import Path
import pandas as pd

def shift_column(filename, column):
    path = Path(filename)
    if not path.exists():
        print(f"Not found: {filename}")
        return
    df = pd.read_csv(path)
    if column not in df:
        print(f"No {column} column in {filename}")
        return
    df[column] = (pd.to_datetime(df[column], errors="coerce")
                  + pd.DateOffset(years=27)).dt.strftime("%Y-%m-%d")
    df.to_csv(path, index=False)
    print(f"Shifted {filename}:{column} by +27 years")

if __name__ == "__main__":
    shift_column("monthly_data.csv", "month")
    shift_column("loan_features.csv", "loan_date")
