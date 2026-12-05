import os
import pandas as pd

LINE = "─" * 45

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
def _read_csv(csv_file, label):
    # Read CSV file return error if missing, empty or not a readable CSV
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"{label} file not found: {csv_file}")

    try:
        df = pd.read_csv(csv_file)
    except pd.errors.EmptyDataError:
        raise ValueError(f"{label} file is empty: {csv_file}") from None
    except (pd.errors.ParserError, UnicodeDecodeError) as e:
        raise ValueError(f"{label} file could not be read as a CSV ({csv_file}): {e}") from e

    if df.empty:
        raise ValueError(f"{label} file has a header but no rows: {csv_file}")

    print(LINE)
    print(f"{label} loaded successfully.")
    print(f"Rows    : {len(df):,}")
    print(f"Columns : {len(df.columns)}")
    print(f"Columns : {list(df.columns)}")
    print(LINE + "\n")
    return df

def data_load(raw_data_file):
    return _read_csv(raw_data_file, "Raw data")

# ─────────────────────────────────────────────
# 1b. LOAD PROCESSED DATA (used by the model scripts)
# ─────────────────────────────────────────────
def load_processed(processed_data_file):
    return _read_csv(processed_data_file, "Processed data")