import os
from pathlib import Path

import pandas as pd

# --- CONFIGURATION ---
CUTOFF_DATE = "2025-03-31"
REQUIRED_CORE_COLS = ["Date", "pm25", "Temp", "Wind", "Humidity", "Precip"]

# Search these in order; first existing file is used.
INPUT_CANDIDATES = {
    "Beijing": [
        "Data/Beijing_final_datas.csv",
        "mildly_processed_datas/beijing_final_data.csv",
        "Data/Beijing_Ready.csv",
    ],
    "NewDelhi": [
        "Data/Newdelhi_final_datas.csv",
        "mildly_processed_datas/newdelhi_final_data.csv",
        "Data/NewDelhi_Ready.csv",
    ],
    "Kathmandu": [
        "Data/Kathmandu_Training_Merged.csv",
        "Data/Kathmandu_Ready.csv",
    ],
}

OUTPUT_FILES = {
    "Beijing": "Data/Beijing_Ready.csv",
    "NewDelhi": "Data/NewDelhi_Ready.csv",
    "Kathmandu": "Data/Kathmandu_Ready.csv",
}

RENAME_MAP = {
    "date": "Date",
    "T2M": "Temp",
    "WS2M": "Wind",
    "RH2M": "Humidity",
    "PRECTOTCORR": "Precip",
    "PM2.5": "pm25",
}


def resolve_input_path(city_name):
    """Return first available input path for a city."""
    for path in INPUT_CANDIDATES[city_name]:
        if Path(path).exists():
            return path
    return None


def normalize_date_and_columns(df):
    """Normalize key schema names and parse Date safely."""
    df = df.copy()
    df = df.rename(columns=RENAME_MAP)

    # Handle common artifact for Kathmandu_2017_2030_FINAL-like exports
    if "Date" not in df.columns and "Unnamed: 0" in df.columns:
        candidate_dates = pd.to_datetime(df["Unnamed: 0"], errors="coerce", format="mixed")
        if candidate_dates.notna().sum() > 0:
            df["Date"] = candidate_dates

    # Handle generic unnamed PM2.5 second column
    if "pm25" not in df.columns and "0" in df.columns:
        df = df.rename(columns={"0": "pm25"})

    if "Date" not in df.columns:
        raise ValueError("No Date column found after normalization.")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", format="mixed")
    df = df.dropna(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    return df


def clean_and_save(city_name, input_path, output_path):
    print(f"Processing {city_name} from: {input_path}")
    df = pd.read_csv(input_path)
    df = normalize_date_and_columns(df)

    missing_core = [col for col in REQUIRED_CORE_COLS if col not in df.columns]
    if missing_core:
        raise ValueError(
            f"{city_name}: missing required columns {missing_core}. "
            "Please provide a merged training file with meteorology + pm25."
        )

    # Enforce date cutoff for comparable training/testing windows.
    df = df[df["Date"] <= CUTOFF_DATE].copy()

    # Build full daily index to close gaps consistently.
    full_idx = pd.date_range(start=df["Date"].min(), end=CUTOFF_DATE, freq="D")
    df = df.set_index("Date").reindex(full_idx)
    df.index.name = "Date"

    # Interpolate numeric columns on time index, then fill edges.
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    for col in numeric_cols:
        df[col] = df[col].interpolate(method="time")
        df[col] = df[col].bfill().ffill()

    df = df.reset_index().rename(columns={"index": "Date"})

    # Refresh temporal helper columns from authoritative Date values.
    df["YEAR"] = df["Date"].dt.year
    df["DOY"] = df["Date"].dt.dayofyear

    os.makedirs(Path(output_path).parent, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"  Saved: {output_path} (Rows: {len(df)})")


if __name__ == "__main__":
    for city in ["Beijing", "NewDelhi", "Kathmandu"]:
        resolved = resolve_input_path(city)
        if resolved is None:
            raise FileNotFoundError(
                f"{city}: no input found. Checked: {INPUT_CANDIDATES[city]}"
            )
        clean_and_save(city, resolved, OUTPUT_FILES[city])

    print("\nDone. All *_Ready.csv files were regenerated with March 31, 2025 cutoff.")
