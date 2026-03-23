
#!/usr/bin/env python3
import os
import sys
import math
import warnings
import pandas as pd
import re

warnings.simplefilter("ignore", category=FutureWarning)

def human_readable_size(bytes_val: int) -> str:
    if bytes_val is None:
        return "N/A"
    units = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    val = float(bytes_val)
    while val >= 1024 and i < len(units) - 1:
        val /= 1024.0
        i += 1
    return f"{val:.2f} {units[i]}"

def resolve_path(user_input_path: str) -> str:
    """
    Accepts absolute or relative path.
    - Expands ~ to home
    - Converts to absolute based on current working directory
    - Does not follow symlinks aggressively (leave os.path.abspath)
    """
    # Expand user home (~)
    expanded = os.path.expanduser(user_input_path)
    # Make absolute relative to current working directory
    absolute = os.path.abspath(expanded)
    return absolute

def try_read_csv(file_path: str, nrows=None):
    """
    Attempt to read CSV with sensible fallbacks for encoding and bad lines.
    Only uses pandas and built-ins (no external detection libs).
    """
    encodings_to_try = ["utf-8", "utf-8-sig", "latin-1"]
    last_err = None
    for enc in encodings_to_try:
        try:
            df = pd.read_csv(
                file_path,
                encoding=enc,
                low_memory=False,       # better dtype inference
                on_bad_lines="skip",    # skip malformed lines
                nrows=nrows
            )
            return df, enc
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Failed to read CSV after trying encodings {encodings_to_try}. Last error: {last_err}")

def _is_epoch_series(s: pd.Series):
    """
    Detect if a series is likely epoch timestamps (int/str of digits).
    Returns (is_epoch, unit) where unit is 's' or 'ms' or None.
    """
    # Strip whitespace for object types
    s_obj = s.astype(str).str.strip()
    # Must be mostly digits (allow empty/NaN)
    digit_ratio = (s_obj.str.fullmatch(r"\d+").fillna(False)).mean()
    if digit_ratio < 0.7:  # require 70% digits
        return False, None

    # Convert to float for range checks
    try:
        vals = pd.to_numeric(s_obj, errors="coerce")
        # Use non-null sample
        vals = vals.dropna()
        if len(vals) == 0:
            return False, None
        # Check reasonable UNIX ranges
        # Seconds since 1970: typically around 1e9 to 2e9 for modern datasets
        # Milliseconds since 1970: around 1e12 to 2e12
        median = vals.median()
        if 5e8 <= median <= 5e9:
            return True, "s"
        if 5e10 <= median <= 5e13:
            return True, "ms"
        return False, None
    except Exception:
        return False, None

def _guess_datetime_format(sample_values):
    """
    Try to guess a consistent datetime format string from sample strings.
    Returns a str format for pd.to_datetime or None.
    """
    # Common formats (add/remove as needed)
    candidate_formats = [
        # ISO-like
        "%Y-%m-%d",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y/%m/%d",
        "%Y/%m/%d %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S.%f",
        # Day-first
        "%d-%m-%Y",
        "%d-%m-%Y %H:%M",
        "%d-%m-%Y %H:%M:%S",
        "%d/%m/%Y",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y %H:%M:%S",
        # Month-first (US)
        "%m/%d/%Y",
        "%m/%d/%Y %H:%M",
        "%m/%d/%Y %H:%M:%S",
        # Compact
        "%Y%m%d",
        "%Y%m%d%H%M%S",
        # ISO with T and Z
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S.%fZ",
    ]

    # Clean sample
    samples = [x for x in sample_values if isinstance(x, str) and x.strip() != ""]
    if not samples:
        return None

    # If samples include timezone offset (e.g., +09:00), pd.to_datetime can parse it
    # but strptime format would be "%z". Add variants dynamically if detected.
    has_tz = any(re.search(r"[+-]\d{2}:?\d{2}$", s.strip()) for s in samples)
    if has_tz:
        candidate_formats.extend([
            "%Y-%m-%d %H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%S.%f%z",
        ])

    # Try each candidate; require high success ratio
    for fmt in candidate_formats:
        try:
            parsed = pd.to_datetime(pd.Series(samples), format=fmt, errors="coerce")
            ok_ratio = parsed.notna().mean()
            if ok_ratio >= 0.9:  # 90% of sample must parse
                return fmt
        except Exception:
            continue

    return None


import warnings
import pandas as pd

def _safe_to_datetime_noformat(series: pd.Series):
    """
    Fallback parse without specifying a format, but suppress the noisy inference warning
    locally and use cache=True for speed.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Could not infer format, so each element will be parsed individually",
            category=UserWarning,
            module="pandas"
        )
        return pd.to_datetime(series, errors="coerce", cache=True)


def detect_datetime_columns(df: pd.DataFrame, max_unique_ratio=0.9):
    """
    Parse likely datetime columns deterministically when possible.
    - Tries epoch detection ('s' or 'ms')
    - Tries format guessing on sample strings
    - Falls back to pd.to_datetime without format only if needed
    Returns (parsed_map, parsed_ok) where parsed_map[col] is the parsed Series or None.
    """
    parsed = {}
    parsed_ok = []

    for col in df.columns:
        s = df[col]
        # Quickly skip low-cardinality categoricals
        nunique = s.nunique(dropna=True)
        total = len(s)
        if total == 0:
            parsed[col] = None
            continue
        unique_ratio = nunique / max(1, total)
        likely_datetime_name = ("date" in col.lower()) or ("time" in col.lower()) or ("dt" in col.lower())

        # Consider candidates: object-like, string-like, or numeric digits (epoch)
        is_object_like = s.dtype == "object"
        is_string_like = pd.api.types.is_string_dtype(s)
        is_numeric_like = pd.api.types.is_numeric_dtype(s)

        # Heuristic gate
        if not (is_object_like or is_string_like or is_numeric_like or likely_datetime_name):
            parsed[col] = None
            continue
        if unique_ratio < 0.02 and not likely_datetime_name:
            # Likely categorical labels
            parsed[col] = None
            continue

        try:
            # 1) Epoch detection for numeric/digit strings
            if is_numeric_like or (is_object_like and (s.astype(str).str.strip().str.fullmatch(r"\d+").fillna(False).mean() > 0.7)):
                is_epoch, unit = _is_epoch_series(s)
                if is_epoch and unit in ("s", "ms"):
                    # Convert using unit; cache for performance
                    parsed_series = pd.to_datetime(s, unit=unit, errors="coerce", cache=True)
                    if parsed_series.notna().sum() > 0:
                        parsed[col] = parsed_series
                        parsed_ok.append(col)
                        continue  # done

            # 2) Guess a deterministic format from a sample of strings
            sample = s.astype(str).dropna().head(200).tolist()
            guessed_fmt = _guess_datetime_format(sample)

            if guessed_fmt:
                parsed_series = pd.to_datetime(s, format=guessed_fmt, errors="coerce", cache=True)
                if parsed_series.notna().sum() > 0:
                    parsed[col] = parsed_series
                    parsed_ok.append(col)
                    continue  # done

            # 3) Fallback: robust parse without format (may warn; still useful)
            # To reduce the chance of the warning and improve speed, use cache=True.
            parsed_series = _safe_to_datetime_noformat(s)
            if parsed_series.notna().sum() > 0:
                parsed[col] = parsed_series
                parsed_ok.append(col)
            else:
                parsed[col] = None

        except Exception:
            parsed[col] = None
            
    return parsed, parsed_ok

def print_header(title: str):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)

def analyze_csv(user_input_path: str):
    # Resolve to absolute path while allowing relative/home paths
    resolved_path = resolve_path(user_input_path)

    # Validate existence
    if not os.path.exists(resolved_path):
        print(f"[Error] File not found.\n  Input: {user_input_path}\n  Resolved absolute: {resolved_path}")
        sys.exit(1)
    if not os.path.isfile(resolved_path):
        print(f"[Error] Path is not a file.\n  Input: {user_input_path}\n  Resolved absolute: {resolved_path}")
        sys.exit(1)

    # Optional sampling via environment variable (e.g., CSV_ANALYZER_NROWS=50000)
    nrows_env = os.environ.get("CSV_ANALYZER_NROWS")
    nrows = None
    if nrows_env:
        try:
            nrows = int(nrows_env)
            if nrows <= 0:
                nrows = None
        except ValueError:
            nrows = None

    print_header("Load Dataset")
    try:
        df, used_encoding = try_read_csv(resolved_path, nrows=nrows)
        print(f"Input path: {user_input_path}")
        print(f"Resolved absolute path: {resolved_path}")
        print(f"Encoding used: {used_encoding}")
        print(f"Rows loaded: {len(df)} (sampling nrows={nrows})")
        print(f"Columns: {len(df.columns)}")
    except Exception as e:
        print(f"[Error] Failed to load CSV: {e}")
        sys.exit(1)

    print_header("Dataset Information")
    print("Shape:", df.shape)
    print("\nColumns:")
    for i, col in enumerate(df.columns):
        print(f"  {i+1:2d}. {col}")
    print("\nDtype per column:")
    print(df.dtypes)

    try:
        mem = df.memory_usage(deep=True).sum()
        print("\nApprox. memory usage:", human_readable_size(mem))
    except Exception:
        print("\nApprox. memory usage: N/A")

    print("\nRaw pandas .info():")
    df.info(verbose=True)

    print_header("Missing Values")
    missing_values = df.isnull().sum()
    missing_pct = (df.isnull().mean() * 100).round(2)
    has_missing = missing_values[missing_values > 0]
    if has_missing.empty:
        print("No missing values detected.")
    else:
        print("Count of missing values (columns with > 0):")
        print(has_missing.sort_values(ascending=False))
        print("\nPercentage of missing values (all columns):")
        print(missing_pct.sort_values(ascending=False))

    print_header("Data Description (describe include='all')")
    try:
        description = df.describe(include="all", datetime_is_numeric=True)
        print(description)
    except Exception as e:
        pass#print(f"[Warn] describe(include='all') failed: {e}")

    print_header("Structured vs Unstructured Columns")
    structured_data = df.select_dtypes(include=["number", "object", "bool", "category"])
    unstructured_data = df.select_dtypes(exclude=["number", "object", "bool", "category"])
    print(f"Structured columns: {list(structured_data.columns)}")
    print(f"Unstructured columns: {list(unstructured_data.columns)}")

    if len(structured_data) > 10:
        print("\nSample of Structured Data (5 rows):")
        print(structured_data.sample(5, random_state=42))
    else:
        print("\nAll Structured Data:")
        print(structured_data)

    print_header("Numerical Columns Summary")
    numerical_cols = structured_data.select_dtypes(include="number")
    if numerical_cols.shape[1] == 0:
        print("No numerical columns found.")
    else:
        for col in numerical_cols.columns:
            s = numerical_cols[col]
            print(f"\nColumn: {col}")
            try:
                print(f"  Count: {int(s.count())}")
                print(f"  Min: {s.min()}")
                print(f"  Max: {s.max()}")
                print(f"  Mean: {s.mean()}")
                print(f"  Std: {s.std(ddof=1)}")
                try:
                    print(f"  Skew: {s.skew()}")
                    print(f"  Kurtosis: {s.kurtosis()}")
                except Exception:
                    print("  Skew/Kurtosis: N/A")
                try:
                    q1 = s.quantile(0.25)
                    q3 = s.quantile(0.75)
                    iqr = q3 - q1
                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr
                    outlier_count = int(((s < lower) | (s > upper)).sum())
                    print(f"  IQR: {iqr} | Outliers (±1.5*IQR): {outlier_count}")
                except Exception:
                    print("  Outliers (IQR): N/A")
            except Exception as e:
                print(f"  [Warn] Summary failed: {e}")

    print_header("Categorical Columns Summary")
    categorical_cols = structured_data.select_dtypes(include=["object", "category", "bool"])
    if categorical_cols.shape[1] == 0:
        print("No categorical columns found.")
    else:
        for col in categorical_cols.columns:
            s = categorical_cols[col]
            print(f"\nColumn: {col}")
            try:
                nunique = s.nunique(dropna=True)
                print(f"  Unique Values: {nunique}")
                vc = s.value_counts(dropna=False).head(10)
                print("  Top frequencies (up to 10):")
                print(vc)
            except Exception as e:
                print(f"  [Warn] Frequency summary failed: {e}")

    print_header("Datetime Detection & Coverage")
    parsed_map, parsed_ok = detect_datetime_columns(df)
    if not parsed_ok:
        print("No probable datetime columns detected.")
    else:
        for col in parsed_ok:
            s = parsed_map[col]
            if s is None:
                continue
            try:
                min_dt = s.min()
                max_dt = s.max()
                non_na = s.notna().sum()
                print(f"\nColumn: {col}")
                print(f"  Non-NA parsed count: {non_na}")
                print(f"  Min datetime: {min_dt}")
                print(f"  Max datetime: {max_dt}")
                try:
                    monotonic = s.is_monotonic_increasing or s.is_monotonic_decreasing
                    print(f"  Monotonic series: {monotonic}")
                except Exception:
                    print("  Monotonic series: N/A")
            except Exception as e:
                print(f"  [Warn] Datetime coverage failed for {col}: {e}")

    print_header("Duplicate Rows")
    try:
        dup_count = int(df.duplicated().sum())
        print(f"Duplicate row count: {dup_count}")
    except Exception as e:
        print(f"[Warn] Duplicate check failed: {e}")

    print_header("Correlation (Numerical Columns)")
    try:
        if numerical_cols.shape[1] >= 2:
            corr = numerical_cols.corr(numeric_only=True)
            print(corr)
        else:
            print("Not enough numerical columns for correlation.")
    except Exception as e:
        print(f"[Warn] Correlation failed: {e}")

    print_header("Potential Visualization Dimensions")
    potential_plot_dimensions = {
        "Numerical": list(numerical_cols.columns),
        "Categorical": list(categorical_cols.columns),
        "Datetime": parsed_ok
    }
    print(potential_plot_dimensions)

    print_header("Done")

def main():
    if len(sys.argv) != 2:
        print("Usage: python csv_analyzer.py /path/to/file.csv")
        print("  - Path may be absolute, relative (e.g., ./data/file.csv), or ~-expanded (e.g., ~/file.csv)")
        sys.exit(1)
    user_input_path = sys.argv[1]
    analyze_csv(user_input_path)

if __name__ == "__main__":
    main()
