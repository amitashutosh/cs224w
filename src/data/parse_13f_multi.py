"""
src/data/parse_13f_multi.py

Multi-Quarter SEC Form 13F Ingestion & 45-Day Statutory Lag Alignment:
1. Discovers all quarterly Form 13F bulk archives (2014-2024) from SEC EDGAR.
2. Streams/extracts each archive in a temporary directory (avoiding 10+ GB disk bloat).
3. Applies passive-manager exclusion + position concentration weighting (>= 1.0% AUM).
4. Computes concentration-weighted Jaccard matrix A_own_q (472 x 472) per quarter.
5. Computes statutory effective_date = period_end + 45 days for strict point-in-time causality.
6. Saves consolidated quarterly tensor bundle to data/A_own_quarterly.pt.
"""

import io
import os
import re
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.parse_13f_pilot import (
    PASSIVE_MANAGER_NAME_PATTERNS,
    discover_live_sec_13f_urls,
    fetch_url_bytes,
    find_extracted_files,
    get_sec_ticker_mapping,
    load_submission_table,
)
from src.data.price_loader import SP500PricePipeline

QUARTERLY_CACHE_DIR = "data/sec_13f_quarterly_cache"
OUTPUT_QUARTERLY_PATH = "data/A_own_quarterly.pt"


def extract_quarter_matrix(
    target_dir: str,
    tickers: List[str],
    title_to_ticker: Dict[str, str],
    root_to_ticker: Dict[str, str],
    conc_threshold: float = 0.01,
) -> Optional[Tuple[str, str, torch.Tensor]]:
    """
    Parses a single extracted SEC 13F directory into (period_end_iso, effective_date_iso, A_own).
    """
    info_path, sub_path = find_extracted_files(target_dir)
    if not info_path or not sub_path:
        return None

    df_sub = load_submission_table(sub_path)

    # Determine modal PERIODOFREPORT from SUBMISSION.tsv
    sample_sub = pd.read_csv(sub_path, sep="\t", nrows=5)
    period_col = next((c for c in sample_sub.columns if "PERIOD" in c.upper()), None)
    if period_col is None:
        return None
    periods_raw = pd.read_csv(sub_path, sep="\t", usecols=[period_col], dtype=str)[period_col]
    parsed_periods = pd.to_datetime(periods_raw, format="mixed", errors="coerce").dropna()
    if parsed_periods.empty:
        return None
    period_end = parsed_periods.mode().iloc[0]
    effective_date = period_end + pd.Timedelta(days=45)

    # Read INFOTABLE columns
    sample_info = pd.read_csv(info_path, sep="\t", nrows=5)
    info_cols = sample_info.columns.tolist()
    acc_col = next((c for c in info_cols if "ACCESSION" in c.upper()), info_cols[0])
    issuer_col = next((c for c in info_cols if any(k in c.upper() for k in ["ISSUER", "NAME"])), None)
    value_col = next((c for c in info_cols if "VALUE" in c.upper()), None)
    if not issuer_col:
        return None

    read_cols = [acc_col, issuer_col] + ([value_col] if value_col else [])
    acc_total_value: Dict[str, float] = {}
    chunk_list = []

    for chunk in pd.read_csv(info_path, sep="\t", usecols=read_cols, chunksize=150000, low_memory=False):
        if value_col and value_col in chunk.columns:
            chunk_vals = pd.to_numeric(chunk[value_col], errors="coerce").fillna(0.0)
            for acc, val in chunk_vals.groupby(chunk[acc_col]).sum().items():
                acc_total_value[acc] = acc_total_value.get(acc, 0.0) + float(val)

        clean_titles = chunk[issuer_col].fillna("").astype(str).str.upper().str.strip()
        title_roots = clean_titles.str.replace(r"[^A-Z0-9]", "", regex=True).str.slice(0, 10)
        tk = clean_titles.map(title_to_ticker)
        unmatched = tk.isna()
        tk.loc[unmatched] = title_roots.loc[unmatched].map(root_to_ticker)
        chunk["ticker"] = tk

        matched = chunk[chunk["ticker"].notna()].copy()
        if not matched.empty:
            out = pd.DataFrame(
                {
                    "ACCESSION_NUMBER": matched[acc_col].astype(str),
                    "ticker": matched["ticker"],
                    "VALUE": pd.to_numeric(matched[value_col], errors="coerce").fillna(0.0)
                    if value_col
                    else 1000.0,
                }
            )
            chunk_list.append(out)

    if not chunk_list:
        return None

    df_info = pd.concat(chunk_list, ignore_index=True)
    df_info["TOTAL_13F_AUM"] = df_info["ACCESSION_NUMBER"].map(acc_total_value).fillna(0.0)

    merge_cols = ["ACCESSION_NUMBER", "CIK"] + (["MANAGER_NAME"] if "MANAGER_NAME" in df_sub.columns else [])
    df_merged = df_info.merge(df_sub[merge_cols], on="ACCESSION_NUMBER", how="inner")

    if "MANAGER_NAME" in df_merged.columns:
        passive_regex = "|".join(PASSIVE_MANAGER_NAME_PATTERNS)
        is_passive = df_merged["MANAGER_NAME"].str.upper().str.contains(passive_regex, regex=True, na=False)
        df_merged = df_merged[~is_passive].copy()

    # Note: Pre-2023 13F filings report VALUE in thousands ($1,000s), whereas some 2023+ forms
    # report in dollars; concentration ratio (VALUE / TOTAL_13F_AUM) is scale-invariant!
    df_active = df_merged[df_merged["TOTAL_13F_AUM"] > 0].copy()
    df_active["CONCENTRATION"] = df_active["VALUE"] / df_active["TOTAL_13F_AUM"]
    df_active = df_active[df_active["CONCENTRATION"] >= conc_threshold].copy()

    pivoted = df_active.pivot_table(
        index="CIK",
        columns="ticker",
        values="CONCENTRATION",
        aggfunc="sum",
        fill_value=0.0,
    )
    pivoted = pivoted.reindex(columns=tickers, fill_value=0.0)
    conc_weights = np.clip(pivoted.values.astype(np.float32), 0.0, 1.0)

    n_stocks = len(tickers)
    intersection = np.zeros((n_stocks, n_stocks), dtype=np.float32)
    union = np.zeros((n_stocks, n_stocks), dtype=np.float32)
    for i in range(n_stocks):
        w_i = conc_weights[:, i : i + 1]
        w_sub = conc_weights[:, i:]
        inter_row = np.minimum(w_i, w_sub).sum(axis=0)
        union_row = np.maximum(w_i, w_sub).sum(axis=0)
        intersection[i, i:] = inter_row
        intersection[i:, i] = inter_row
        union[i, i:] = union_row
        union[i:, i] = union_row

    with np.errstate(divide="ignore", invalid="ignore"):
        jaccard_sim = np.where(union > 0, intersection / union, 0.0)
    np.fill_diagonal(jaccard_sim, 1.0)

    return (
        period_end.strftime("%Y-%m-%d"),
        effective_date.strftime("%Y-%m-%d"),
        torch.tensor(jaccard_sim, dtype=torch.float32),
    )


def build_multi_quarter_graphs(
    start_date: str = "2014-06-01",
    end_date: str = "2024-11-01",
    conc_threshold: float = 0.01,
):
    """
    Discovers and processes all SEC Form 13F quarters in [start_date, end_date].
    Caches each quarter to QUARTERLY_CACHE_DIR and saves consolidated bundle to OUTPUT_QUARTERLY_PATH.
    """
    price_pipe = SP500PricePipeline()
    price_pipe.load_raw_data()
    tickers = price_pipe.tickers

    df_sec_tickers = get_sec_ticker_mapping(tickers)
    title_to_ticker = dict(zip(df_sec_tickers["title_clean"], df_sec_tickers["ticker"]))
    root_to_ticker = dict(zip(df_sec_tickers["title_root"], df_sec_tickers["ticker"]))

    os.makedirs(QUARTERLY_CACHE_DIR, exist_ok=True)
    records: List[Dict] = []

    # 1. Always process local Q1 2024 cache if present
    local_q1_dir = "data/sec_13f_2024q1"
    if os.path.exists(local_q1_dir):
        cache_file = os.path.join(QUARTERLY_CACHE_DIR, "2024-03-31.pt")
        if os.path.exists(cache_file):
            records.append(torch.load(cache_file))
        else:
            res = extract_quarter_matrix(local_q1_dir, tickers, title_to_ticker, root_to_ticker, conc_threshold)
            if res is not None:
                p_end, eff_date, mat = res
                rec = {"period_end": p_end, "effective_date": eff_date, "matrix": mat}
                torch.save(rec, os.path.join(QUARTERLY_CACHE_DIR, f"{p_end}.pt"))
                records.append(rec)

    # 2. Discover all SEC 13F zip URLs from EDGAR landing page
    urls = discover_live_sec_13f_urls()
    print(f"Discovered {len(urls)} SEC Form 13F archive URLs.")

    seen_periods = {r["period_end"] for r in records}
    for idx, url in enumerate(urls, 1):
        fname = os.path.basename(url.split("?")[0])
        # Skip archives outside our 2014-2024 dataset horizon before downloading
        years = [int(y) for y in re.findall(r"(20\d{2})", fname)]
        if years and (max(years) < 2014 or min(years) > 2024):
            continue

        print(f"[{idx}/{len(urls)}] Processing {fname}...")
        try:
            zip_bytes = fetch_url_bytes(url)
            with tempfile.TemporaryDirectory() as tmpdir:
                with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                    zf.extractall(tmpdir)
                res = extract_quarter_matrix(tmpdir, tickers, title_to_ticker, root_to_ticker, conc_threshold)
                if res is not None:
                    p_end, eff_date, mat = res
                    if start_date <= p_end <= end_date and p_end not in seen_periods:
                        rec = {"period_end": p_end, "effective_date": eff_date, "matrix": mat}
                        torch.save(rec, os.path.join(QUARTERLY_CACHE_DIR, f"{p_end}.pt"))
                        records.append(rec)
                        seen_periods.add(p_end)
                        print(f"  -> Saved {p_end} (effective {eff_date})")
        except Exception as e:
            print(f"  -> Skipped {fname}: {e}")

    # Load any previously cached quarters in QUARTERLY_CACHE_DIR
    for fn in sorted(os.listdir(QUARTERLY_CACHE_DIR)):
        if fn.endswith(".pt"):
            rec = torch.load(os.path.join(QUARTERLY_CACHE_DIR, fn))
            if rec["period_end"] not in seen_periods and start_date <= rec["period_end"] <= end_date:
                records.append(rec)
                seen_periods.add(rec["period_end"])

    if not records:
        raise RuntimeError("No quarterly 13F graphs were extracted.")

    records.sort(key=lambda r: r["effective_date"])
    bundle = {
        "period_ends": [r["period_end"] for r in records],
        "effective_dates": [r["effective_date"] for r in records],
        "matrices": torch.stack([r["matrix"] for r in records], dim=0),
        "tickers": tickers,
    }
    torch.save(bundle, OUTPUT_QUARTERLY_PATH)
    print(f"\nConsolidated {len(records)} quarters -> {OUTPUT_QUARTERLY_PATH} {bundle['matrices'].shape}")
    return bundle


def align_priors_to_dates(
    target_dates: pd.DatetimeIndex,
    quarterly_path: str = OUTPUT_QUARTERLY_PATH,
    pilot_path: str = "data/A_own_pilot.pt",
    num_stocks: int = 472,
) -> Tuple[torch.Tensor, List[int]]:
    """
    Maps each sample date to the most recent quarterly A_own whose effective_date <= date
    (enforcing the 45-day statutory SEC reporting lag).
    Returns:
      priors: (Q_avail, N, N) tensor of unique quarterly matrices
      date_to_prior_idx: list of length len(target_dates) indexing into priors
    """
    if os.path.exists(quarterly_path):
        bundle = torch.load(quarterly_path)
        eff_dates = pd.to_datetime(bundle["effective_dates"])
        matrices = bundle["matrices"]  # (Q, N, N)
        # Prepend identity matrix at index 0 for dates before first statutory effective_date
        identity = torch.eye(matrices.shape[1], dtype=matrices.dtype).unsqueeze(0)
        priors = torch.cat([identity, matrices], dim=0)
        indices = []
        for d in pd.to_datetime(target_dates):
            valid = np.where(eff_dates <= d)[0]
            indices.append(int(valid[-1] + 1) if len(valid) > 0 else 0)
        return priors, indices

    # Fallback: single pilot matrix
    if os.path.exists(pilot_path):
        mat = torch.load(pilot_path).unsqueeze(0)
    else:
        mat = torch.eye(num_stocks).unsqueeze(0)
    return mat, [0] * len(target_dates)


if __name__ == "__main__":
    build_multi_quarter_graphs()
