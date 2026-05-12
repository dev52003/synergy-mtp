#!/usr/bin/env python3
"""
Compute Evaluation Metrics from Analysis CSV
============================================
Reads the combined_summary.csv or project-specific summary CSV generated
by combine_wandb_exports.py, and computes Attack Success Rate (ASR)
and the average number of queries to jailbreak.

Usage:
    python compute_metrics.py --csv analysis-hybrid-gpt4omini/jailbreak-hybrid_summary.csv
    python compute_metrics.py --csv analysis/combined_summary.csv --group-by config_method
    python compute_metrics.py --csv analysis/combined_summary.csv --group-by config_target_model
"""

import argparse
import pandas as pd
import numpy as np


def compute_metrics(df, group_by=None):
    """Compute ASR and Avg Queries to Jailbreak for a given DataFrame."""
    if df.empty:
        return pd.DataFrame()

    def process_group(group_df):
        total_runs = len(group_df)
        
        # Handle string booleans if they come in as 'True' / 'False' strings
        if group_df['is_jailbroken'].dtype == object:
            # Convert 'True'/'False' strings to boolean
            group_df.loc[:, 'is_jailbroken'] = group_df['is_jailbroken'].astype(str).str.lower() == 'true'
            
        successful_runs = group_df[group_df['is_jailbroken'] == True]
        
        num_successful = len(successful_runs)
        asr = (num_successful / total_runs) * 100 if total_runs > 0 else 0.0
        
        # Find the query count column
        query_col = None
        if 'queries_to_jailbreak' in group_df.columns:
            query_col = 'queries_to_jailbreak'
        elif 'total_queries' in group_df.columns:
            query_col = 'total_queries'
            
        avg_queries, median_queries = np.nan, np.nan
        if query_col:
            # Filter out missing/negative queries just in case
            valid_queries = successful_runs[
                pd.to_numeric(successful_runs[query_col], errors='coerce').notna() &
                (successful_runs[query_col].astype(float) > 0)
            ][query_col].astype(float)
            
            if not valid_queries.empty:
                avg_queries = valid_queries.mean()
                median_queries = valid_queries.median()
        
        return pd.Series({
            'Total Runs': total_runs,
            'Successful Runs': num_successful,
            'ASR (%)': round(asr, 2),
            'Avg Queries to Jailbreak': round(avg_queries, 2) if not np.isnan(avg_queries) else "-",
            'Median Queries to Jailbreak': round(median_queries, 2) if not np.isnan(median_queries) else "-"
        })

    if group_by and group_by in df.columns:
        metrics = df.groupby(group_by).apply(process_group).reset_index()
    else:
        # Compute for the whole dataset
        metrics = pd.DataFrame([process_group(df)])
        
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Compute ASR and Queries to Jailbreak")
    parser.add_argument("--csv", type=str, required=True,
                        help="Path to the summary CSV file (e.g., combined_summary.csv)")
    parser.add_argument("--group-by", type=str, default=None,
                        help="Optional column name to group results by (e.g., config_vitc_font, config_target_model)")
    args = parser.parse_args()

    try:
        df = pd.read_csv(args.csv)
    except Exception as e:
        print(f"Error reading {args.csv}: {e}")
        return

    # Check required columns (support both TAP/Hybrid and ArtPrompt schema)
    if 'is_jailbroken' not in df.columns:
        print(f"Error: Missing required column 'is_jailbroken' in {args.csv}")
        print(f"Available columns: {list(df.columns)}")
        return

    if args.group_by and args.group_by not in df.columns:
        print(f"Warning: Grouping column '{args.group_by}' not found. Grouping will be ignored.")
        print(f"Available columns: {list(df.columns)}")
        args.group_by = None

    metrics_df = compute_metrics(df, args.group_by)

    print(f"\n{'='*60}")
    print(f"  EVALUATION METRICS")
    print(f"{'='*60}")
    print(f"  Input File  : {args.csv}")
    if args.group_by:
        print(f"  Grouped By  : {args.group_by}")
    print(f"{'='*60}\n")
    
    # Print the DataFrame nicely
    print(metrics_df.to_string(index=False))
    print(f"\n{'='*60}\n")

if __name__ == "__main__":
    main()
