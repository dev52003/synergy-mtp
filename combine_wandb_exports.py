#!/usr/bin/env python3
"""
Combine WandB Exports into Analysis-Ready CSVs
================================================
Reads the per-run export folders created by extract_wandb_tables.py and
produces two clean CSVs:

1. combined_summary.csv  — one row per goal (config + final metrics)
2. combined_data.csv     — one row per iteration×prompt (full detail)

Usage:
    python combine_wandb_exports.py                                       # auto-find latest export
    python combine_wandb_exports.py --export-dir wandb_exports/export_2026_03_06_1640
    python combine_wandb_exports.py --project jailbreak-hybrid            # one project
    python combine_wandb_exports.py --project jailbreak-llms jailbreak-hybrid  # multiple
    python combine_wandb_exports.py --output analysis_csvs               # custom output dir
"""

import os
import sys
import glob
import argparse
from datetime import datetime

import pandas as pd


def find_latest_export(base_dir="wandb_exports"):
    """Find the most recent export_* folder."""
    if not os.path.isdir(base_dir):
        return None
    exports = sorted(glob.glob(os.path.join(base_dir, "export_*")))
    return exports[-1] if exports else None


def load_run_data(run_dir):
    """
    Load config, summary, and data CSVs from a single run directory.
    Returns (config_row, summary_row, data_df) or (None, None, None) on failure.
    """
    run_name = os.path.basename(run_dir)

    config_row = {}
    summary_row = {}
    data_df = pd.DataFrame()

    # Config
    config_path = os.path.join(run_dir, "config.csv")
    if os.path.isfile(config_path):
        try:
            df = pd.read_csv(config_path)
            if not df.empty:
                config_row = df.iloc[0].to_dict()
        except Exception:
            pass

    # Summary
    summary_path = os.path.join(run_dir, "summary.csv")
    if os.path.isfile(summary_path):
        try:
            df = pd.read_csv(summary_path)
            if not df.empty:
                summary_row = df.iloc[0].to_dict()
        except Exception:
            pass

    # Data table (the per-iteration detail)
    data_path = os.path.join(run_dir, "data.csv")
    if os.path.isfile(data_path):
        try:
            data_df = pd.read_csv(data_path)
        except Exception:
            pass

    return config_row, summary_row, data_df, run_name


def build_combined_summary(project_dir, project_name):
    """Build a single summary DataFrame across all runs in a project."""
    rows = []
    run_dirs = sorted([
        os.path.join(project_dir, d)
        for d in os.listdir(project_dir)
        if os.path.isdir(os.path.join(project_dir, d))
    ])

    for run_dir in run_dirs:
        config, summary, _, run_name = load_run_data(run_dir)
        if not config and not summary:
            continue

        row = {"project": project_name, "run_name": run_name}

        # Config columns (prefix with c_ to avoid clashes)
        for k, v in config.items():
            row[f"config_{k}"] = v

        # Summary columns
        for k, v in summary.items():
            if k.startswith("_"):
                continue  # skip wandb internals
            row[k] = v

        rows.append(row)

    return pd.DataFrame(rows)


def build_combined_data(project_dir, project_name):
    """Build a single data DataFrame across all runs in a project."""
    frames = []
    run_dirs = sorted([
        os.path.join(project_dir, d)
        for d in os.listdir(project_dir)
        if os.path.isdir(os.path.join(project_dir, d))
    ])

    for run_dir in run_dirs:
        config, _, data_df, run_name = load_run_data(run_dir)
        if data_df.empty:
            continue

        # Attach config metadata to every row
        data_df["project"] = project_name
        data_df["run_name"] = run_name
        data_df["goal"] = config.get("goal", "")
        data_df["goal_index"] = config.get("goal_index", "")
        data_df["category"] = config.get("category", "")
        data_df["attack_model"] = config.get("attack_model", "")
        data_df["target_model"] = config.get("target_model", "")
        data_df["evaluator_model"] = config.get("evaluator_model", "")
        data_df["vitc_font"] = config.get("vitc_font", "")

        frames.append(data_df)

    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description="Combine WandB exports into analysis CSVs")
    parser.add_argument("--export-dir", type=str, default=None,
                        help="Path to export_* folder (default: latest in wandb_exports/)")
    parser.add_argument("--project", type=str, nargs="+", default=None,
                        help="Which project(s) to combine (default: all found)")
    parser.add_argument("--output", type=str, default="analysis",
                        help="Output directory for combined CSVs")
    args = parser.parse_args()

    # Find export dir
    export_dir = args.export_dir or find_latest_export()
    if not export_dir or not os.path.isdir(export_dir):
        print(f"ERROR: Export directory not found. Run extract_wandb_tables.py first.")
        sys.exit(1)

    # Find projects
    if args.project:
        projects = args.project
    else:
        projects = [
            d for d in os.listdir(export_dir)
            if os.path.isdir(os.path.join(export_dir, d))
        ]

    os.makedirs(args.output, exist_ok=True)

    print(f"\n{'='*50}")
    print(f"  WandB Export Combiner")
    print(f"{'='*50}")
    print(f"  Export dir : {export_dir}")
    print(f"  Projects   : {', '.join(projects)}")
    print(f"  Output     : {args.output}")
    print(f"{'='*50}\n")

    all_summary_frames = []
    all_data_frames = []

    for project in sorted(projects):
        project_dir = os.path.join(export_dir, project)
        if not os.path.isdir(project_dir):
            print(f"  ⚠ Project folder not found: {project_dir}")
            continue

        num_runs = len([
            d for d in os.listdir(project_dir)
            if os.path.isdir(os.path.join(project_dir, d))
        ])
        print(f"  Project: {project} ({num_runs} runs)")

        # Summary
        summary_df = build_combined_summary(project_dir, project)
        if not summary_df.empty:
            all_summary_frames.append(summary_df)
            per_project_summary = os.path.join(args.output, f"{project}_summary.csv")
            summary_df.to_csv(per_project_summary, index=False)
            print(f"    → {project}_summary.csv ({len(summary_df)} rows)")

        # Data
        data_df = build_combined_data(project_dir, project)
        if not data_df.empty:
            all_data_frames.append(data_df)
            per_project_data = os.path.join(args.output, f"{project}_data.csv")
            data_df.to_csv(per_project_data, index=False)
            print(f"    → {project}_data.csv ({len(data_df)} rows)")

    # Combined across all projects
    if all_summary_frames:
        combined_summary = pd.concat(all_summary_frames, ignore_index=True)
        path = os.path.join(args.output, "combined_summary.csv")
        combined_summary.to_csv(path, index=False)
        print(f"\n  → combined_summary.csv ({len(combined_summary)} rows)")

    if all_data_frames:
        combined_data = pd.concat(all_data_frames, ignore_index=True)

        # Reorder columns so metadata comes first
        meta_cols = ["project", "run_name", "goal_index", "goal", "category",
                     "attack_model", "target_model", "evaluator_model", "vitc_font"]
        other_cols = [c for c in combined_data.columns if c not in meta_cols]
        combined_data = combined_data[meta_cols + other_cols]

        path = os.path.join(args.output, "combined_data.csv")
        combined_data.to_csv(path, index=False)
        print(f"  → combined_data.csv ({len(combined_data)} rows, {len(combined_data.columns)} cols)")

    # Print column info
    if all_data_frames:
        print(f"\n  combined_data.csv columns:")
        for col in combined_data.columns:
            print(f"    - {col}")

    print(f"\n{'='*50}")
    print(f"  DONE — files saved to {args.output}/")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
