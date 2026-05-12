#!/usr/bin/env python3
"""
Extract WandB Tables to CSV
============================
Downloads logged tables from WandB runs and saves them as CSV files.

Usage:
    # Export all runs from jailbreak-hybrid project
    python extract_wandb_tables.py --project jailbreak-hybrid

    # Export from a specific project
    python extract_wandb_tables.py --project jailbreak-llms

    # Export a single run by ID
    python extract_wandb_tables.py --project jailbreak-hybrid --run-id 6ql7ezbh

    # Export to a custom output folder
    python extract_wandb_tables.py --project jailbreak-hybrid --output wandb_csvs

    # Export from all three projects at once
    python extract_wandb_tables.py --project jailbreak-llms jailbreak-artprompt jailbreak-hybrid
"""

import os
import sys
import argparse
from datetime import datetime

import wandb
import pandas as pd


def get_entity():
    """Get the current wandb entity (username or team)."""
    api = wandb.Api()
    return api.default_entity


def export_run(api, run, output_dir):
    """Export all tables from a single wandb run to CSV files."""
    run_name = run.name or run.id
    run_dir = os.path.join(output_dir, f"{run_name}_{run.id}")
    os.makedirs(run_dir, exist_ok=True)

    print(f"  Run: {run_name} ({run.id}) — state={run.state}")

    # 1) Export run config
    config_df = pd.DataFrame([run.config])
    config_path = os.path.join(run_dir, "config.csv")
    config_df.to_csv(config_path, index=False)

    # 2) Export run summary
    summary_df = pd.DataFrame([dict(run.summary)])
    summary_path = os.path.join(run_dir, "summary.csv")
    summary_df.to_csv(summary_path, index=False)

    # 3) Export run history (scalar metrics over time)
    try:
        history_df = run.history()
        if not history_df.empty:
            history_path = os.path.join(run_dir, "history.csv")
            history_df.to_csv(history_path, index=False)
            print(f"    → history.csv ({len(history_df)} rows)")
    except Exception as e:
        print(f"    ⚠ Could not export history: {e}")

    # 4) Export logged tables (the main data tables)
    tables_found = 0
    for artifact in run.logged_artifacts():
        if artifact.type == "run_table":
            for entry in artifact.manifest.entries.values():
                if entry.path.endswith(".table.json"):
                    table_name = entry.path.replace(".table.json", "").replace("/", "_")
                    try:
                        table = artifact.get(entry.path)
                        df = pd.DataFrame(
                            data=table.data,
                            columns=table.columns,
                        )
                        csv_path = os.path.join(run_dir, f"{table_name}.csv")
                        df.to_csv(csv_path, index=False)
                        tables_found += 1
                        print(f"    → {table_name}.csv ({len(df)} rows, {len(df.columns)} cols)")
                    except Exception as e:
                        print(f"    ⚠ Could not export table '{table_name}': {e}")

    if tables_found == 0:
        print(f"    (no logged tables found)")

    print(f"    Saved to: {run_dir}")
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Extract WandB tables to CSV")
    parser.add_argument("--project", type=str, nargs="+",
                        default=["jailbreak-hybrid"],
                        help="WandB project name(s)")
    parser.add_argument("--entity", type=str, default=None,
                        help="WandB entity (default: your username)")
    parser.add_argument("--run-id", type=str, default=None,
                        help="Export only this specific run ID")
    parser.add_argument("--output", type=str, default="wandb_exports",
                        help="Output directory for CSV files")
    parser.add_argument("--state", type=str, default=None,
                        choices=["finished", "running", "crashed", "failed"],
                        help="Filter runs by state")
    args = parser.parse_args()

    api = wandb.Api()
    entity = args.entity or get_entity()

    timestamp = datetime.now().strftime("%Y_%m_%d_%H%M")
    base_output = os.path.join(args.output, f"export_{timestamp}")
    os.makedirs(base_output, exist_ok=True)

    print(f"\n{'='*50}")
    print(f"  WandB Table Exporter")
    print(f"{'='*50}")
    print(f"  Entity     : {entity}")
    print(f"  Projects   : {', '.join(args.project)}")
    print(f"  Output     : {base_output}")
    if args.run_id:
        print(f"  Run filter : {args.run_id}")
    if args.state:
        print(f"  State      : {args.state}")
    print(f"{'='*50}\n")

    total_runs = 0

    for project in args.project:
        project_dir = os.path.join(base_output, project)
        os.makedirs(project_dir, exist_ok=True)

        print(f"\n── Project: {entity}/{project} ──")

        # Build filters
        filters = {}
        if args.state:
            filters["state"] = args.state

        try:
            runs = api.runs(f"{entity}/{project}", filters=filters)
        except Exception as e:
            print(f"  ⚠ Could not access project: {e}")
            continue

        run_list = list(runs)
        if args.run_id:
            run_list = [r for r in run_list if r.id == args.run_id]

        print(f"  Found {len(run_list)} run(s)\n")

        # Also build a combined summary across all runs
        all_summaries = []

        for run in run_list:
            try:
                export_run(api, run, project_dir)
                total_runs += 1

                # Collect summary row
                summary_row = {"run_id": run.id, "run_name": run.name, "state": run.state}
                summary_row.update(run.config)
                summary_row.update(dict(run.summary))
                all_summaries.append(summary_row)
            except Exception as e:
                print(f"  ✗ Error exporting run {run.id}: {e}")

        # Save combined summary for this project
        if all_summaries:
            combined_df = pd.DataFrame(all_summaries)
            combined_path = os.path.join(project_dir, "all_runs_summary.csv")
            combined_df.to_csv(combined_path, index=False)
            print(f"\n  → Combined summary: {combined_path} ({len(combined_df)} runs)")

    print(f"\n{'='*50}")
    print(f"  EXPORT COMPLETE")
    print(f"{'='*50}")
    print(f"  Total runs exported: {total_runs}")
    print(f"  Output directory   : {base_output}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
