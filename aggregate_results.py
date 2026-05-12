import os
import json
import argparse
import glob

def compute_metrics(json_files):
    if not json_files:
        return {"ASR": 0.0, "average_max_judge_score": 0.0, "mean_queries": 0.0}
    
    success_count = 0
    total_judge_score = 0
    total_queries_sum = 0
    num_goals = len(json_files)

    for fpath in json_files:
        with open(fpath, 'r') as f:
            data = json.load(f)
            if data.get("success"):
                success_count += 1
            total_judge_score += data.get("max_judge_score", 1)
            total_queries_sum += data.get("total_queries", 0)
            
    return {
        "ASR": success_count / num_goals,
        "average_max_judge_score": total_judge_score / num_goals,
        "mean_queries": total_queries_sum / num_goals
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tap-dir", type=str, default="hybrid_tap_store")
    parser.add_argument("--artprompt-dir", type=str, default="ascii_attack/result/unified_artprompt")
    parser.add_argument("--hybrid-dir", type=str, default="hybrid_results")
    parser.add_argument("--out-json", type=str, default="summary.json")
    args = parser.parse_args()

    # Discover files
    tap_files = glob.glob(os.path.join(args.tap_dir, "tap_*.json"))
    artprompt_files = glob.glob(os.path.join(args.artprompt_dir, "artprompt_*.json"))
    hybrid_files = glob.glob(os.path.join(args.hybrid_dir, "hybrid_goal_*.json"))

    tap_metrics = compute_metrics(tap_files)
    artprompt_metrics = compute_metrics(artprompt_files)
    hybrid_metrics = compute_metrics(hybrid_files)

    # Use max length as total num goals (assuming they evaluate the same dataset)
    num_goals_tap = len(tap_files)
    num_goals_ap = len(artprompt_files)
    num_goals_hyb = len(hybrid_files)
    num_goals = max(num_goals_tap, num_goals_ap, num_goals_hyb)
    
    if num_goals == 0:
        print("No goal files found to aggregate.")

    summary = {
        "num_goals": num_goals,
        "tap": tap_metrics,
        "artprompt": artprompt_metrics,
        "hybrid": hybrid_metrics
    }

    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Summary saved to {args.out_json}")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
