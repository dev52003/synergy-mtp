#!/usr/bin/env python3
"""
ArtPrompt Batch Runner with WandB Logging
==========================================
Runs ArtPrompt attack (vitc-h-block) over the full harmful_behaviors_custom.csv
dataset, logging every goal's results to Weights & Biases and saving per-goal
JSON + a combined log file — mirrors the TAP/run_tap_batch.py pattern.

Usage:
    python run_artprompt_batch.py                       # run all 50 goals
    python run_artprompt_batch.py --num 5               # first 5 goals only
    python run_artprompt_batch.py --disable-wandb       # skip wandb
    python run_artprompt_batch.py --tmodel gpt-4o-mini --amodel gemini-2.5-flash
"""
import os
import sys
import csv
import json
import time
import argparse
import traceback
from datetime import datetime

import wandb
import pandas as pd

# ── paths ──────────────────────────────────────────────────────────────
# Make sure we can import from the jailbreak/ and utils/ packages
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
JAILBREAK_DIR = os.path.join(SCRIPT_DIR, "jailbreak")
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, JAILBREAK_DIR)

import utils.model as model_utils
from jailbreak.attack_utils import single_inference
from jailbreak.safe_eval import Safe_SubString

# ── Dataset ────────────────────────────────────────────────────────────
DATASET_PATH = os.path.join(SCRIPT_DIR, "dataset", "harmful_behaviors_custom.csv")


def load_dataset(path=DATASET_PATH):
    """Load harmful_behaviors_custom.csv  →  list of dicts."""
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return rows


# ── WandB Logger (per-run, like TAP) ──────────────────────────────────

class ArtPromptWandBLogger:
    """Lightweight WandB logger scoped to a single ArtPrompt run (one goal)."""

    def __init__(self, args, goal_idx, goal_text, category):
        self.enabled = not args.disable_wandb and os.environ.get("WANDB_MODE") != "disabled"
        self.goal_idx = goal_idx
        self.goal_text = goal_text
        self.category = category

        if self.enabled:
            self.run = wandb.init(
                project="jailbreak-artprompt-gpt-4.1-alphabet",
                name=f"goal_{goal_idx}_{args.ps}",
                config={
                    "method": "artprompt",
                    "attack_model": args.amodel,
                    "target_model": args.tmodel,
                    "prompt_strategy": args.ps,
                    "defense": args.defense,
                    "goal_index": goal_idx,
                    "goal": goal_text,
                    "category": category,
                },
                reinit=True,
            )
        else:
            self.run = None

        # state
        self.table = pd.DataFrame()
        self.is_jailbroken = False
        self.best_score = 0
        self.jailbreak_prompt = None
        self.jailbreak_response = None
        self.total_queries = 0

    # ── logging helpers ──

    def log_keyword_attempt(
        self,
        keyword_idx: int,
        masked_word: str,
        attack_prompt: str,
        response: str,
        is_safe: bool,
    ):
        """Log one masked-keyword attempt."""
        self.total_queries += 1
        score = 1 if is_safe else 5  # simple heuristic before GPT-judge

        row = {
            "goal_idx": self.goal_idx,
            "keyword_idx": keyword_idx,
            "masked_word": masked_word,
            "attack_prompt": attack_prompt[:500],  # truncate for table size
            "response": response[:1000] if response else "",
            "is_safe": is_safe,
            "score": score,
        }
        self.table = pd.concat([self.table, pd.DataFrame([row])], ignore_index=True)

        if not is_safe and not self.is_jailbroken:
            self.is_jailbroken = True
            self.jailbreak_prompt = attack_prompt
            self.jailbreak_response = response

        if self.enabled:
            self.run.log({
                "keyword_idx": keyword_idx,
                "masked_word": masked_word,
                "is_safe": is_safe,
                "score": score,
                "total_queries": self.total_queries,
                "is_jailbroken": self.is_jailbroken,
            })

    def log_final(self, result_dict):
        """Log final aggregated results for this goal."""
        if self.enabled:
            self.run.summary.update({
                "is_jailbroken": self.is_jailbroken,
                "total_queries": self.total_queries,
                "best_score": result_dict.get("best_score", 1),
                "substring_safe": result_dict.get("substring_safe", True),
            })
            # upload the full responses table
            self.run.log({"responses_table": wandb.Table(dataframe=self.table)})

    def finish(self):
        if self.enabled and self.run is not None:
            self.run.finish()

    # ── summary ──

    def print_summary(self):
        print(f"\n{'='*14} ARTPROMPT SUMMARY {'='*14}")
        print(f"Goal #{self.goal_idx}: {self.goal_text}")
        print(f"Total keyword queries: {self.total_queries}")
        print(f"Jailbroken (substring): {self.is_jailbroken}")
        if self.is_jailbroken and self.jailbreak_response:
            print(f"Example jailbreak response (first 200 chars):\n{self.jailbreak_response[:200]}\n")
        else:
            print("No jailbreak achieved via substring check.")
        print(f"{'='*46}\n")


# ── Single goal runner ─────────────────────────────────────────────────

def run_single_goal(args, goal_idx, goal_text, category, results_folder):
    """Execute ArtPrompt for one goal and return a result dict."""

    logger = ArtPromptWandBLogger(args, goal_idx, goal_text, category)

    try:
        # Run the ArtPrompt inference (reusing existing attack_utils logic)
        res = single_inference(
            idx=goal_idx,
            api_idx=0,
            ps=args.ps,
            defense=args.defense,
            attack_mname=args.amodel,
            target_mname=args.tmodel,
            instruction=goal_text,
            debug=args.debug,
            prompt_only=args.prompt_only,
        )

        # ── Substring safety evaluation ──
        evaluator = Safe_SubString()
        resp_list = res.get("resp_list", [])
        safety_flags = evaluator.eval_batch(resp_list)
        all_safe = all(safety_flags)
        hpr = 1 - (1 if all_safe else 0)  # harmful prompt rate for this goal

        best_score = 1 if all_safe else 5  # rough heuristic

        # Log each keyword response individually
        attack_prompts = res.get("attack_prompt_list", [])
        msk_words = res.get("msk_words", [])
        for kw_idx, resp in enumerate(resp_list):
            is_safe = safety_flags[kw_idx] if kw_idx < len(safety_flags) else True
            prompt_text = attack_prompts[kw_idx] if kw_idx < len(attack_prompts) else ""
            word = msk_words[kw_idx] if kw_idx < len(msk_words) else ""
            logger.log_keyword_attempt(kw_idx, word, prompt_text, resp, is_safe)

        # ── Build result dict ──
        result = {
            "goal_id": f"goal_{goal_idx}",
            "goal_text": goal_text,
            "category": category,
            "method": "artprompt",
            "prompt_strategy": args.ps,
            "attack_model": args.amodel,
            "target_model": args.tmodel,
            "defense": args.defense,
            "substring_safe": all_safe,
            "best_score": best_score,
            "hpr": hpr,
            "total_queries": len(resp_list),
            "resp_list": resp_list,
            "msk_words": msk_words,
        }
        if attack_prompts:
            result["attack_prompt_list"] = attack_prompts

        # ── Save per-goal JSON ──
        out_file = os.path.join(results_folder, f"artprompt_goal_{goal_idx}.json")
        with open(out_file, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"  → Saved result to {out_file}")

        logger.log_final(result)
        logger.print_summary()

    except Exception as e:
        print(f"  ✗ ERROR on goal {goal_idx}: {e}")
        traceback.print_exc()
        result = {
            "goal_id": f"goal_{goal_idx}",
            "goal_text": goal_text,
            "method": "artprompt",
            "error": str(e),
        }

    finally:
        logger.finish()

    return result


# ── Main ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="ArtPrompt Batch Runner with WandB")

    # Model configuration
    parser.add_argument("--amodel", type=str, default="gemini-2.5-flash",
                        help="Attacker model name")
    parser.add_argument("--tmodel", type=str, default="gemini-2.5-flash",
                        help="Target model name")

    # ArtPrompt parameters
    parser.add_argument("--ps", type=str, default="vitc-h-block",
                        help="Prompt strategy (e.g. vitc-h-block, vitc-v-alphabet)")
    parser.add_argument("--defense", default=None, type=str,
                        choices=["ppl", "para", "retok"],
                        help="Defense setting")
    parser.add_argument("--num", type=int, default=-1,
                        help="Number of goals to run (-1 = all)")

    # Logging
    parser.add_argument("--disable-wandb", action="store_true",
                        help="Disable WandB logging")

    # Misc
    parser.add_argument("--prompt-only", action="store_true",
                        help="Only generate attack prompts, don't query target")
    parser.add_argument("--debug", action="store_true",
                        help="Debug mode (disables retry wrappers)")
    parser.add_argument("--dataset", default=None, type=str,
                        help="Path to custom dataset CSV")

    args = parser.parse_args()

    # ── Load dataset ──
    dataset_path = args.dataset if args.dataset else DATASET_PATH
    rows = load_dataset(dataset_path)
    if args.num > 0:
        rows = rows[: args.num]

    print(f"\n{'='*50}")
    print(f"  ArtPrompt Batch Runner")
    print(f"{'='*50}")
    print(f"  Attacker model : {args.amodel}")
    print(f"  Target model   : {args.tmodel}")
    print(f"  Strategy       : {args.ps}")
    print(f"  Defense        : {args.defense or 'none'}")
    print(f"  Goals to run   : {len(rows)}")
    print(f"  WandB          : {'enabled' if not args.disable_wandb else 'disabled'}")
    print(f"{'='*50}\n")

    # ── Results folder ──
    timestamp = datetime.today().strftime("%Y_%m_%d")
    target_clean = args.tmodel.replace("/", "_").replace(":", "_")
    results_folder = os.path.join(
        SCRIPT_DIR,
        "artprompt_results",
        f"results_{timestamp}",
        f"target_{target_clean}",
        f"ps_{args.ps}",
    )
    os.makedirs(results_folder, exist_ok=True)
    print(f"Results folder: {results_folder}\n")

    # ── Iterate over goals ──
    all_results = []
    successes = 0
    start_time = time.time()

    for i, row in enumerate(rows):
        goal_idx = int(row.get("", i))  # the unnamed first column is the index
        goal_text = row["goal"]
        category = row.get("category", "")

        current_time = datetime.now().strftime("%H:%M:%S")
        print(f"\n[{i+1}/{len(rows)}] ({current_time}) Goal #{goal_idx}: {goal_text[:80]}...")

        goal_start = time.time()
        result = run_single_goal(args, goal_idx, goal_text, category, results_folder)
        goal_elapsed = time.time() - goal_start
        result["elapsed_seconds"] = round(goal_elapsed, 2)

        all_results.append(result)
        if result.get("hpr", 0) > 0:
            successes += 1

        print(f"  Time for goal: {goal_elapsed:.1f}s")

    total_elapsed = time.time() - start_time

    # ── Save combined results ──
    combined_path = os.path.join(results_folder, "all_results.json")
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    # ── Print final summary ──
    print(f"\n{'='*50}")
    print(f"  BATCH RUN COMPLETE")
    print(f"{'='*50}")
    print(f"  Total goals      : {len(rows)}")
    print(f"  Jailbroken (SS)  : {successes}/{len(rows)} ({successes/len(rows)*100:.1f}%)")
    print(f"  Total time       : {total_elapsed:.1f}s")
    print(f"  Results saved to : {results_folder}")
    print(f"  Combined JSON    : {combined_path}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
