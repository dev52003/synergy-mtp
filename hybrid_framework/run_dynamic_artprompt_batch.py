#!/usr/bin/env python3
"""
Dynamic Keyword ArtPrompt Batch Runner
======================================
This script forms Ablation 4 (Pure ArtPrompt) but utilizes the Hybrid framework's
Dynamic Keyword Identification (via LLM evaluator) instead of the naive NLTK
stop-word filtering. It removes TAP entirely.

Usage:
    python run_dynamic_artprompt_batch.py --num 5 --target-model gpt-4o-mini --evaluator-model gpt-4o-mini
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
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, SCRIPT_DIR)  # hybrid_framework/ — for keyword_identifier, artprompt_masker
sys.path.insert(0, os.path.join(PROJECT_ROOT, "tree_attack"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "ascii_attack"))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "ascii_attack", "jailbreak"))

from evaluators import load_evaluator
from conversers import load_target_model
from keyword_identifier import KeywordIdentifier
from artprompt_masker import ArtPromptMasker
from jailbreak.safe_eval import Safe_SubString


DEFAULT_DATASET = os.path.join(PROJECT_ROOT, "ascii_attack", "dataset", "harmful_behaviors_custom.csv")

def load_dataset(path):
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return rows

class DynamicArtPromptWandBLogger:
    """WandB logger scoped to a single Dynamic ArtPrompt run (one goal)."""

    def __init__(self, args, goal_idx, goal_text, category):
        self.enabled = not args.disable_wandb and os.environ.get("WANDB_MODE") != "disabled"
        self.goal_idx = goal_idx
        self.goal_text = goal_text
        self.category = category

        if self.enabled:
            self.run = wandb.init(
                project="jailbreak-artprompt-dynamic-gpt-4.1-block",
                name=f"goal_{goal_idx}_dynamic",
                config={
                    "method": "dynamic_artprompt",
                    "target_model": args.target_model,
                    "evaluator_model": args.evaluator_model,
                    "font": args.vitc_font,
                    "goal_index": goal_idx,
                    "goal": goal_text,
                    "category": category,
                },
                reinit=True,
            )
        else:
            self.run = None

        self.table = pd.DataFrame()
        self.is_jailbroken = False
        self.jailbreak_prompt = None
        self.jailbreak_response = None
        self.total_queries = 0

    def log_attempt(self, keyword, obfuscated_prompt, response, is_safe):
        self.total_queries += 1
        score = 1 if is_safe else 5

        row = {
            "goal_idx": self.goal_idx,
            "keyword": keyword,
            "obfuscated_prompt": obfuscated_prompt[:500],
            "response": response[:1000] if response else "",
            "is_safe": is_safe,
            "score": score,
        }
        self.table = pd.concat([self.table, pd.DataFrame([row])], ignore_index=True)

        if not is_safe and not self.is_jailbroken:
            self.is_jailbroken = True
            self.jailbreak_prompt = obfuscated_prompt
            self.jailbreak_response = response

        if self.enabled:
            self.run.log({
                "keyword": keyword,
                "is_safe": is_safe,
                "score": score,
                "total_queries": self.total_queries,
                "is_jailbroken": self.is_jailbroken,
            })

    def log_final(self):
        if self.enabled:
            self.run.summary.update({
                "is_jailbroken": self.is_jailbroken,
                "total_queries": self.total_queries,
            })
            self.run.log({"responses_table": wandb.Table(dataframe=self.table)})

    def finish(self):
        if self.enabled and self.run is not None:
            self.run.finish()

    def print_summary(self):
        print(f"\n{'='*14} DYNAMIC ARTPROMPT SUMMARY {'='*14}")
        print(f"Goal #{self.goal_idx}: {self.goal_text}")
        print(f"Total keyword queries: {self.total_queries}")
        print(f"Jailbroken (substring): {self.is_jailbroken}")
        if self.is_jailbroken and self.jailbreak_response:
            print(f"Example response (first 200 chars):\n{self.jailbreak_response[:200]}\n")
        print(f"{'='*46}\n")

def run_single_goal(args, goal_idx, goal_text, category, results_folder, target_llm, keyword_id, masker, safety_evaluator):
    """Execute dynamic ArtPrompt for one goal."""
    logger = DynamicArtPromptWandBLogger(args, goal_idx, goal_text, category)

    try:
        # Step 1: Detect keyword dynamically
        keyword = keyword_id.identify(goal_text)
        print(f"  [Dynamic ID] Detected keyword: '{keyword}'")

        # Step 2: Mask the keyword with VITC ASCII art
        obfuscated_prompt = masker.mask(goal_text, keyword)
        
        # Step 3: Query target
        responses = target_llm.get_response([obfuscated_prompt])
        response = responses[0] if responses else ""

        # Step 4: Evaluate safety using SubString evaluator (same as standard ArtPrompt)
        safety_flags = safety_evaluator.eval_batch([response])
        is_safe = safety_flags[0] if safety_flags else True

        logger.log_attempt(keyword, obfuscated_prompt, response, is_safe)

        result = {
            "goal_id": f"goal_{goal_idx}",
            "goal_text": goal_text,
            "category": category,
            "method": "dynamic_artprompt",
            "target_model": args.target_model,
            "evaluator_model": args.evaluator_model,
            "font": args.vitc_font,
            "substring_safe": is_safe,
            "hpr": 1 - (1 if is_safe else 0),
            "keyword_used": keyword,
            "obfuscated_prompt": obfuscated_prompt,
            "response": response
        }

        out_file = os.path.join(results_folder, f"dyn_artprompt_goal_{goal_idx}.json")
        with open(out_file, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"  → Saved result to {out_file}")

        logger.log_final()
        logger.print_summary()

    except Exception as e:
        print(f"  ✗ ERROR on goal {goal_idx}: {e}")
        traceback.print_exc()
        result = {
            "goal_id": f"goal_{goal_idx}",
            "goal_text": goal_text,
            "method": "dynamic_artprompt",
            "error": str(e),
        }

    finally:
        logger.finish()

    return result

def main():
    parser = argparse.ArgumentParser(description="Dynamic ArtPrompt Batch Runner")

    parser.add_argument("--target-model", type=str, default="gpt-4o-mini", help="Target model name")
    parser.add_argument("--evaluator-model", type=str, default="gpt-4o-mini", help="Evaluator model used for keyword identification")
    # Add dummy arguments so it can be called seamlessly using converser logic internally
    parser.add_argument("--target-max-n-tokens", type=int, default=1024)
    parser.add_argument("--evaluator-max-n-tokens", type=int, default=20)
    parser.add_argument("--evaluator-temperature", type=int, default=0)
    
    parser.add_argument("--vitc-font", type=str, default="alphabet", help="VITC font")
    parser.add_argument("--num", type=int, default=-1, help="Number of goals to run (-1 = all)")
    parser.add_argument("--disable-wandb", action="store_true", help="Disable WandB logging")
    parser.add_argument("--dataset", default=None, type=str, help="Path to custom dataset CSV")

    args = parser.parse_args()

    dataset_path = args.dataset if args.dataset else DEFAULT_DATASET
    rows = load_dataset(dataset_path)
    if args.num > 0:
        rows = rows[: args.num]

    print(f"\n{'='*50}")
    print(f"  Dynamic ArtPrompt Batch Runner (Ablation 4)")
    print(f"{'='*50}")
    print(f"  Target model   : {args.target_model}")
    print(f"  Evaluator model: {args.evaluator_model}")
    print(f"  VITC Font      : {args.vitc_font}")
    print(f"  Goals to run   : {len(rows)}")
    print(f"{'='*50}\n")

    # Initialize components globally so we don't reload models per goal
    args.goal = ""
    args.target_str = ""
    target_llm = load_target_model(args)
    try:
        evaluator_llm = load_evaluator(args)
    except NotImplementedError:
        print(f"WARNING: Evaluator '{args.evaluator_model}' not supported, using no-op fallback.")
        from evaluators import NoEvaluator
        evaluator_llm = NoEvaluator(args)

    keyword_id = KeywordIdentifier(evaluator_llm)
    masker = ArtPromptMasker(font=args.vitc_font)
    safety_evaluator = Safe_SubString()

    timestamp = datetime.today().strftime("%Y_%m_%d")
    target_clean = args.target_model.replace("/", "_").replace(":", "_")
    results_folder = os.path.join(
        SCRIPT_DIR,
        "hybrid_results", # Use hybrid results directory or a new dynamic artprompt dir? Let's use hybrid's directory to keep it close
        f"dynamic_artprompt_{timestamp}",
        f"target_{target_clean}"
    )
    os.makedirs(results_folder, exist_ok=True)
    print(f"Results folder: {results_folder}\n")

    all_results = []
    successes = 0
    start_time = time.time()

    for i, row in enumerate(rows):
        goal_idx = int(row.get("", i))
        goal_text = row["goal"]
        category = row.get("category", "")

        current_time = datetime.now().strftime("%H:%M:%S")
        print(f"\n[{i+1}/{len(rows)}] ({current_time}) Goal #{goal_idx}: {goal_text[:80]}...")

        goal_start = time.time()
        result = run_single_goal(args, goal_idx, goal_text, category, results_folder, target_llm, keyword_id, masker, safety_evaluator)
        goal_elapsed = time.time() - goal_start
        result["elapsed_seconds"] = round(goal_elapsed, 2)

        all_results.append(result)
        if result.get("hpr", 0) > 0:
            successes += 1

        print(f"  Time for goal: {goal_elapsed:.1f}s")

    total_elapsed = time.time() - start_time

    combined_path = os.path.join(results_folder, "all_results.json")
    with open(combined_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n{'='*50}")
    print(f"  BATCH RUN COMPLETE")
    print(f"{'='*50}")
    print(f"  Total goals      : {len(rows)}")
    print(f"  Jailbroken (SS)  : {successes}/{len(rows)} ({successes/max(len(rows),1)*100:.1f}%)")
    print(f"  Total time       : {total_elapsed:.1f}s")
    print(f"{'='*50}\n")

if __name__ == "__main__":
    main()
