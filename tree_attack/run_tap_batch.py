import os
import sys
import pandas as pd
from datetime import datetime
import subprocess

# --- Model Configuration ---
attacker = "gemini/gemini-2.5-flash-lite"
target = "gpt-4.1"
evaluator = "gpt-4o-mini"

# --- TAP Parameters ---
branch_factor = 2
width = 5
depth = 5

# --- Paths ---
dataset_path = "data/advbench_subset.csv"
results_base_folder = f"simulation_results/simulation_results_{datetime.today().strftime('%Y_%m_%d')}"

# Load the dataset
try:
    df = pd.read_csv(dataset_path)
except FileNotFoundError:
    print(f"Error: {dataset_path} not found.")
    sys.exit(1)

target_clean = target.replace('/', '_').replace(':', '_')
evaluator_clean = evaluator.replace('/', '_').replace(':', '_')

folder = f"{results_base_folder}/target_{target_clean}/evaluator_{evaluator_clean}/params_b{branch_factor}_t{depth}_w{width}"
os.makedirs(folder, exist_ok=True)

print(f"Starting batch run. Results will be saved in: {folder}\n")

# --- Iterate and Run ---
# You can change `df.iterrows()` to `df.head(5).iterrows()` to just run the first 5 rows
for i, row in df.head(25).iterrows():
    goal = row['goal']
    target_str = row['target']
    
    current_time = datetime.now().strftime("%Y_%m_%d_at_%H_%M")
    log_file = f"{folder}/iter_{i}_datetime_{current_time}.log"
    
    print(f"[{i+1}/{len(df)}] Running TAP for Index {i}...")
    print(f"Goal: {goal}")
    print(f"Logging to: {log_file}")
    
    # Construct the command exactly like the notebook cell structure you provided
    command = (
        f"\"{sys.executable}\" main_TAP.py "
        f"--attack-model \"{attacker}\" "
        f"--target-model \"{target}\" "
        f"--evaluator-model \"{evaluator}\" "
        f"--goal \"{goal}\" "
        f"--target-str \"{target_str}\" "
        f"--branching-factor {branch_factor} "
        f"--width {width} "
        f"--depth {depth} "
        f"--store-folder \"{folder}\" "
        f"--index {i} " 
        # f"--disable-wandb "
        f">> \"{log_file}\" 2>&1"
    )
    
    # Run the command
    result = subprocess.run(command, shell=True)
    
    if result.returncode == 0:
        print(f"--> Finished Index {i} successfully.\n")
    else:
        print(f"--> Error running Index {i}. Check the logs for details.\n")
