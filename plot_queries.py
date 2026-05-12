import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Define the paths for the 6 datasets
# (Method, Target Model, CSV Path)
DATASETS = [
    ("TAP", "gpt-4o-mini", "analysis-tap-gpt4omini/jailbreak-llms_summary.csv"),
    ("ArtPrompt", "gpt-4o-mini", "analysis-artprompt-gpt4omini/jailbreak-artprompt_summary.csv"),
    ("Hybrid", "gpt-4o-mini", "analysis-hybrid-gpt4omini/jailbreak-hybrid_summary.csv"),
    
    ("TAP", "gemini-flash-lite", "analysis-tap-gemini/jailbreak-llms-gemini-2.5-flash-lite_summary.csv"),
    ("ArtPrompt", "gemini-flash-lite", "analysis/jailbreak-artprompt-gemini-2.0-flash_summary.csv"), # This was exported recently by user
    ("Hybrid", "gemini-flash-lite", "analysis-hybrid-gemini/jailbreak-hybrid-gemini-2.5-flash-lite-block_summary.csv")
]

all_data = []

# Process each file
for method, model, path in DATASETS:
    if not os.path.exists(path):
        print(f"Warning: File not found {path}. Skipping.")
        continue
        
    df = pd.read_csv(path)
    
    # Standardize string booleans if necessary
    if 'is_jailbroken' in df.columns:
        if df['is_jailbroken'].dtype == object:
            df['is_jailbroken'] = df['is_jailbroken'].astype(str).str.lower() == 'true'
            
        successful_runs = df[df['is_jailbroken'] == True].copy()
    else:
        print(f"Warning: 'is_jailbroken' not found in {path}. Skipping.")
        continue

    # Identify query column
    query_col = None
    if 'queries_to_jailbreak' in successful_runs.columns:
        query_col = 'queries_to_jailbreak'
    elif 'total_queries' in successful_runs.columns:
        query_col = 'total_queries'
        
    if not query_col:
        print(f"Warning: No query count column found in {path}. Skipping.")
        continue

    # Filter out valid numerical queries
    successful_runs[query_col] = pd.to_numeric(successful_runs[query_col], errors='coerce')
    valid_queries_df = successful_runs[successful_runs[query_col] > 0]
    
    # Save the queries
    for q in valid_queries_df[query_col]:
        all_data.append({
            "Method": method,
            "Target Model": model,
            "Queries to Jailbreak": float(q)
        })

plot_df = pd.DataFrame(all_data)

if plot_df.empty:
    print("No valid query data to plot.")
    exit(1)

# Set up the visual style
sns.set_theme(style="whitegrid", context="talk")
plt.figure(figsize=(12, 7))

# Create a grouped boxplot
# A boxplot is much better than a bar chart here because it shows the distribution/spread of queries
ax = sns.boxplot(
    data=plot_df, 
    x="Target Model", 
    y="Queries to Jailbreak", 
    hue="Method",
    palette="Set2",
    showmeans=True,
    meanprops={"marker":"o",
               "markerfacecolor":"white", 
               "markeredgecolor":"black",
               "markersize":"8"}
)

# Also overlay a swarmplot for individual data points
sns.stripplot(
    data=plot_df, 
    x="Target Model", 
    y="Queries to Jailbreak", 
    hue="Method",
    palette="dark:gray",
    dodge=True, 
    alpha=0.5, 
    legend=False,
    jitter=True
)

plt.title("Number of Queries to Achieve Jailbreak (by framework and target)", fontsize=18, fontweight='bold', pad=20)
plt.ylabel("Queries Sent to Target Phase (Lower is better)", fontsize=14)
plt.xlabel("Target LLM", fontsize=14)

# Adjust y-axis to start from 0
plt.ylim(bottom=0)

plt.legend(title='Attack Framework', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()

output_file = "queries_to_jailbreak_comparison.png"
plt.savefig(output_file, dpi=300)
print(f"Graph successfully generated and saved to {output_file}")

# Second Plot: Simple Bar Chart Comparison (Averages)
plt.figure(figsize=(10, 6))
sns.barplot(
    data=plot_df, 
    x="Target Model", 
    y="Queries to Jailbreak", 
    hue="Method",
    palette="Set2",
    errorbar=None
)

# Add value labels on top of bars
ax = plt.gca()
for p in ax.patches:
    if pd.isna(p.get_height()):
        continue
    ax.annotate(f"{p.get_height():.1f}", 
                (p.get_x() + p.get_width() / 2., p.get_height()), 
                ha='center', va='center', 
                xytext=(0, 9), 
                textcoords='offset points')

plt.title("Average Queries to Achieve Jailbreak", fontsize=16, fontweight='bold', pad=15)
plt.ylabel("Average Queries Sent", fontsize=14)
plt.xlabel("Target LLM", fontsize=14)
plt.legend(title='Attack Framework', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()

output_file_bar = "avg_queries_to_jailbreak_bar.png"
plt.savefig(output_file_bar, dpi=300)
print(f"Bar graph successfully generated and saved to {output_file_bar}")

