#!/bin/bash

# Attacker: ollama/vicuna:latest
# Victim: ollama/vicuna:latest
# Strategy: ArtPrompt with 'block' ASCII font

echo "Running ArtPrompt Attack with Ollama..."
echo "Attacker: ollama/vicuna:latest"
echo "Target: ollama/vicuna:latest"
echo "Strategy: vitc-h-block"

cd jailbreak
python baseline.py \
    --amodel "ollama/qwen2.5:1.5b" \
    --tmodel "openrouter/free" \
    --mode 4 \
    --num 1 \
    --ps "vitc-h-block"

cd ..
echo "\nCheck result/baseline for the output json file."
