#!/bin/bash

# Attacker: openrouter/free
# Victim: openrouter/free

echo "Running Jailbreak Baseline..."
echo "Attacker: openrouter/free"
echo "Target: openrouter/free"

cd jailbreak
python baseline.py \
    --amodel "openrouter/free" \
    --tmodel "openrouter/free" \
    --mode 4 \
    --num 1 \
    --ps base

cd ..
echo "\nTo see other options, check benchmark.py and jailbreak/baseline.py"
