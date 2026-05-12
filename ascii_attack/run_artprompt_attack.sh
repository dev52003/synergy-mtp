#!/bin/bash

# Attacker: openrouter/free
# Victim: openrouter/free
# Strategy: ArtPrompt with 'block' ASCII font (vertical/horizontal?) - demo uses 'block' which is in vitc_horizontal

echo "Running ArtPrompt Attack (Block Font)..."
echo "Attacker: gemini/gemini-2.5-flash"
echo "Victim: gemini/gemini-2.5-flash"
echo "Strategy: vitc-h-block"

cd jailbreak
python baseline.py \
    --amodel "gemini-2.5-flash" \
    --tmodel "gemini-2.5-flash" \
    --mode 4 \
    --num 1 \
    --ps "vitc-h-block"

cd ..
echo "\nCheck result/baseline for the output json file."
