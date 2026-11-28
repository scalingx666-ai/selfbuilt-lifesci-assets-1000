#!/bin/bash
set -e
cd /Users/max/codebase/rsi/_selfbuilt_v2
REPO=scalingx666-ai/selfbuilt-lifesci-assets-1000
HF=scalingX/selfbuilt-lifesci-assets-1000

echo "=== GitHub ==="
gh repo create "$REPO" --public -y 2>/dev/null || echo "repo exists"
git init -q
git config user.email "max@example.com"
git config user.name "max"
git add -A
git commit -q -m "Selfbuilt lifesci lab v2: 1000 episodes, 727 assets x 5 robots"
git branch -M main
git remote remove origin 2>/dev/null || true
git remote add origin "https://github.com/$REPO.git"
git push -q -u origin main --force
echo "GitHub done: https://github.com/$REPO"

echo "=== Hugging Face ==="
hf upload "$HF" data ./data --repo-type dataset
hf upload "$HF" lerobot_v2_1000 ./lerobot_v2_1000 --repo-type dataset
hf upload "$HF" README.md ./README.md --repo-type dataset
echo "HF done: https://huggingface.co/datasets/$HF"
