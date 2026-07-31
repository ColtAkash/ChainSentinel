#!/usr/bin/env bash
# Stage and push the ChainSentinel demo to a Hugging Face Space.
#
#   ./deploy/push_to_hf.sh <hf-username> [space-name]
#
# Authenticate first (the token is never passed on the command line, so it does
# not land in your shell history):
#
#   pip install -U "huggingface_hub[cli]"
#   hf auth login
#
# The Space must be created with SDK = Docker. This app builds a React frontend
# and serves it alongside the FastAPI JSON API on port 7860 - the Gradio SDK
# cannot host that.

set -euo pipefail

USER="${1:?usage: push_to_hf.sh <hf-username> [space-name]}"
SPACE="${2:-chainsentinel}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

echo "==> Cloning https://huggingface.co/spaces/$USER/$SPACE"
git clone "https://huggingface.co/spaces/$USER/$SPACE" "$STAGE/space"
cd "$STAGE/space"

echo "==> Staging serving payload"
cp "$REPO_ROOT/deploy/README_hf.md"             README.md
cp "$REPO_ROOT/deploy/Dockerfile.hf"            Dockerfile
cp "$REPO_ROOT/deploy/requirements-serving.txt" .
rm -rf app frontend
cp -r "$REPO_ROOT/app" .
cp -r "$REPO_ROOT/frontend" .
find app frontend -type d \( -name __pycache__ -o -name node_modules -o -name dist \) -prune -exec rm -rf {} + 2>/dev/null || true

# Point the README's source link at this user rather than the placeholder.
sed -i.bak "s|github.com/akashkannan/ChainSentinel|github.com/$USER/ChainSentinel|g" README.md
rm -f README.md.bak

echo "==> Verifying payload"
for required in README.md Dockerfile requirements-serving.txt \
                app/app.py app/api.py app/inference.py \
                app/artifacts/inference.npz app/artifacts/manifest.json \
                frontend/package.json frontend/src/App.tsx; do
    [ -e "$required" ] || { echo "MISSING: $required" >&2; exit 1; }
done
# Guard against ever shipping the dataset or training code.
if find . -path ./.git -prune -o -name 'elliptic_txs*' -print | grep -q .; then
    echo "REFUSING TO PUSH: dataset files present" >&2
    exit 1
fi
echo "    payload $(du -sh . --exclude=.git | cut -f1), $(find app frontend/src -type f | wc -l) source files"

# inference.npz is ~8 MB; LFS keeps the Space repo healthy.
git lfs install --local >/dev/null 2>&1 || true
git lfs track "*.npz" >/dev/null 2>&1 || true
[ -f .gitattributes ] && git add .gitattributes

echo "==> Pushing"
git add -A
if git diff --cached --quiet; then
    echo "    nothing changed; Space already up to date"
    exit 0
fi
git commit -q -m "Deploy ChainSentinel demo (precomputed inference, reverse-edge GraphSAGE)"
git push

echo
echo "Done. Space building at: https://huggingface.co/spaces/$USER/$SPACE"
echo "First build takes a few minutes. Then verify:"
echo "  curl -s https://$USER-$SPACE.hf.space/api/meta"
