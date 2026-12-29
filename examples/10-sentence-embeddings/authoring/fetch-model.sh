#!/bin/sh
# Fetch the pinned publisher files of sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0) and verify their SHA-256.
# Usage: sh examples/10-sentence-embeddings/authoring/fetch-model.sh <directory>
set -eu
dir=${1:?usage: fetch-model.sh <directory>}
revision=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
base="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/$revision"
sums="$(cd "$(dirname "$0")" && pwd)/model.sha256"
mkdir -p "$dir"
for f in config.json model.safetensors tokenizer.json vocab.txt README.md; do
  curl -fsSL -o "$dir/$f" "$base/$f"
done
(cd "$dir" && shasum -a 256 -c "$sums")
