#!/usr/bin/env bash
# Install Open Medical Scribe's server, link the llama-server, Bonsai model,
# whisper.cpp, and Whisper small that Scribnic downloads, and convert PriMock57.
# Linux and macOS (Apple Silicon).
#
# Usage: scripts/setup_open_medical_scribe.sh [CONSULTATIONS]
#   CONSULTATIONS  How many PriMock57 consultations to convert; all 57 by default.
#
# Environment:
#   OPEN_MEDICAL_SCRIBE_DIR  Open Medical Scribe checkout;
#                            ../open-medical-scribe by default, cloned at the
#                            tested commit if missing.
#   SCRIBNIC_DIR             Scribnic checkout; ../scribnic by default.
#
# Temporary and Open Medical Scribe-specific: the harness itself knows no scribe.
# Open Medical Scribe is a Node.js server, so Node 22 or newer must be on PATH;
# this script doesn't install it. Its runtime dependencies are installed without
# install scripts: the pipeline never loads transformers.js, whose ONNX Runtime
# script downloads CUDA binaries on Linux. The models are the ones Scribnic's
# English workflow uses, so the script asks Scribnic to download them, and builds
# whisper.cpp's whisper-cli in Scribnic's whisper.cpp tree if it's missing.
# vendor/open-medical-scribe/ ends up with links to all of them.
set -euo pipefail

cd "$(dirname "$0")/.."
consultations="${1:-}"
scribe="${OPEN_MEDICAL_SCRIBE_DIR:-../open-medical-scribe}"
scribnic="${SCRIBNIC_DIR:-../scribnic}"
tested_commit="559b1e50f2d46be5398eaeb8bbd48c02076ea0d4"
note_model_file="Ternary-Bonsai-2-2B-PQ2_0.gguf"
whisper_model_file="ggml-small-q8_0.bin"
links="vendor/open-medical-scribe"

for tool in uv git node npm cmake; do
  if ! command -v "$tool" >/dev/null; then
    echo "$tool is missing. Node 22 or newer: https://nodejs.org" >&2
    exit 1
  fi
done
node_major="$(node --version | sed 's/^v\([0-9]*\).*/\1/')"
if [ "$node_major" -lt 22 ]; then
  echo "Open Medical Scribe needs Node 22 or newer; found $(node --version)." >&2
  exit 1
fi
if [ ! -d "$scribnic" ]; then
  echo "Scribnic is missing: clone it next to this repository, or set SCRIBNIC_DIR." >&2
  exit 1
fi

if [ ! -d "$scribe" ]; then
  echo "==> Cloning Open Medical Scribe into $scribe at $tested_commit"
  git clone https://github.com/BirgerMoell/open-medical-scribe.git "$scribe"
  git -C "$scribe" checkout --quiet --detach "$tested_commit"
fi
scribe="$(cd "$scribe" && pwd)"
if [ "$(git -C "$scribe" rev-parse HEAD)" != "$tested_commit" ]; then
  echo "Note: $scribe is not at the tested commit $tested_commit." >&2
fi

echo "==> Installing Open Medical Scribe's runtime dependencies"
(cd "$scribe" && npm ci --omit=dev --ignore-scripts --no-audit --no-fund)

if [ -n "${SCRIBNIC_CACHE:-}" ]; then
  cache="$SCRIBNIC_CACHE"
elif [ "$(uname -s)" = "Darwin" ]; then
  cache="$HOME/Library/Caches/scribnic"
else
  cache="${XDG_CACHE_HOME:-$HOME/.cache}/scribnic"
fi
presets="$scribnic/src/scribnic/presets/runtimes"
llama_release="$(sed -n 's/^release = "\(.*\)"/\1/p' "$presets/llama_cpp_prism.toml")"
whisper_release="$(sed -n 's/^release = "\(.*\)"/\1/p' "$presets/whisper_cpp.toml")"
whisper_source="$(sed -n 's/^source_root = "\(.*\)"/\1/p' "$presets/whisper_cpp.toml")"
whisper_runtime="$cache/runtimes/whisper-cpp/$whisper_release"

# Print the first file with this name under a directory, or nothing.
first_file() {
  find "$1" -name "$2" -type f 2>/dev/null | head -n 1 || true
}

find_assets() {
  server="$(first_file "$cache/runtimes/llama-cpp/$llama_release" llama-server)"
  note_model="$(first_file "$cache/models" "$note_model_file")"
  whisper_model="$(first_file "$cache/models" "$whisper_model_file")"
  whisper_cli="$(first_file "$whisper_runtime" whisper-cli)"
}

find_assets
if [ -z "$server" ] || [ -z "$note_model" ] || [ -z "$whisper_model" ] \
  || [ ! -d "$whisper_runtime/$whisper_source" ]; then
  echo "==> Downloading llama-server, Bonsai, whisper.cpp, and Whisper small through Scribnic"
  if [ -d "$scribnic/.venv" ]; then
    uv run --project "$scribnic" --no-sync scribnic setup --workflow whisper_small_q8_0_bonsai
  else
    uv run --project "$scribnic" --no-dev scribnic setup --workflow whisper_small_q8_0_bonsai
  fi
  find_assets
fi
if [ -z "$whisper_cli" ] && [ -d "$whisper_runtime/$whisper_source/build" ]; then
  echo "==> Building whisper-cli in Scribnic's whisper.cpp $whisper_release tree"
  cmake --build "$whisper_runtime/$whisper_source/build" --target whisper-cli --parallel
  find_assets
fi
for asset in server note_model whisper_model whisper_cli; do
  if [ -z "${!asset}" ]; then
    echo "Couldn't find $asset in $cache." >&2
    exit 1
  fi
done

echo "==> Linking Open Medical Scribe and the models in $links"
mkdir -p "$links"
ln -sfn "$scribe" "$links/open-medical-scribe"
ln -sfn "$server" "$links/llama-server"
ln -sfn "$note_model" "$links/$note_model_file"
ln -sfn "$whisper_cli" "$links/whisper-cli"
ln -sfn "$whisper_model" "$links/$whisper_model_file"

# Open Medical Scribe adds nothing to scribe_eval's environment. --inexact keeps
# Scribnic if setup_scribnic.sh installed it, and --frozen needs no Scribnic checkout.
echo "==> Installing scribe_eval"
uv sync --frozen --inexact --no-dev --group checks

if [ -f data/primock57/dataset.json ] && [ -z "$consultations" ]; then
  echo "==> PriMock57 is already converted"
elif [ -n "$consultations" ]; then
  echo "==> Converting PriMock57"
  uv run --no-sync scribe-eval prepare primock57 --limit "$consultations"
else
  echo "==> Converting PriMock57"
  uv run --no-sync scribe-eval prepare primock57
fi

echo "Done. Try: uv run --no-sync scribe-eval run experiments/primock57/open_medical_scribe_smoke.toml"
