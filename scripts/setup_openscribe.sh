#!/usr/bin/env bash
# Install OpenScribe's Whisper server environment and Node packages, compile its
# packages for Node, link the Whisper small, llama-server, and Bonsai files Scribnic
# downloads, and convert PriMock57. Linux and macOS (Apple Silicon).
#
# Usage: scripts/setup_openscribe.sh [CONSULTATIONS]
#   CONSULTATIONS  How many PriMock57 consultations to convert; all 57 by default.
#
# Environment:
#   OPENSCRIBE_DIR     OpenScribe checkout; ../openscribe by default, cloned at
#                      OPENSCRIBE_COMMIT if missing.
#   OPENSCRIBE_COMMIT  The commit a fresh clone checks out; the one verified here
#                      by default. An existing checkout is used as it is.
#   SCRIBNIC_DIR       Scribnic checkout; ../scribnic by default.
#
# Temporary and OpenScribe-specific: the harness itself knows no scribe. OpenScribe
# needs Node and pnpm on PATH, which this script checks but doesn't install. Its
# Whisper server runs in its own Python 3.12 environment, never in scribe_eval's.
# The models are the ones Scribnic's English workflow uses, so the script asks
# Scribnic to download them. vendor/openscribe/ ends up with links to OpenScribe,
# llama-server, the note model, and a folder holding the Whisper model, which the
# OpenScribe experiments use.
set -euo pipefail

cd "$(dirname "$0")/.."
consultations="${1:-}"
openscribe="${OPENSCRIBE_DIR:-../openscribe}"
commit="${OPENSCRIBE_COMMIT:-f70a8d6665f14932afd9c60d225e917574c49631}"
scribnic="${SCRIBNIC_DIR:-../scribnic}"
model_file="Ternary-Bonsai-2-2B-PQ2_0.gguf"
whisper_file="ggml-small-q8_0.bin"
links="vendor/openscribe"

for tool in uv git node pnpm; do
  if ! command -v "$tool" >/dev/null; then
    echo "$tool is missing. OpenScribe needs Node 18 or later, and pnpm." >&2
    exit 1
  fi
done
if [ ! -d "$scribnic" ]; then
  echo "Scribnic is missing: clone it next to this repository, or set SCRIBNIC_DIR." >&2
  exit 1
fi

if [ ! -d "$openscribe" ]; then
  echo "==> Cloning OpenScribe into $openscribe at $commit"
  git clone https://github.com/sammargolis/OpenScribe.git "$openscribe"
  git -C "$openscribe" checkout --quiet "$commit"
fi
openscribe="$(cd "$openscribe" && pwd)"
if [ "$(git -C "$openscribe" rev-parse HEAD)" != "$commit" ]; then
  echo "Note: $openscribe is not at $commit, the verified commit." >&2
fi

backend="$openscribe/local-only/openscribe-backend"
python="$backend/.venv-backend/bin/python"
echo "==> Installing OpenScribe's Whisper server environment in $backend/.venv-backend"
if [ ! -x "$python" ]; then
  uv venv --python 3.12 "$backend/.venv-backend"
fi
uv pip install --python "$python" -r "$backend/requirements.txt"

# Electron's binary is for the desktop app, which the harness doesn't run.
echo "==> Installing OpenScribe's Node packages and compiling them for Node"
(
  cd "$openscribe"
  ELECTRON_SKIP_BINARY_DOWNLOAD=1 pnpm install --frozen-lockfile
  pnpm build:test
)

if [ -n "${SCRIBNIC_CACHE:-}" ]; then
  cache="$SCRIBNIC_CACHE"
elif [ "$(uname -s)" = "Darwin" ]; then
  cache="$HOME/Library/Caches/scribnic"
else
  cache="${XDG_CACHE_HOME:-$HOME/.cache}/scribnic"
fi
release="$(sed -n 's/^release = "\(.*\)"/\1/p' \
  "$scribnic/src/scribnic/presets/runtimes/llama_cpp_prism.toml")"

# Print the first file with this name under a directory, or nothing.
first_file() {
  find "$1" -name "$2" -type f 2>/dev/null | head -n 1 || true
}

find_assets() {
  server="$(first_file "$cache/runtimes/llama-cpp/$release" llama-server)"
  model="$(first_file "$cache/models" "$model_file")"
  whisper="$(first_file "$cache/models" "$whisper_file")"
}

find_assets
if [ -z "$server" ] || [ -z "$model" ] || [ -z "$whisper" ]; then
  echo "==> Downloading Whisper small, Prism llama-server $release, and $model_file"
  echo "    through Scribnic"
  if [ -d "$scribnic/.venv" ]; then
    uv run --project "$scribnic" --no-sync scribnic setup \
      --workflow whisper_small_q8_0_bonsai
  else
    uv run --project "$scribnic" --no-dev scribnic setup \
      --workflow whisper_small_q8_0_bonsai
  fi
  find_assets
fi
if [ -z "$server" ] || [ -z "$model" ] || [ -z "$whisper" ]; then
  echo "Scribnic's llama-server, $model_file, or $whisper_file is not in $cache." >&2
  exit 1
fi

echo "==> Linking OpenScribe, llama-server, and the models in $links"
mkdir -p "$links/whisper-models"
ln -sfn "$openscribe" "$links/openscribe"
ln -sfn "$server" "$links/llama-server"
ln -sfn "$model" "$links/$model_file"
ln -sfn "$whisper" "$links/whisper-models/$whisper_file"

# OpenScribe adds nothing to scribe_eval's environment. --inexact keeps Scribnic if
# setup_scribnic.sh installed it, and --frozen, as in CI, needs no Scribnic checkout.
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

echo "Done. Try: uv run --no-sync scribe-eval run experiments/primock57/openscribe_smoke.toml"
