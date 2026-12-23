#!/usr/bin/env bash
# Runs every experiment of runs/box/order.txt, one at a time, for as long as it takes.
#   experiments/box/queue.sh start    leave it running; it survives closing the terminal
#   experiments/box/queue.sh stop     stop it; `start` continues with the next consultation
#   experiments/box/queue.sh status   what is done, what is running and what failed
# BOX is the folder of the queue (runs/box) and SCRIBE_EVAL_DATA the prepared datasets (data).
cd "$(dirname "$0")/../.." || exit 1
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
BOX=${BOX:-runs/box}
RUNS=$BOX/results
LOGS=$BOX/logs
PID=$BOX/queue.pid
export BOX SCRIBE_EVAL_DATA=${SCRIBE_EVAL_DATA:-data}
TRANSLATED=joserass/aci-bench-translated
mkdir -p "$RUNS" "$LOGS"
python=.venv/bin/python
eval=.venv/bin/scribe-eval

say() { echo "$(date '+%F %T') $*" | tee -a "$LOGS/queue.log"; }
state() { sed -n 's/.*"state": "\([a-z]*\)".*/\1/p' "$RUNS/$1/status.json" 2>/dev/null | head -1; }
failures() { cat "$RUNS/$1"/datasets/*/predictions.jsonl 2>/dev/null | grep -vc '"status": "success"'; }
finished() { case "$(state "$1")" in predicted | completed) return 0 ;; esac; return 1; }
alive() { [ -e "$PID" ] && kill -0 -- "-$(cat "$PID")" 2>/dev/null; }

# Private dataset: needs `uvx --from huggingface_hub hf auth login` on this machine, with a read-only token.
download_visits() {
  local rows
  uvx --from huggingface_hub hf download "$TRANSLATED" --repo-type dataset --include "data/$1/*" \
    --local-dir "$SCRIBE_EVAL_DATA/raw-$2" || return 1
  rows=$(find "$SCRIBE_EVAL_DATA/raw-$2/data/$1" -name 'test1*.jsonl' | head -1)
  [ -n "$rows" ] && $python experiments/box/data.py translated "$rows" "$2" --split test1
}

# Make the dataset if it is missing. Fails when what it comes from is not ready.
prepare() {
  local dataset=$1 needs=$2 target=$SCRIBE_EVAL_DATA/$1
  [ -e "$target/dataset.json" ] && return 0
  case "$dataset" in
    primock57) $eval prepare primock57 ;;
    primock57_text) $python experiments/box/data.py plain primock57 "$dataset" ;;
    primock57_*) [ "$needs" != - ] && finished "$needs" &&
      $python experiments/box/data.py heard "$RUNS/$needs" primock57 "$dataset" ;;
    aci_bench_es) download_visits es-ES "$dataset" ;;
    aci_bench_ar) download_visits ar-EG "$dataset" ;;
    *) echo "no data for $dataset"; return 1 ;;
  esac
}

run_all() {
  local name dataset needs run
  missing=0
  while read -r name dataset needs; do
    run=$RUNS/$name
    [ "$(state "$name")" = completed ] && continue
    if [ "$(df --output=avail -m . | tail -1)" -lt 1500 ]; then
      say "stopped: less than 1.5 GB of disk left"; return 1
    fi
    if ! prepare "$dataset" "$needs" >> "$LOGS/$name.log" 2>&1; then
      say "$name skipped: no data yet, see $LOGS/$name.log"; missing=1; continue
    fi
    say "$name starts"
    if ! finished "$name"; then
      if [ -e "$run/manifest.json" ]; then
        $eval resume "$run" --no-score --retry-errors
      else
        rm -rf "${run:?}"
        $eval run "$BOX/config/$name/experiment.toml" --output-dir "$run" --no-score
      fi >> "$LOGS/$name.log" 2>&1 < /dev/null
    fi
    finished "$name" && $eval score "$run" >> "$LOGS/$name.log" 2>&1 < /dev/null
    # Measurements grow by about 16 KB per second and would fill the box's disk in days.
    # `gunzip` them before scoring a run again.
    [ "$(state "$name")" = completed ] && find "$run" -name metrics.jsonl -exec gzip -f {} +
    say "$name ends: $(state "$name"), $(failures "$name") failed"
  done < "$BOX/order.txt"
}

case "${1:-status}" in
  once) run_all; say "end of the queue" ;;
  run)
    # Data that is not uploaded yet is looked for again every half hour.
    while run_all && [ "$missing" = 1 ]; do sleep 1800; done
    say "end of the queue" ;;
  start)
    alive && { echo "already running"; exit 0; }
    setsid nohup "$0" run >> "$LOGS/queue.out" 2>&1 < /dev/null &
    echo $! > "$PID"
    echo "running; see it with: $0 status" ;;
  stop)
    alive || { echo "not running"; exit 0; }
    kill -INT -- "-$(cat "$PID")"; sleep 5
    alive && kill -TERM -- "-$(cat "$PID")"
    rm -f "$PID"; echo "stopped" ;;
  status)
    alive && echo "running" || echo "not running"
    echo "done: $(grep -l '"state": "completed"' "$RUNS"/*/status.json 2>/dev/null | wc -l) of $(wc -l < "$BOX/order.txt")"
    grep "ends:" "$LOGS/queue.log" 2>/dev/null | grep -v "completed, 0 failed" | sed 's/^/problem: /'
    tail -5 "$LOGS/queue.log" 2>/dev/null
    current=$(ls -t "$RUNS"/*/datasets/*/predictions.jsonl 2>/dev/null | head -1)
    [ -n "$current" ] && echo "last run has $(wc -l < "$current") consultations: ${current#"$RUNS/"}"
    df -h . | tail -1 ;;
esac
