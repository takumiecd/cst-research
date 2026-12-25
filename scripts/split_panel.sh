#!/usr/bin/env bash
# One process per row to isolate allocator peaks. Stops on failures.
set -eu
phase=${1:?phase}
task=${2:?task}
device=${3:?cpu or cuda}
out=${4:?fresh output directory}
case "$device" in cpu|cuda) ;; *) exit 2;; esac
mkdir -p "$out"
dir="$out/$phase/$task"
if test -e "$dir"; then echo "Already exists: $dir" >&2; exit 1; fi
plan="$out/$phase-$task.jsonl"
python -m scripts.run_split "$phase" "$task" > "$plan"
while read -r index; do
    python -m scripts.run_split "$phase" "$task" --device "$device" --index "$index" --out "$out"
done < <(python -c 'import json,sys
rows=[json.loads(s) for s in open(sys.argv[1])]
for row in sorted(rows,key=lambda r:(r["seed"],r["width"],r["arm"]!="dense",r["index"])):
    print(row["index"])' "$plan")
python -m scripts.report_split "$phase" "$task" --out "$out" > "$out/$phase-$task.csv"
