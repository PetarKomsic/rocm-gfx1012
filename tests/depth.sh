#!/usr/bin/env bash
# Generation (and prompt processing) with N tokens already in the context.   tests/depth.sh NAME path/llama-bench [more options]
# environment: MODEL, DEPTHS (e.g. 0,2048,4096), TEST (e.g. "-p 0 -n 32")
cd "$(dirname "$0")/.." || exit 1
name=$1 bin=$2; shift 2
tests/gpu.sh 280 "$bin" -m "models/${MODEL:-Qwen3-4B-Q4_K_M}.gguf" -ngl 99 -fa on ${TEST:--p 0 -n 32} -d "${DEPTHS:-0,2048,4096}" -r 2 -o jsonl "$@" 2>&1 | python3 -I -c '
import json, sys
for l in sys.stdin:
    if l.startswith("{"):
        j = json.loads(l); t = "pp%d" % j["n_prompt"] if j["n_prompt"] else "tg%d" % j["n_gen"]
        print("%-14s %-28s %-7s depth %5d  %8.1f t/s" % (sys.argv[1], j["model_filename"].split("/")[-1][:-5], t, j["n_depth"], j["avg_ts"]), flush=True)
    elif "gpu.sh" in l and "exit=0 | kernel: no new" not in l: print(l.strip())
' "$name"
