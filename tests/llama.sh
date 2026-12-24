#!/usr/bin/env bash
# Runs llama-bench on both models and prints the median tokens/s.   tests/llama.sh NAME path/to/llama-bench [more options]
cd "$(dirname "$0")/.." || exit 1
name=$1 bin=$2; shift 2
for m in Qwen3-4B-Q4_K_M Qwen2.5-7B-Instruct-Q4_K_M; do
    tests/gpu.sh 500 "$bin" -m models/$m.gguf -ngl 99 -fa on -p 512,2048 -n 128 -r 5 -o jsonl "$@" 2>&1 | tee -a "logs/llama-$name.big" |
        python3 -I -c '
import json, statistics, sys
for line in sys.stdin:
    if line.startswith("{"):
        j = json.loads(line)
        test = "pp%d" % j["n_prompt"] if j["n_prompt"] else "tg%d" % j["n_gen"]
        s = j["samples_ts"]
        print(f"{sys.argv[1]:16s} {sys.argv[2]:28s} {test:7s} {statistics.median(s):8.1f} t/s   (min {min(s):.1f}, max {max(s):.1f})", flush=True)
    elif "rror" in line or "gpu.sh" in line and "exit=0 | kernel: no new" not in line:
        print(line.strip())
' "$name" "$m"
done
