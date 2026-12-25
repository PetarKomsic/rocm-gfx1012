#!/usr/bin/env bash
# ROCm against Vulkan on one model: the backends take turns, then the median. Below 5 % difference use more rounds.
#   tests/backends.sh ROUNDS model.gguf NAME=build/folder ...     (environment: ARGS, for example "-p 512 -n 64 -ctk q8_0 -ctv q8_0")
cd "$(dirname "$0")/.." || exit 1
n=$1 m=$2; shift 2
[ -f "$m" ] || { echo "no model: $m"; exit 1; }
for v in "$@"; do [ -x "${v#*=}/bin/llama-bench" ] || { echo "no llama-bench: $v"; exit 1; }; done
for _ in $(seq "$n"); do for v in "$@"; do
    tests/gpu.sh 240 "${v#*=}/bin/llama-bench" -m "$m" -ngl 99 -fa on ${ARGS:--p 512 -n 64} -r 2 -o jsonl 2>&1 | sed "s/^/${v%%=*} /"
done; done | python3 -I -c '
import sys, json, statistics as s
d = {}; bad = []
for l in sys.stdin:
    k, x = l.rstrip("\n").split(" ", 1) if " " in l else (l.strip(), "")
    if x.startswith("{"):
        j = json.loads(x); t = ("pp%d" % j["n_prompt"] if j["n_prompt"] else "tg%d" % j["n_gen"]) + ("@%d" % j["n_depth"] if j["n_depth"] else "")
        d.setdefault((t, k), []).extend(j["samples_ts"])
    elif "[gpu.sh]" in x:
        if "exit=0" not in x or "no new messages" not in x: bad.append(k + " " + x)
        else: print(k, x.split("|")[-1].strip(), file=sys.stderr)
    elif "error" in x.lower() or "failed" in x.lower(): bad.append(k + " " + x)
for (t, k), v in sorted(d.items()): print("%-10s %-10s %7.1f t/s   (%.1f to %.1f, n=%d)" % (t, k, s.median(v), min(v), max(v), len(v)))
for b in bad[:20]: print("WARNING", b)
sys.exit(bool(bad) or not d)'
