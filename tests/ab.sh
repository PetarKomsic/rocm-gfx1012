#!/usr/bin/env bash
# Fair comparison while the desktop is in use: the versions take turns, then the median.
# tests/ab.sh ROUNDS NAME=path/libggml-hip.so.1 ...     (environment: MODEL, ARGS, BUILD)
P=$(cd "$(dirname "$0")/.." && pwd); n=$1; shift; B=${BUILD:-$P/build/llama-gfx1012}
for v in "$@"; do f=${v#*=}; [ -z "$f" ] || [ -f "$f" ] || { echo "no such file: $v"; exit 1; }; done
for r in $(seq "$n"); do for v in "$@"; do
  LD_PRELOAD=${v#*=} "$P/tests/gpu.sh" 60 "$B/bin/llama-bench" -m "$P/models/${MODEL:-Qwen3-4B-Q4_K_M}.gguf" -ngl 99 -fa on ${ARGS:--p 0 -n 96} -r 1 -o jsonl 2>/dev/null | sed "s/^/${v%%=*} /"
done; done | python3 -I -c '
import sys,json,collections,statistics as s
d=collections.OrderedDict()
for l in sys.stdin:
    k,x=l.split(" ",1)
    if x[0]=="{":
        j=json.loads(x); d.setdefault((k,"tg" if j["n_gen"] else "pp%d"%j["n_prompt"]),[]).append(j["avg_ts"])
    elif "exit=0" not in x or "no new" not in x: print("WARNING",l.strip())
for (k,t),v in d.items(): print("%-22s %-7s median %7.1f t/s   (%.1f to %.1f, n=%d)"%(k,t,s.median(v),min(v),max(v),len(v)))'
