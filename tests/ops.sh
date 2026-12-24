#!/usr/bin/env bash
# Accuracy of matrix multiplication in llama.cpp (GPU against CPU).   tests/ops.sh NAME [libggml-hip.so.1]
P=$(cd "$(dirname "$0")/.." && pwd); B=${BUILD:-$P/build/llama-gfx1012}; log="$P/logs/ops-$1.big"
[ -z "$2" ] || [ -f "$2" ] || { echo "no such file: $2"; exit 1; }
LD_PRELOAD=$2 "$P/tests/gpu.sh" 280 "$B/bin/test-backend-ops" test -b ROCm0 -o "${OP:-MUL_MAT}" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' > "$log"
grep -E ': FAIL' "$log" | cut -c1-150 | head -5; echo "$1:" $(grep -E 'tests passed|gpu.sh' "$log")
grep -q "gpu.sh\] exit=0" "$log"   # the exit code of the test, not of these prints
