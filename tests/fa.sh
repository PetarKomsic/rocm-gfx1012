#!/usr/bin/env bash
# Attention kernel against the CPU, for many shapes and two kinds of mask.
# tests/fa.sh [OLD/libggml-hip.so.1]     with an old library it also prints the times side by side
P=$(cd "$(dirname "$0")/.." && pwd); B=$P/build/llama-gfx1012/bin; d=$P/build/fa-shapes; mkdir -p "$d/cache"
[ -z "$1" ] || [ -f "$1" ] || { echo "no such file: $1"; exit 1; }
g++ -O2 -march=native -I"$P/src/llama-gfx1012/ggml/include" "$P/tests/tools/fa-shapes.cpp" -o "$d/fa-shapes" -L"$B" -lggml -lggml-base -Wl,-rpath,"$B" -Wl,--allow-shlib-undefined || exit 1
export FA_CACHE=$d/cache
"$P/tests/gpu.sh" 120 "$d/fa-shapes" > "$d/new.txt" 2>&1; r=$?; rm -f "$d/old.txt"
for D in 64 256; do   # other head sizes, few queries
    FA_D=$D "$P/tests/gpu.sh" 60 "$d/fa-shapes" 14 2 1 512 9 3 1 1024 28 4 1 2048 40 8 4 512 12 2 20 512 32 8 1 1024 8 4 1 512 > "$d/head$D.txt" 2>&1 || r=1
    echo "head size $D: $(grep -c "^f" "$d/head$D.txt") checks, wrong: $(grep -c WRONG "$d/head$D.txt")"
done
[ -z "$1" ] || LD_PRELOAD=$1 "$P/tests/gpu.sh" 120 "$d/fa-shapes" > "$d/old.txt" 2>&1
grep -h "gpu.sh\|WRONG" "$d"/*.txt
python3 -I - "$d" <<'PY'
import os, sys
d = sys.argv[1]; read = lambda v: [l.split() for l in open(f"{d}/{v}.txt") if l[:3] in ("fa ", "fr ")]
new = read("new"); assert len(new) >= 66, "the test did not finish"
if os.path.exists(f"{d}/old.txt"):
    for s, n in zip(read("old"), new):
        if n[0] == "fa": print(f"heads {n[1]:>2s}/{n[2]:>2s}  queries {n[3]:>3s}  n_kv {n[4]:>4s}  {float(s[5]):7.3f} -> {float(n[5]):7.3f} ms  {float(s[5])/float(n[5]):5.2f}x   error {s[7]} -> {n[7]}")
print(f"{len(new)} checks, largest error {max(float(n[7]) for n in new):.1e}")
PY
exit $r
