#!/usr/bin/env bash
# isa.sh object.o output.s
R=$(cd "$(dirname "$0")/../.." && pwd)/.venv/lib/python3*/site-packages/_rocm_sdk_devel/lib/llvm/bin; d=$(mktemp -d)
$R/llvm-objcopy --dump-section=.hip_fatbin=$d/f "$1" /dev/null 2>/dev/null; $R/clang-offload-bundler --unbundle --type=o --input=$d/f --targets=hipv4-amdgcn-amd-amdhsa--gfx1012 --output=$d/e
$R/llvm-objdump -d --mcpu=gfx1012 --no-show-raw-insn $d/e > "$2"; $R/llvm-readelf --notes $d/e > "$2.notes"; rm -r $d
