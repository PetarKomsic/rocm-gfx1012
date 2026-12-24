#!/usr/bin/env bash
# Tests this card for a few minutes and writes report.txt, ready to paste into a GitHub issue.
#   ./report.sh
# Nothing is sent. The report has the card, the versions and the results; user name, computer name and paths are removed.
P=$(cd "$(dirname "$0")" && pwd); cd "$P" || exit 1; B=$P/build/llama-gfx1012/bin; out=$P/report.txt
unset HSA_OVERRIDE_GFX_VERSION
clean() { P=$P python3 -I -c '
import getpass, os, re, socket, sys
t = sys.stdin.read().replace(os.environ["P"], ".").replace(os.path.expanduser("~"), "~")
for w in {getpass.getuser(), socket.gethostname()}:
    t = re.sub(r"(?<!\w)" + re.escape(w) + r"(?!\w)", "***", t)
print(t, end="")'; }
d=$(dirname "$(grep -lsE '^0x(7340|7341|7347|734f)$' /sys/class/drm/card?/device/device | head -1)")
[ -f "$d/device" ] || { echo "No Navi 14 card (gfx1012) found."; exit 1; }
[ -x "$B/llama-bench" ] || { echo "Run ./install.sh first."; exit 1; }
last() { grep -a "$1" | tail -1; }
speed() { tests/gpu.sh 120 "$B/llama-bench" -m models/Qwen3-4B-Q4_K_M.gguf -ngl 99 -fa on -p 512 -n 64 -r 3 -o jsonl 2>&1 | python3 -I -c '
import json, sys
for l in sys.stdin:
    if l.startswith("{"): j = json.loads(l); print("%s %.1f t/s" % ("pp512" if j["n_prompt"] else "tg64", j["avg_ts"]))
    elif "gpu.sh]" in l: print(l.strip())'; }
torch() { ROCBLAS_TENSILE_LIBPATH=$P/out/rocblas-gfx1012 LD_PRELOAD=$P/build/miopen/lib/libMIOpen.so.1 tests/gpu.sh 150 .venv/bin/python tests/accuracy.py exact rnn 2>&1 |
    awk '/^OK/{n++} /^(WRONG|ERROR)/{bad++; print substr($0, 1, 150)} /gpu.sh\]/{l=$0} END{printf "%d OK, %d failed\n%s\n", n, bad, l}'; }
{
    echo '```'
    echo "card:    $(< "$d/device") rev $(< "$d/revision"), subsystem $(< "$d/subsystem_vendor"):$(< "$d/subsystem_device"), $(( $(< "$d/mem_info_vram_total")/1048576 )) MB, limit $(( $(cat "$d"/hwmon/hwmon*/power1_cap)/1000000 )) W"
    echo "system:  kernel $(uname -r), $(. /etc/os-release; echo "$ID $VERSION_ID"), $(sed -n 's/^model name.*: //p' /proc/cpuinfo | head -1)"
    echo "repo:    $(git rev-parse --short HEAD 2> /dev/null)$(git diff --quiet 2> /dev/null || echo ' (changed)'), torch $(.venv/bin/python -c 'import importlib.metadata as m; print(m.version("torch"))' 2> /dev/null || echo 'not installed')"
    echo; echo "llama.cpp matrix kernels against an exact computation:"; tests/mmq.sh 2>&1 | grep -aE 'WRONG|FAILED|shapes,|exit=[^0]' | head -8
    echo; echo "llama.cpp official tests:"; tests/ops.sh report 2>&1 | cut -c1-200
    echo; echo "llama.cpp speed, Qwen3-4B Q4_K_M:"; if [ -f models/Qwen3-4B-Q4_K_M.gguf ]; then speed; else echo "skipped, get the model with ./install.sh model"; fi
    echo; echo "PyTorch, exact matmul and RNN/GRU/LSTM:"; if [ -d .venv ] && [ -f build/miopen/lib/libMIOpen.so.1 ]; then torch; else echo "skipped, not installed"; fi
    echo '```'
} 2>&1 | clean | tee "$out"
echo; echo "Saved to report.txt. Read it before you share it."
