#!/usr/bin/env bash
# Runs a test on the card with a time limit, then prints new kernel messages about the card.
#   tests/gpu.sh SECONDS command...
t=$1; shift
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/gpu-test.lock"; flock 9   # one test on the card at a time: 8 at once have crashed the desktop
# If this is set globally (e.g. 10.1.0), the card reports another chip (gfx1010).
unset HSA_OVERRIDE_GFX_VERSION
# torch 2.15 sends some operations to Triton, which does not support gfx1012 ("unsupported target").
export TORCH_DISABLE_NATIVE_JIT=1
export GPU_LOCKED=1   # the lock is already held, so ./run.sh inside a test does not ask for it again
H=$(ls -d "$(dirname "$(grep -lsE '^0x(7340|7341|7347|734f)$' /sys/class/drm/card?/device/device | head -1)")"/hwmon/hwmon* | head -1); max=$(mktemp)
[ -r "$H/temp2_input" ] || { echo "[gpu.sh] no temperature sensor of the card, the test was not started"; exit 1; }
# hotspot; at 100 C stop the test (the critical limit of the card is 105)
( m=0; while kill -0 $$; do c=$(cat "$H/temp2_input") || c=999000; c=$((c/1000)); ((c > m)) && echo $((m = c)) > "$max"; ((c < 100)) || pkill -P $$ -x timeout; sleep 1; done ) 9>&- > /dev/null 2>&1 & w=$!
since=$(date '+%F %T')
timeout -k 10 "$t" "$@"
rc=$?
kill $w; sleep 1
k=$(journalctl -k -q --no-pager --since "$since" | grep -Ei 'amdgpu|kfd|drm')
echo "[gpu.sh] exit=$rc | kernel: ${k:-no new messages} | max $(cat "$max") C"; rm -f "$max"
exit $rc
