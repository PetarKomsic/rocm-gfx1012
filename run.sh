#!/usr/bin/env bash
# Runs everything with the libraries built for the RX 5500 XT.
#   ./run.sh chat   [model.gguf] [options]    chat in the terminal
#   ./run.sh server [model.gguf] [options]    chat in the browser: http://localhost:8080
#   ./run.sh python script.py [options]       PyTorch (the device is "cuda")
P=$(cd "$(dirname "$0")" && pwd); cmd=$1; shift
if [ -n "$cmd" ] && [ -z "$GPU_LOCKED" ]; then   # several heavy programs at once have hung the card and killed the desktop
    exec 9> "${XDG_RUNTIME_DIR:-/tmp}/gpu-test.lock"
    flock -n 9 || { echo "The card is busy: another test or model is running. Stop it, or put GPU_LOCKED=1 before the command to run both anyway."; exit 1; }
fi
unset HSA_OVERRIDE_GFX_VERSION   # with an override the card reports another chip (e.g. gfx1010) and kernels fail to load
case $cmd in
    chat|server)
        m=$P/models/Qwen3-4B-Q4_K_M.gguf; [[ $1 == *.gguf ]] && { m=$1; shift; }
        [ -f "$m" ] || { echo "no model: $m   (get it with: ./install.sh model)"; exit 1; }
        d=llama-gfx1012; [[ $m == *PTQ1_0* ]] && d=prism-hip   # ./install.sh bonsai
        b=llama-cli; [ "$cmd" = server ] && b=llama-server
        exec python3 "$P/gpu_guard.py" "$P/build/$d/bin/$b" -m "$m" -ngl 99 -fa on -c 8192 "$@" ;;
    python)
        export TORCH_DISABLE_NATIVE_JIT=1 HF_HOME=${HF_HOME:-$P/.cache/hf} ROCBLAS_TENSILE_LIBPATH=$P/out/rocblas-gfx1012
        exec python3 "$P/gpu_guard.py" env LD_PRELOAD="$P/build/miopen/lib/libMIOpen.so.1" "$P/.venv/bin/python" "$@" ;;
    *) sed -n '2,5s/^# \{0,1\}//p' "$0"; exit 1 ;;
esac
