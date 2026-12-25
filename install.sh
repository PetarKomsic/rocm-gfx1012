#!/usr/bin/env bash
# Downloads and builds everything for the RX 5500 / 5500 XT (gfx1012). Needs no sudo, all files stay in this folder.
#   ./install.sh            PyTorch, rocBLAS, MIOpen and llama.cpp
#   ./install.sh model      language model for ./run.sh chat (2.5 GB)
#   ./install.sh bonsai     after the first one: llama.cpp for Ternary Bonsai models and the 9B model (2 GB)
# If it was interrupted, run it again: it continues with the first unfinished step.
# Environment: JOBS=number of parallel jobs, PYTHON=python3.x
set -euo pipefail
P=$(cd "$(dirname "$0")" && pwd); cd "$P"; L=$P/build/install; mkdir -p "$L" src
unset HSA_OVERRIDE_GFX_VERSION

model() { # model REPOSITORY FILE SHA256
    local m=models/$2; mkdir -p models
    [ -f $m ] || curl -fL -C - -o $m.part https://huggingface.co/$1/resolve/main/$2
    [ -f $m ] || { echo "$3  $m.part" | sha256sum -c && mv $m.part $m; }
}
if [ "${1:-}" = model ]; then
    model Qwen/Qwen3-4B-GGUF Qwen3-4B-Q4_K_M.gguf 7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5
    echo "The model is ready: ./run.sh chat"; exit
fi
[ $# = 0 ] || [ "$1" = bonsai ] || { sed -n '2,7s/^# \{0,1\}//p' "$0"; exit 1; }

# --- check the computer
missing=
for c in git cmake ninja g++ curl tar bzip2; do command -v $c > /dev/null || missing="$missing $c"; done
for h in bzlib.h sqlite3.h zstd.h; do echo "#include <$h>" | g++ -E -x c++ - > /dev/null 2>&1 || missing="$missing $h"; done
if [ -z "${PYTHON:-}" ]; then
    for v in 3.14 3.13 3.12 3.11; do command -v python$v > /dev/null && python$v -c 'import venv, ensurepip' 2> /dev/null && { PYTHON=python$v; break; }; done
fi
[ -n "${PYTHON:-}" ] || missing="$missing python3.11-3.14(venv)"
[ -z "$missing" ] || { echo "Missing:$missing"
    echo "Arch:   sudo pacman -S --needed git cmake ninja gcc curl bzip2 sqlite zstd python"
    echo "Debian: sudo apt install git cmake ninja-build g++ curl bzip2 libbz2-dev libsqlite3-dev libzstd-dev python3-venv"; exit 1; }
grep -qsE '^0x(7340|7341|7347|734f)$' /sys/class/drm/card?/device/device || echo "WARNING: no RX 5500 (Navi 14) found. The build will work, but the libraries run only on that card."
[ -r /dev/kfd ] && [ -w /dev/kfd ] || echo "WARNING: no access to /dev/kfd. This usually helps: sudo usermod -aG render,video \$USER, then log in again."
gb=$(( $(df --output=avail -k . | tail -1)/1048576 )); [ -d .venv ] || ((gb >= 25)) || { echo "Needs about 25 GB of free space, found $gb GB."; exit 1; }
# one job needs up to 2 GB of memory
JOBS=${JOBS:-$(j=$(nproc) m=$(( $(awk '/MemTotal/{print $2}' /proc/meminfo)/2000000 )); echo $(( m < 1 ? 1 : m < j ? m : j )))}

step() { # step NAME "description" function
    [ -f "$L/$1.ok" ] && { echo "[$1] already done"; return; }
    echo "[$1] $2 (log: build/install/$1.txt)"; local s=$SECONDS
    # a subshell with its own set -e: "if function" would disable it
    set +e; (set -e; $3) > "$L/$1.txt" 2>&1; local r=$?; set -e
    [ $r = 0 ] || { echo "[$1] FAILED, end of the log:"; tail -15 "$L/$1.txt"; exit 1; }
    touch "$L/$1.ok"; echo "[$1] done in $(( (SECONDS - s)/60 )) min $(( (SECONDS - s)%60 )) s"
}
fetch() { # fetch FOLDER URL COMMIT PATCH [part of the repository]
    rm -rf "$1"; git clone -q --filter=blob:none --no-checkout "$2" "$1"
    [ -z "${5:-}" ] || git -C "$1" sparse-checkout set --no-cone "$5"
    git -C "$1" checkout -q "$3"; git -C "$1" apply "$P"/patches/$4   # $4 can be a glob
}

pytorch() {
    "$PYTHON" -m venv .venv
    .venv/bin/python -m pip install --cache-dir .cache/pip --index-url https://stable.repo.amd.com/rocm/whl-next/ \
        "torch[device-gfx1012]==2.15.0+rocm10.2.0" "torchvision==0.29.2+rocm10.2.0" "rocm-sdk-devel==10.2.0"
    .venv/bin/rocm-sdk init
}
rocm() { R=$(echo "$P"/.venv/lib/python3*/site-packages/_rocm_sdk_devel); [ -d "$R" ]; export ROCM_PATH=$R HIP_PATH=$R HIP_PLATFORM=amd; }
rocblas() {
    fetch src/gfx1010-tuned-rocblas https://github.com/fekoester/gfx1010-tuned-rocblas 49834e93ae33ed05ddd5e5248ab66ed2b353caf0 gfx1010-tuned-rocblas-i8.diff
    PYTHON=$P/.venv/bin/python ARCH=gfx1012 OUT=$P/out/rocblas-gfx1012 JOBS=$JOBS nice -n 10 src/gfx1010-tuned-rocblas/scripts/build.sh
    rm -rf src/gfx1010-tuned-rocblas/_build   # 1.6 GB of intermediate files
}
build_llama() { # build_llama SOURCE BUILD
    rocm
    cmake -S "$1" -B "$2" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON -DGPU_TARGETS=gfx1012 -DLLAMA_CURL=OFF \
        -DCMAKE_HIP_COMPILER="$R/lib/llvm/bin/clang++" -DCMAKE_HIP_COMPILER_ROCM_ROOT="$R" -DCMAKE_PREFIX_PATH="$R"
    nice -n 10 ninja -C "$2" -j "$JOBS" bin/llama-cli bin/llama-server bin/llama-bench bin/test-backend-ops
}
llama() {
    fetch src/llama-gfx1012 https://github.com/ggml-org/llama.cpp 1579b02545274244eb159d204218d8dfab37baf0 'llama/*.patch'
    build_llama src/llama-gfx1012 build/llama-gfx1012
}
prism() { # upstream llama.cpp does not know the PTQ1_0 type
    fetch src/llama-prism https://github.com/PrismML-Eng/llama.cpp 30256a29ac568755d53fc5ee2eea3facd0a780a9 llama-prism-navi14.patch
    build_llama src/llama-prism build/prism-hip
}
package() { # headers that MIOpen needs, checked by SHA-256
    local d=src/deps/$1; rm -rf "$d"; mkdir -p "$d"
    curl -fsSL -o "$d.tar" "https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/$2"; echo "$3  $d.tar" | sha256sum -c
    tar -xf "$d.tar" -C "$d" --strip-components=1; rm "$d.tar"
    cmake -S "$d" -B "$d/_b" -G Ninja -DCMAKE_INSTALL_PREFIX="$P/src/deps/prefix" -DCMAKE_PREFIX_PATH="$P/src/deps/prefix" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DBUILD_TESTING=OFF
    cmake --install "$d/_b"
}
miopen() {
    rocm
    package eigen eigen-3.4.0.tar.bz2 b4c198460eba6f28d34894e3a5710998818515104d6e74e5cc331ce31e46e626
    package functionalplus FunctionalPlus-0.2.25.tar.gz 9b5e24bbc92f43b977dc83efbc173bcf07dbe07f8718fc2670093655b56fcee3
    package frugally-deep frugally-deep-0.15.31.tar.gz 49bf5e30ad2d33e464433afbc8b6fe8536fc959474004a1ce2ac03d7c54bc8ba
    fetch src/rocm-libraries-miopen https://github.com/ROCm/rocm-libraries 8faffed0f978198ccf6fcfbd57e8db6afc83f35f miopen-gfx1012.diff /projects/miopen
    cmake -S src/rocm-libraries-miopen/projects/miopen -B build/miopen -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
        -DCMAKE_CXX_COMPILER="$R/lib/llvm/bin/clang++" -DCMAKE_C_COMPILER="$R/lib/llvm/bin/clang" -DCMAKE_PREFIX_PATH="$R;$P/src/deps/prefix" \
        -DMIOPEN_USE_COMPOSABLEKERNEL=OFF -DMIOPEN_USE_MLIR=OFF -DMIOPEN_BUILD_DRIVER=OFF -DBoost_USE_STATIC_LIBS=OFF
    nice -n 10 ninja -C build/miopen -j "$JOBS" MIOpen
    # 4 GB of sources, intermediate files and tuning data of other GPUs, not needed at run time
    rm -rf src/rocm-libraries-miopen build/miopen/inlined_kernels build/miopen/share/miopen/db/gfx{9,11,12}*
    find build/miopen \( -name '*.o' -o -name '*.a' \) -delete
}

if [ "${1:-}" = bonsai ]; then
    [ -d .venv ] || { echo "Run ./install.sh first."; exit 1; }
    step prism "llama.cpp for Ternary Bonsai models" prism
    model prism-ml/Ternary-Bonsai-2-9B-gguf Ternary-Bonsai-2-9B-PTQ1_0.gguf 3561df7ac7d26a71ffa991ac2db740b10841c3a350aa2676ccd3ff5d428b4e8b
    echo "Done. Try: ./run.sh chat models/Ternary-Bonsai-2-9B-PTQ1_0.gguf"; exit
fi
echo "Python: $PYTHON, parallel jobs: $JOBS. The first run takes long (a download of several GB and the builds)."
step pytorch "PyTorch and ROCm packages" pytorch
step rocblas "matrix multiplication for PyTorch" rocblas
step llama "llama.cpp" llama
step miopen "convolutions for PyTorch" miopen
echo "Done. Try: ./run.sh python examples/cnn.py     or     ./install.sh model && ./run.sh chat"
