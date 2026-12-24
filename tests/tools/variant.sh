#!/usr/bin/env bash
# Trial library in 10 to 30 s instead of a full build: compiles only the given files and takes the rest from the finished build.
#   tests/tools/variant.sh NAME "compiler options" file.cu[=other_source] ...    -> build/var/NAME/libggml-hip.so.1
# Then: tests/ab.sh 4 old=build/llama-gfx1012/bin/libggml-hip.so.1 new=build/var/NAME/libggml-hip.so.1
# Careful: templates used by several files (e.g. launch_fattn) are taken by the linker from the first of them, so rename them in a trial.
P=$(cd "$(dirname "$0")/../.." && pwd); n=$1 opt=$2; shift 2; d=$P/build/var/$n; mkdir -p "$d"; cd "$P/build/llama-gfx1012" || exit 1
ld=$(ninja -t commands bin/libggml-hip.so | grep -- '-soname,libggml-hip' | sed -E "s# -o bin/libggml-hip[^ ]*# -o $d/libggml-hip.so.1#; s#--dependency-file=[^ ]*#--dependency-file=$d/link.d#; s# && /usr/bin/cmake -E cmake_symlink_library.*##; s#^: && ##; s# && :\$##")
for f in "$@"; do b=${f%%=*} s=; [[ $f == *=* ]] && s=${f#*=}
    rm -f "$d/$b.o"
    cc=$(python3 -I - "$b" "$s" "$d/$b.o" "$opt -I$P/src/llama-gfx1012/ggml/src/ggml-cuda" <<'PY'
import json, re, sys
b, s, o, opt = sys.argv[1:]
e = next(e for e in json.load(open("compile_commands.json")) if e["file"].endswith("/" + b))
print(re.sub(r" -o \S+", " -o " + o, e["command"]).replace("-c " + e["file"], f"{opt} -c {s or e['file']}"))
PY
    )
    (eval "$cc" 2> "$d/$b.err" || { echo "$n: $b FAILED"; grep -m5 error "$d/$b.err"; }) &
    ld=$(sed -E "s#[^ ]*/${b//./\\.}\.o#$d/$b.o#" <<< "$ld")
done; wait
for f in "$@"; do [ -f "$d/${f%%=*}.o" ] || exit 1; done
eval "$ld" && echo "$n OK: $d/libggml-hip.so.1"
