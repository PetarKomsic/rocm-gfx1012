#!/usr/bin/env bash
# Time per kernel (rocprofv3).   tests/profile.sh OUTPUT_FOLDER command...
P=$(cd "$(dirname "$0")/.." && pwd); out=$1; shift
"$P/tests/gpu.sh" 400 "$P/.venv/bin/python" "$P"/.venv/lib/python3*/site-packages/_rocm_sdk_core/bin/rocprofv3 --kernel-trace --output-format csv -d "$out" -o t -- "$@"
"$P/.venv/bin/python" - "$out" <<'PY'
import collections, csv, glob, re, sys
files = glob.glob(sys.argv[1] + "/**/*kernel_trace.csv", recursive=True)
if not files: sys.exit("no kernel trace, the program has probably failed")
rows = list(csv.DictReader(open(files[0])))
t = collections.defaultdict(lambda: [0, 0])
for r in rows:
    k = re.sub(r"\(.*", "", re.sub(r"\((ggml_type|bool|int)\)", r"", r["Kernel_Name"]))[:110]
    t[k][0] += int(r["End_Timestamp"]) - int(r["Start_Timestamp"]); t[k][1] += 1
rows.sort(key=lambda r: int(r["Start_Timestamp"]))
busy = sum(v[0] for v in t.values())
gaps = [int(b["Start_Timestamp"]) - int(a["End_Timestamp"]) for a, b in zip(rows, rows[1:])]
small = sorted(g for g in gaps if g < 200_000) or [0]
print(f"kernels {len(rows)}, busy {busy/1e6:.1f} ms, median gap {small[len(small)//2]/1e3:.2f} us, sum of gaps <200us {sum(small)/1e6:.1f} ms")
for k, (ns, n) in sorted(t.items(), key=lambda x: -x[1][0])[:22]:
    print(f"{ns/1e6:9.2f} ms {100*ns/busy:5.1f}%  {n:6d}x  {ns/n/1e3:8.2f} us  {k}")
PY
