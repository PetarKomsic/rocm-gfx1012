import csv,glob,sys,re,collections
for d0 in sys.argv[1:]:
    rows=list(csv.DictReader(open(glob.glob(d0+"/**/*kernel_trace.csv",recursive=True)[0])))
    d=collections.defaultdict(list); tot=0
    for r in rows:
        t=int(r["End_Timestamp"])-int(r["Start_Timestamp"]); tot+=t
        m=re.search(r"(mul_mat_vec_q\w*)<\(ggml_type\)(\d+), (.*?)>\(",r["Kernel_Name"])
        if m: d[m.group(1)[8:],m.group(2),"fuz" if "true" in m.group(3).split(",")[0 if "walk" in m.group(1) else 1] else "-",int(r["Grid_Size_X"])//32,r["VGPR_Count"],r["LDS_Block_Size"]].append(t)
    print(d0.split("/")[-1],"total busy %.1f ms"%(tot/1e6))
    for k,v in sorted(d.items(),key=lambda x:-sum(x[1])):
        v.sort(); q=[v[int(len(v)*f)]/1e3 for f in (.05,.5,.95)]; print("  %-10s type %s %-3s groups %6d vgpr %s lds %s %5dx  p5/p50/p95 %6.1f %6.1f %6.1f us  sum %6.1f ms"%(*k,len(v),*q,sum(v)/1e6))
