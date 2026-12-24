import re,sys,collections
t=open(sys.argv[1]).read(); pat=sys.argv[2]
for m in re.finditer(r"^[0-9a-f]+ <([^>]+)>:\n(.*?)(?=^[0-9a-f]+ <|\Z)",t,re.S|re.M):
    if not re.search(pat,m.group(1)): continue
    L=[l.strip() for l in m.group(2).splitlines() if l.strip()]; addr={}
    for i,l in enumerate(L):
        a=re.search(r"// ([0-9A-F]+)",l)
        if a: addr[int(a.group(1),16)]=i
    print("=====",m.group(1)[:110],"instr",len(L))
    for i,l in enumerate(L):
        b=re.match(r"(s_cbranch\w+|s_branch)\s+(\d+)",l)
        if b and int(b.group(2))>32767:
            a=re.search(r"// ([0-9A-F]+)",l); j=addr.get(int(a.group(1),16)+4+(int(b.group(2))-65536)*4)
            if j is None: continue
            body=[x.split()[0] for x in L[j:i+1]]; c=collections.Counter(body)
            g=lambda p:sum(v for k,v in c.items() if re.match(p,k))
            print("  loop %d-%d (%d): dot4 %d | ds_read %s | valu %d | global %d | cvt %d mul/fma %d | scratch %d"%(j,i,i-j+1,g("v_dot4"),{k:v for k,v in c.items() if k.startswith("ds_")},g("v_"),g("global"),g("v_cvt"),g("v_(mul|fma|mad|mac)"),g("(scratch|buffer_(load|store))")))
