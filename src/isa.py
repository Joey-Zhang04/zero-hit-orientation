"""Match the templated uninstrumented execute symbols, exclude other code."""
import subprocess,re,sys,csv
from collections import Counter
data={};key=None
p=subprocess.run(['objdump','-d','-C','exp003'],capture_output=True,check=True,timeout=45,text=True)
for line in p.stdout.splitlines():
    if re.match(r'^[a-f0-9]+ <',line):
        hit=re.search(r'execute<\(Policy\)(\d+), false, false, Payload<(\d+), float>',line)
        key=(int(hit[2]),int(hit[1])) if hit else None
        if key: data.setdefault(key,Counter())
    elif key and re.search(r'^\s+[0-9a-f]+:\s',line):
        for word in ['vfmadd','zmm','ymm','xmm']:
            data[key][word]+=int(word in line)
with open(sys.argv[1]+'/isa.csv','w') as f:
    w=csv.writer(f);w.writerow(['D','policy_enum','vfmadd','zmm','ymm','xmm'])
    for k,c in sorted(data.items()):w.writerow([*k,*[c[a] for a in ['vfmadd','zmm','ymm','xmm']]])
assert len(data)>=24 and all(any(x['ymm']+x['zmm'] for (i,_),x in data.items() if i==d) for d in [16,64,128,256,512])
