"""Count compute instructions for each compiled vector specialization.

The shared dispatcher also instantiates LRU, which is timed only by the
separate scalar comparison. Disassembly does not indicate a measured run.
"""
import subprocess,csv,re,sys,collections
from pathlib import Path
out=Path(sys.argv[1])
# Policy enum order in the shared benchmark dispatcher.
policy_names = ('static', 'unbounded', 'fifo', 'random', 'mark_ts', 'lru_ts')
data=collections.defaultdict(collections.Counter)
snips={}
key=None
p=subprocess.run(['objdump','-d','-C','--no-show-raw-insn','exp003'],capture_output=True,check=True,text=True,timeout=45)
for line in p.stdout.splitlines():
    if re.match(r'^[a-f0-9]+ <',line):
        m=re.search(r'execute<\(Policy\)(\d+), false, false, Payload<(\d+), float>',line)
        key=(int(m[2]),int(m[1])) if m else None
    elif key:
        m=re.search(r':\s+(v(?:fmadd\d+|add|sub|mul)(?:ps|ss))\s+(.*)',line)
        if not m:continue
        op,operands=m.groups()
        bank=next((b for b in ['zmm','ymm','xmm'] if b in operands),'other')
        data[key][bank]+=1
        data[key]['fma']+=int('fmadd' in op)
        data[key]['packed_fma']+=int('fmadd' in op and op.endswith('ps'))
        data[key]['packed']+=int(op.endswith('ps'))
        snips.setdefault((*key,op,bank),line.strip())
with (out/'isa_compute.csv').open('w') as f:
    w=csv.writer(f);fields=['fma','packed_fma','packed','zmm','ymm','xmm']
    w.writerow(['D','policy',*fields])
    for (d,i),c in sorted(data.items()):
        w.writerow([d,policy_names[i],*[c[x] for x in fields]])
with (out/'kernel_samples.txt').open('w') as f:
    for k,v in sorted(snips.items()):
        f.write(f'D={k[0]} policy={k[1]} {v}\n')
assert set(data) == {(d, i) for d in (1, 16, 64, 128, 256, 512)
                     for i in range(len(policy_names))}
assert all(c["zmm"] and c["packed_fma"] for (d,i),c in data.items() if d>1)
