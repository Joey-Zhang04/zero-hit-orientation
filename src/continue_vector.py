"""Prepare or verify a continuation after a per-command timeout.
Keep all completed rows, consume the identical shuffle stream for skipped
widths/repeats and time only the unfinished suffix. No parameter fitting.
"""
import csv
import hashlib
from pathlib import Path
import re
import subprocess
import sys

root=Path('runs/exec_exp003_mvec_crossover_20261219/plot_data')
staging=Path('vector_continuation')
staging.mkdir(exist_ok=True)
graph='stackoverflow'

def kernels(binary):
    asm=subprocess.run(['objdump','-d','-C','--no-show-raw-insn',binary],text=True,
                       capture_output=True,check=True,timeout=30).stdout
    result={}
    key=None
    for line in asm.splitlines():
        if re.match(r'^[0-9a-f]+ <',line):
            m=re.search(r'execute<\(Policy\)(\d+), false, false, Payload<(\d+), float>',line)
            key=m.groups() if m else None
            if key:
                result[key]=[]
        elif key:
            op=re.match(r'\s*[0-9a-f]+:\s+(v(?:fmadd\d+|add|sub|mul)(?:ss|ps))\s+',line)
            if op:
                result[key].append(op[1])
    assert len(result)==30
    return result

def build():
    code=Path('src/exp003.cpp').read_text()
    code=code.replace('template <int D>\nvoid measure', 'int skip_rows;\ntemplate <int D>\nvoid measure')
    code=code.replace('  double ref;', '''  if(skip_rows>=35){
    mt19937_64 order(147081+D);
    for(int i=0;i<5;i++)shuffle(scenarios.begin(),scenarios.end(),order);
    skip_rows-=35;
    return;
  }
  double ref;''')
    code=code.replace('      auto m = a.method;', '''      if(skip_rows>0){--skip_rows;continue;}
      auto m = a.method;''')
    code=code.replace('assert(argc == 3);','assert(argc == 4); skip_rows=stoi(argv[3]);')
    assert code.count('skip_rows')==6 and 'if(skip_rows>0)' in code
    path=staging/'resume.cpp'
    path.write_text(code)
    subprocess.run(['g++','-std=c++20','-O3','-march=native','-fopenmp-simd','-Isrc',str(path),'-o','resume'],check=True,timeout=100)
    assert kernels('exp003')==kernels('resume')

def resume():
    assert hashlib.sha256((root/'model.json').read_bytes()).hexdigest()==(root/'model.sha256').read_text().split()[0]
    file=root/(graph+'_raw.csv')
    with file.open() as f:
        old=list(csv.DictReader(f))
    assert 0<len(old)<=210
    original=file.read_bytes()
    assert original.endswith(b'\n')
    (staging/'before.csv').write_bytes(original)
    subprocess.run(['./resume',graph,str(staging),str(len(old))],check=True,timeout=470)
    new=(staging/file.name).read_bytes().split(b'\n',1)[1]
    merged=staging/'combined.csv'
    merged.write_bytes(original+new)
    with merged.open() as f:
        rows=list(csv.DictReader(f))
    with (root/'askubuntu_raw.csv').open() as f:
        expected=list(csv.DictReader(f))
    keys=lambda data:[(r['method'],r['D'],r['repeat']) for r in data]
    assert keys(rows)==keys(expected) and len(rows)==210
    assert all(float(r['relative_error'])<=1e-5 for r in rows)
    assert kernels('exp003')==kernels('resume')
    (root/'continuation.txt').write_text(
        f'Per-command timeout 450 s. Kept first {len(old)} completed rows, SHA256 {hashlib.sha256(original).hexdigest()}.\n'
        f'Completed remaining {len(rows)-len(old)} rows with identical method order and vector arithmetic opcode sequence.\n'
        f'Resume binary SHA256 {hashlib.sha256(Path("resume").read_bytes()).hexdigest()}.\n')
    merged.replace(file)
    (staging/(graph+'_bonus.csv')).replace(root/(graph+'_bonus.csv'))

if __name__=='__main__':
    {'build':build,'resume':resume}[sys.argv[1]]()
