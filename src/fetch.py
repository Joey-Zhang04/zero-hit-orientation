"""Network staging only. Resume disjoint HTTP ranges and check gzip CRC."""
import concurrent.futures, subprocess, pathlib, sys, shutil
from pathlib import Path
def fetch(graph, size, n):
    url = 'https://snap.stanford.edu/data/sx-' + graph + '.txt.gz'
    out = Path(graph + '.gz')
    folder = Path(graph + '_parts')
    folder.mkdir(exist_ok=True)
    def part(i):
        path = folder / str(i)
        a, b = i * size // n, (i + 1) * size // n
        for _ in range(6):
            start = a + (path.stat().st_size if path.exists() else 0)
            if start == b:
                return path
            assert start < b
            with path.open('ab') as f:
                subprocess.run(['curl','-fsSL','--connect-timeout','14','--max-time','175',
                                '-r',f'{start}-{b-1}',url],stdout=f,timeout=180)
        raise RuntimeError(str(path))
    with concurrent.futures.ThreadPoolExecutor(min(12,n)) as pool, out.open('wb') as f:
        for path in pool.map(part, range(n)):
            with path.open('rb') as r:
                shutil.copyfileobj(r, f)
    subprocess.run(['gzip','-t',str(out)],check=True,timeout=180)
    print(graph,out.stat().st_size,flush=True)
sizes = dict(askubuntu=(7385842,3), mathoverflow=(3616495,2), stackoverflow=(529869668,48))
for g in sys.argv[1:]:
    fetch(g,*sizes[g])
