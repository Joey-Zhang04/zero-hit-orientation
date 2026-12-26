"""Check compact control against source hashes and original scalar replay."""
from pathlib import Path
import argparse
import csv
import hashlib
import math
import statistics

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cpu', type=int, default=12,
                    help='CPU passed to src/lru_control.sh (default: %(default)s)')
args = parser.parse_args()
if args.cpu < 0:
    parser.error('--cpu must be nonnegative')

root = Path(__file__).resolve().parent
logs = (root / 'replay.txt').read_text().splitlines()
if logs[2].split() != ['Cpus_allowed_list:', str(args.cpu)]:
    raise SystemExit(f'Expected CPU {args.cpu}, found {logs[2]!r} in replay.txt')
for line in logs[5:10]:
    checksum, source = line.split()
    assert hashlib.sha256((root.parents[1] / source).read_bytes()).hexdigest() == checksum
data = root / 'lru_control.csv'
assert hashlib.sha256(data.read_bytes()).hexdigest() == logs[-2]
assert data.stat().st_size < 50000
rows = list(csv.DictReader(data.read_text('ascii').splitlines()))
assert len(rows) == 24
graphs = ['wiki', 'super', 'askubuntu', 'stackoverflow']
methods = ['hf_fifo', 'hf_mark_ts', 'hf_lru_ts']
order = (root / 'order.txt').read_text().splitlines()
assert len(order) == 20
total = [0,0,0]
for g in graphs:
    orig = root.parent / 'exec_exp002_locality_20261219' / 'plot_data' / f'{g}_touch.csv'
    ref = {r['method']: r for r in csv.DictReader(orig.read_text().splitlines()) if r['shuffle'] == '0'}
    alpha = int(ref['hf_fifo_a']['k'])
    test = {(r['method'], int(r['k'])):r for r in rows if r['graph'] == g}
    for rep in range(1,6):
        seq = [l.split()[2:] for l in order if l.startswith(f'{g} {rep} ')]
        assert len(seq) == 1 and sorted(seq[0]) == sorted(f'{m}@{k}' for m,k in test)
    for k in (alpha,2*alpha):
        values = []
        for j,method in enumerate(methods):
            r = test[method,k]
            assert int(r['alpha']) == alpha
            assert r['updates'] == ref['hf_fifo']['updates']
            assert r['final_q'] == ref['hf_fifo']['final_q']
            assert math.isclose(float(r['mean_m1']),int(r['m1'])/int(r['updates']),rel_tol=1e-14)
            assert int(r['peak_m1']) <= 2*alpha + k
            times = [float(r[f'seconds{i}']) for i in range(1,6)]
            median = statistics.median(times)
            assert all(math.isfinite(t) and t > 0 for t in times)
            assert median == float(r['median_seconds'])
            scans = int(r['inspections'])
            total[j] += scans
            lo = int(r['evictions'])*k
            if j == 0:
                assert scans == 0
            elif j == 1:
                assert lo <= scans <= lo*2
            else:
                assert scans == lo
            if j < 2:
                arch = ref[method + ('_a' if k == alpha else '')]
                assert r['peak_m1'] == arch['max'] and r['m1'] == arch['m1']
                assert r['evictions'] == arch['eviction']
            values.append((int(r['m1']),median,scans))
        (ft,fs,_), (mt,ms,mi), (lt,ls,li) = values
        print(f'{g:14} k={k:3} Mark {(1-mt/ft)*100:6.3f}% {ms/fs:.3f}x {mi:11d}   LRU {(1-lt/ft)*100:6.3f}% {ls/fs:.3f}x {li:11d}')
print('24 validated, total scans (FIFO, Mark, LRU):', total)
