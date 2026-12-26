"""Recompute comparisons directly from bulk replays and synthetic calibration CSVs."""
from pathlib import Path
from statistics import median, mean
import csv
import hashlib
import numpy as np

runs = Path(__file__).resolve().parents[2] / 'runs'
vec = runs / 'exec_exp003_mvec_crossover_20261219/plot_data'
loc = runs / 'exec_exp002_locality_20261219/plot_data'
checked = 0
for folder in sorted(runs.glob('exec_exp*')):
    for item in (folder/'SHA256SUMS').read_text().splitlines():
        digest, name = item.split(maxsplit=1)
        if name.endswith('.csv') or name in ('plot_data/model.json','plot_data/rational.json'):
            assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest, name
            checked += int(name.endswith('.csv'))
print('Verified archive CSV hashes:', checked)
graphs = ['wiki','super','askubuntu','stackoverflow']
widths = [1,16,64,128,256,512]
policies = ['hf_fifo','static_degen','ivme_static','prefix_freq_static','oracle_freq','unbounded_flip']
def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))
def features(r):
    return np.array([int(r[k]) for k in ('updates','traverse','change')])

syn = rows(vec/'synthetic_raw.csv')
summary = rows(vec/'runtime_summary.csv')
locality = {(r['graph'],r['method']):r for r in rows(loc/'locality_summary.csv')}
coeff = {}
for d in widths:
    groups = {}
    for r in syn:
        if int(r['D']) == d:
            groups.setdefault((r['graph'],r['method']),[]).append(r)
    assert len(groups)==15 and all(len(g)==5 for g in groups.values())
    X = np.vstack([features(g[0])/median(float(r['seconds']) for r in g) for g in groups.values()])
    # The unconstrained solution is feasible, so it also solves NNLS.
    coeff[d] = np.linalg.lstsq(X,np.ones(len(X)),rcond=None)[0]
    assert min(coeff[d])>=0
pairs = []
for g in graphs:
    raw = rows(vec/f'{g}_raw.csv')
    assert len(raw)==210
    times, predictions = {}, {}
    for r in summary:
        if r['graph']!=g:
            continue
        d, m = int(r['D']),r['method']
        batch = [a for a in raw if a['method']==m and int(a['D'])==d]
        assert sorted(int(a['repeat']) for a in batch)==[1,2,3,4,5]
        assert all(np.array_equal(features(a),features(r)) for a in batch)
        times[d,m] = median(float(a['seconds']) for a in batch)
        assert times[d,m]==float(r['median_s'])
        predictions[d,m] = features(r) @ coeff[d]
        if r['predicted_s']:
            assert abs(predictions[d,m]-float(r['predicted_s']))<1e-9
        if m in policies[:4]:
            pairs.append((m,100*abs(predictions[d,m]/times[d,m]-1)))
    fifo, degen, ivme, prefix, oracle, flip = policies
    def ratios(t):
        return np.array([[min(t[d,degen],t[d,ivme])/t[d,fifo], t[d,prefix]/t[d,fifo],
                          t[d,fifo]/t[d,flip]] for d in widths])
    def first(a):
        return [next((d for d,x in zip(widths,s) if x>1),'>512') for s in a.T[:2]]
    a=ratios(times)
    assert np.all(a[:,1]<a[:,0]) and min(a[:,2])>1
    print(g,first(a),first(ratios(predictions)),a[-1,:2].round(4),a[:,2].min().round(4),a[:,2].max().round(4),
          round(int(locality[g,flip]['max'])/int(locality[g,fifo]['max']),3))
    if g=='wiki':
        t={(r['method'],r['repeat']):float(r['seconds']) for r in raw if r['D']=='16'}
        assert all(t[prefix,i]<t[fifo,i] for i in '12345')
        print('Wiki 16',round(a[1,1],5))
for n in (3,4):
    e=[x for m,x in pairs if m in policies[:n]]
    assert len(e)==n*24 and round(mean(e),2)=={3:16.12,4:16.73}[n]
    print(len(e),'MAPE',round(mean(e),4),'within 15%',sum(x<=15 for x in e))
for suffix in ('_a',''):
    ms=[]
    for g in graphs:
        f, m = (locality[g,x+suffix] for x in ('hf_fifo','hf_mark_ts'))
        ms.append([100*(1-int(m['original'])/int(f['original'])),float(m['median_s'])/float(f['median_s'])])
    print('Mark',np.min(ms,axis=0).round(3),np.max(ms,axis=0).round(3))
for r in rows(runs/'exec_exp001_invariants_20261219/plot_data/adversary.csv'):
    assert int(r['cycles'])==int(r['d'])+65 and int(r['phases'])==32
    assert int(r['opt_total'])==int(r['d'])+2*int(r['phases'])
