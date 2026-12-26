"""Fit per-width nonnegative coefficients on synthetic observations only."""
import csv, json, sys, statistics
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import nnls

out=Path(sys.argv[1])
groups=defaultdict(list)
with (out/'synthetic_raw.csv').open() as f:
    for row in csv.DictReader(f):
        assert row['graph'] in ['uniform','edge','burst']
        groups[int(row['D']),row['graph'],row['method']].append(row)
model={}
for width in [1,16,64,128,256,512]:
    X=[];y=[];detail=[]
    for (d,pattern,method),rows in groups.items():
        if d!=width: continue
        assert len(rows)==5
        a=rows[0]
        X.append([int(a[k]) for k in ['updates','traverse','change']])
        detail.append([int(a[k]) for k in ['updates','traverse','flush','evict']])
        y.append(statistics.median(float(r['seconds']) for r in rows))
    assert len(X)==15 and np.linalg.matrix_rank(detail)==4
    # Minimize squared relative residuals, ns per event or edge.
    ratio=np.array(X)/(np.array(y)[:,None]*1e9)
    coefs,residual=nnls(ratio,np.ones(len(X)))
    model[width]=dict(zip(['setup_ns','prop_ns','flip_ns'],coefs.tolist()),
                      training_rms_relative=residual/np.sqrt(len(X)),design_rank=4)
with (out/'model.json').open('w') as f:
    json.dump(model,f,indent=2)
