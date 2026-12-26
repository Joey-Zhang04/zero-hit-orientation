"""Independent integer OPT and exact Fraction certificates for exp001."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import csv, json, sys, random
import numpy as np

out=Path(sys.argv[1])
rng=random.Random(20261219)

def space(n,edges,d):
    masks=[];outs=[]
    for mask in range(1<<len(edges)):
        row=[0]*n
        for i,pair in enumerate(edges):
            row[pair[mask>>i & 1]] |= 1<<i
        if max(x.bit_count() for x in row)<=d:
            outs.append(row);masks.append(mask)
    assert masks[0]==0
    return np.array(masks),np.array(outs).T

def transitions(n,edges,d,mode,p,f):
    masks,outs=space(n,edges,d)
    pop=np.array([x.bit_count() for x in range(1<<len(edges))])
    change=masks[:,None]^masks
    trans=[pop[change|row[:,None]] if mode=='M1' else p*pop[row[:,None]]+f*pop[change] for row in outs]
    return pop[masks],trans

def fifo(edges,k,seq):
    rev={v:[] for e in edges for v in e}
    home={v:[] for v in rev}
    for u,v in edges:home[u].append(v)
    miss=flush=evict=0
    for x in seq:
        flush+=len(rev[x])
        rev[x].clear()
        for y in home[x]:
            if x in rev[y]:continue
            miss+=1
            if len(rev[y])==k:
                evict+=1
                rev[y].pop(0)
            rev[y].append(x)
    return miss,flush,evict

def check(name,n,edges,d,seqs,capacities):
    # Backward DP keeps the exact optimum from every feasible initial state.
    for mode,p,f in [('M1',1,1),('M2',1,1),('Mvec',1,7),('Mvec',9,1),('Mvec',2,3)]:
        delta,trans=transitions(n,edges,d,mode,p,f)
        opt=[]
        for seq in seqs:
            cost=np.zeros(len(delta),dtype=np.int64)
            for x in reversed(seq):
                cost=(trans[x]+cost[None,:]).min(axis=1)
            opt.append(cost)
        adjusted=np.array(opt)+min(p,f)*delta[None,:]
        for k in capacities:
            miss,flush,evict=np.array([fifo(edges,k,s) for s in seqs]).T
            alg=miss+flush+evict if mode=='M1' else (p+f)*(miss+flush)+f*evict
            factor=F(k+1,k+1-d)
            bound=(2 if mode=='M1' else F(2*(p+f),min(p,f)))*factor
            if mode=='M1':
                assert np.all(miss[:,None]*factor.denominator<=adjusted*factor.numerator)
            assert np.all(alg[:,None]*bound.denominator<=adjusted*bound.numerator)
            def peak(opt):
                return str(max(F(int(a),int(b)) if b else F(0) for a,b in zip(alg,opt)))
            yield [name,mode,p,f,d,k,len(seqs),len(delta),str(bound),peak(adjusted[:,0]),peak(adjusted.min(axis=1)),0]

def regimes():
    for name,n,edges,d,length in [
        ('edge',2,[(0,1)],1,7),
        ('C4',4,[(0,1),(1,2),(2,3),(3,0)],1,5),
        ('K22',4,[(i,j) for i in range(2) for j in (2,3)],2,5),
        ('star1',6,[(i,0) for i in range(1,6)],1,3),
        ('star2',6,[(i,0) for i in range(1,6)],2,3),
        ('K23',5,[(i,j) for i in (0,1,2) for j in (3,4)],2,3)]:
        seqs=list(product(range(n),repeat=length))
        seqs.extend([tuple(range(n))*12,(0,1)*32])
        seqs.extend(tuple(rng.randrange(n) for _ in range(32)) for _ in range(64))
        yield from check(name,n,edges,d,seqs,sorted({d,d+1,2*d,5*d,10*d}))

def cyclic():
    for d in range(1,5):
        for k in range(d,11):
            n=k+1
            edges=[(i,n) for i in range(n)]
            seq=tuple(range(n))*128
            a=sum(fifo(edges,k,seq))
            opt=128*(n-d)+d
            assert a==256*n-k
            if k<=5:
                delta,t=transitions(n+1,edges,d,'M1',1,1)
                cost=np.zeros(len(delta),dtype=np.int64)
                for x in reversed(seq):cost=(t[x]+cost[None,:]).min(axis=1)
                assert cost[0]==opt
            limit=F(2*n,n-d)
            assert F(a,opt)<limit
            yield [d,k,128,a,opt,str(F(a,opt)),str(limit),int(k<=5)]

def rational():
    # One phase entered with the prior active set. State j names the
    # unique absent leaf, d is the absorbing cold leaf. A miss moves the
    # hole uniformly to one of the d prior residents.
    rows=[]
    for d in [2,4,8,16]:
        prob=[F(1)]+[F(0)]*d;expected=F(0)
        for _ in range(d+65):
            for j in range(d):
                fault=prob[j];expected+=fault
                prob=[v+fault/d if i!=j else F(0) for i,v in enumerate(prob)]
        assert sum(prob)==1 and expected==d*prob[-1]
        # Mark: after a fault among j eligible victims, one is cold,
        # otherwise the victim's rank leaves 1,...,j-1 candidates.
        mark=[F(0)]
        for j in range(1,d+1):
            mark.append(1+sum(mark,F(0))/j)
        harmonic=sum((F(1,j) for j in range(1,d+1)),F(0))
        assert mark[d]==harmonic
        rows.append(dict(d=d,cycles=d+65,fifo=d,random_finite=str(expected),
            random_absorbed=str(prob[-1]),random_until_absorption=d,mark=str(harmonic)))
    return rows
for file,headers,records in [
    ('opt','case,mode,p,f,d,k,sequences,starts,bound,peak_same,peak_arbitrary,violations',regimes()),
    ('cyclic','d,k,cycles,m1,opt,finite_ratio,limit,dp_crosscheck',cyclic())]:
    with (out/(file+'.csv')).open('w') as f:
        w=csv.writer(f);w.writerow(headers.split(','));w.writerows(records)
(out/'rational.json').write_text(json.dumps(rational(),indent=2))
