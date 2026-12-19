"""Replay indexed sums. Truth is constructed only after candidate generation."""
import csv
import gzip
import json
from itertools import chain
from collections import defaultdict
from time import perf_counter_ns
import numpy as np
from echoes import candidates, N
from study import system, truth, caps, policies, unpack, families

modes = ('pool','max','zero')


def match(peaks,gaps):
    unused = list(gaps)
    rows = []
    for f,a in sorted(peaks):
        g = next((x for x in unused if abs(f-x)<=.13),None)
        if g is not None:
            unused.remove(g)
        rows.append((a,int(g is None),0 if g is None else abs(g-f)))
    return rows


def events(sample):
    # Suppression spacing > twice tolerance, so no target can be claimed
    # twice, and deleting low peaks leaves every other assignment unchanged.
    rows = [(a,b,d,j) for j,x in enumerate(sample) for a,b,d in x[0]]
    return np.array(sorted(rows,reverse=True),float).reshape(-1,4).T


def tune(sample):
    a,b,_,_ = events(sample)
    n = np.count_nonzero(b.cumsum()<=.25*len(sample))
    while n and n<len(a) and a[n-1]==a[n]:
        n -= 1
    hits = int(n-b[:n].sum())
    # highest threshold attaining optimum
    j = np.flatnonzero(b[:n]==0)
    return hits,float(a[j[-1]]) if j.size else 1e100


def froc(sample,boot):
    a,b,_,index = events(sample)
    ends = np.flatnonzero(np.r_[a[1:]!=a[:-1],True])
    ans = []
    for chunk in np.array_split(boot,16):
        w = chunk[:,index.astype(int)]
        fp = (w*b).cumsum(1)[:,ends]
        tp = (w*(1-b)).cumsum(1)[:,ends]
        goal = .25*len(sample)
        for x,y in zip(fp,tp):
            ans.append(np.interp(goal,np.r_[0,x],np.r_[0,y],right=np.nan)/len(sample))
    return np.array(ans)


def summary(x):
    finite = x[np.isfinite(x)]
    return [float(x[0]),*map(float,np.percentile(finite[1:],[2.5,97.5]))] if len(finite)>1 else [float(x[0]),np.nan,np.nan]


def analyze():
    methods = policies+['fixed']
    changes = defaultdict(list)
    adaptive = {}
    data = defaultdict(list)
    exact = {}
    seen = set()
    with gzip.open('records.jsonl.gz','rt') as log, gzip.open('control.jsonl.gz','rt') as control:
        for row in chain(log,control):
            seed,i,unit,p,blocks,ns = json.loads(row)
            if p=='adapt':
                adaptive[seed,i,unit] = blocks
                if seed>=100:
                    changes[unit,i].append(blocks[-1]['k']==4)
            if p=='fixed':
                original = adaptive[seed,i,unit]
                assert original[0]==blocks[0] and (original[-1]['k']==1 or original==blocks)
            key = (seed,i,unit,p)
            assert key not in seen
            seen.add(key)
            shots = 2+N*sum(int(np.sum(b['n'])) for b in blocks)
            gates = 2+sum(b['cx'] for b in blocks)
            assert (shots if unit=='shots' else gates)<=caps[unit]
            for mode in modes:
                start = perf_counter_ns()
                peaks,_ = candidates(unpack(blocks),mode)
                inference = perf_counter_ns()-start
                if (seed,i) not in exact:
                    exact[seed,i] = truth(system(i,seed))
                gaps,_ = exact[seed,i]
                data[unit,p,mode].append((match(peaks,gaps),len(gaps),shots,gates,
                    max(b['depth'] for b in blocks),ns/1e6,inference/1e3,
                    max(b.get('gamma',1.) for b in blocks),i,seed))
    keys = [(s,i) for s in [*range(8),*range(100,120)] for i in range(7)]
    assert all([x[-2:][::-1] for x in data[u,p,m]]==keys for u in caps for p in methods for m in modes)
    print('eigh + projection us (median, p025, p975)',np.percentile([t/1e3 for g,t in exact.values()],[50,2.5,97.5]))
    from echoes import RES
    targets = [x for (seed,i),(g,_) in exact.items() if seed>=100 for x in g]
    print("targets, edge, alias",len(targets),sum(x<RES or 2*np.pi-RES<x<2*np.pi for x in targets),sum(x>=2*np.pi for x in targets))
    for u in caps:
        print(u,"switch counts",[sum(changes[u,i]) for i in range(7)])
    rng = np.random.default_rng(942)
    boot = np.ones((401,140))
    for i in range(7):
        boot[1:,i::7] = rng.multinomial(20,[.05]*20,400)
    fields = 'matched hits fp targets error coverage abstain shots cx depth simulation_ms analysis_us max_weight'.split()
    with open('results.csv','w') as out,open('families.csv','w') as sub:
        w = csv.writer(out,lineterminator='\n')
        v = csv.writer(sub,lineterminator='\n')
        w.writerow(['budget','estimator','policy','setting','threshold']+[f+s for f in fields for s in ('','_low','_high')])
        v.writerow(['budget','estimator','policy','family','hits','fp','targets','abstain'])
        for unit in caps:
            for mode in modes:
                tuned = {p:tune(data[unit,p,mode][:56]) for p in methods}
                winner = max(policies[:3],key=lambda p:tuned[p][0])
                curves = {}
                for label in ['single']+methods:
                    p = winner if label=='single' else label
                    cut = tuned[p][1]
                    sample = data[unit,p,mode][56:]
                    rows = []
                    for ev,n,*meta in sample:
                        ds = [d for a,b,d in ev if a>=cut and not b]
                        fp = sum(b for a,b,d in ev if a>=cut)
                        rows.append([len(ds),fp,n,sum(ds),sum(d<=.065 for d in ds),int(not ds and not fp),*meta[:-2]])
                    rows = np.array(rows)
                    means = (boot@rows/140).T
                    with np.errstate(invalid='ignore',divide='ignore'):
                        means[3:5] /= means[0]
                    curves[label] = froc(sample,boot)
                    metrics = np.array([summary(x) for x in [curves[label],*means]])
                    w.writerow([unit,mode,label,p,cut,*metrics.round(6).ravel()])
                    for i,f in enumerate(families):
                        v.writerow([unit,mode,label,f,*rows[i::7].mean(0)[[0,1,2,5]].round(5)])
                print(unit,mode,'adapt-fixed',np.round(summary(curves['adapt']-curves['fixed']),5))
                print(unit,mode,winner,'adapt-single',np.round(summary(curves['adapt']-curves['single']),5))


if __name__=='__main__':
    analyze()
