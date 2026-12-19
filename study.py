"""Acquisition and scoring live outside the inference package."""
import gzip
import json
import ctypes as ct
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from echoes import matrix, layer, cx, decision, N, DT

families = 'commuting noncommuting close alias null stochastic shared'.split()
policies = 'one two four repeat mix adapt strang fourth shadow pai'.split()
caps = {'shots':1152,'cx':108288}
obs = [matrix(p) for p in ('ZI','IZ')]


def system(i, seed):
    r = np.random.default_rng([831,i,seed])
    a,b,c = r.uniform([.75,.23,.29],[1.24,.54,.68])
    name = families[i]
    if name=='null':
        return dict(ZI=a,IZ=b,ZZ=c)
    if name=='alias':
        a += 2.7
    if name=='close':
        return dict(XI=a,IX=a+.05*b,XX=.101+.02*c)
    if name=='commuting':
        return dict(XI=a,IX=b,XX=c)
    return dict(XI=a,IX=b,ZZ=c)


def truth(terms):
    h = sum(a*matrix(p) for p,a in terms.items())
    start = perf_counter_ns()
    e,v = np.linalg.eigh(h)
    weights = {}
    for o,m in enumerate(obs):
        B = v.conj().T@m@v
        for i,j in zip(*np.triu_indices(4,1)):
            d = round(float(e[j]-e[i]),8)
            weights.setdefault(d,np.zeros(2,complex))[o] += 2*v[0,i]*v[0,j].conjugate()*B[i,j]
    gaps = sorted(d for d,s in weights.items() if d and max(abs(s))>=.15)
    return gaps,perf_counter_ns()-start


def trace(gates,k,scale):
    u = np.eye(4)
    for p,a in gates:
        u = np.cos(a*scale)*u-1j*np.sin(a*scale)*matrix(p)@u
    step = np.linalg.matrix_power(u,k)
    z = np.empty((4,N),complex)
    z[:,0] = [1,0,0,0]
    for t in range(1,N):
        z[:,t] = step@z[:,t-1]
    return np.clip([np.sum(z.conj()*(m@z),axis=0).real for m in obs],-1,1)


def shadows(terms,scale,noise,pai,unit,r):
    # Sample signed Pauli rotations and local random Pauli measurements.
    # On the two supported Z marginals, non-Z bases contribute zero.
    k = 4
    gates = layer(terms,k)
    delta = max(.38, max(2*abs(a) for _,a in gates)*1.05)
    probs = []
    for p,a in gates:
        x = 2*abs(a)
        b = np.sin(x)/np.sin(delta)
        c = (1-np.cos(x)-b*(1-np.cos(delta)))/2
        g = 1-2*c
        probs.append((p,b/g,-c/g,g))
    blocks,used = [],2
    while True:
        left = caps[unit]-used
        size = left//N if unit=='shots' else min(64,1+left//2256)
        if not size:
            break
        times = np.tile(np.arange(N),size)
        n = len(times)
        mass = np.empty((n,4))
        sign = np.ones(n)
        counts = np.zeros(n,np.int32)
        codes = dict(XI=2,IX=1,XX=3,ZI=-2,IZ=-1,ZZ=-3)
        args = [np.array([codes[p] for p,a in gates],np.int32),
                np.array([a for p,a in gates],float),
                np.array([b for p,b,c,g in probs]),
                np.array([c for p,b,c,g in probs]),
                r.random(int(times.sum())*12 if pai else 1),mass,sign,counts]
        if len(gates)!=3 or N!=48 or k!=4:
            raise ValueError("kernel expects three terms and 48 x 4 grid")
        kernel().propagate(n,int(pai),ct.c_double(scale),ct.c_double(delta),
                           *(ct.c_void_p(x.ctypes.data) for x in args))
        costs = (counts if unit=='cx' else np.ones(n,int)).reshape(-1,N).sum(1)
        take = int(np.sum(costs.cumsum()<=left))
        if not take:
            break
        used += int(costs[:take].sum())
        bits = (mass.T.cumsum(0)[:3]<r.random(n)).sum(0)
        values = 1-2*np.array([bits//2,bits%2])
        values *= 1-2*(r.random((2,n))<(1-np.exp(-noise*counts))/2)
        mask = r.integers(3,size=(2,n))==0
        gamma = np.prod([p[3] for p in probs]) if pai else 1.
        weighted = 3*values*mask*sign*gamma**(times*k)
        blocks.append((weighted[:,:take*N].reshape(2,take,N).sum(1),
                       counts[:take*N].reshape(take,N)))
        if take<size:
            break
    counts = np.concatenate([b for _,b in blocks])
    return dict(k=k,n=len(counts),s=sum(a for a,_ in blocks).tolist(),
                cx=int(counts.sum()),depth=int(counts.max()),gamma=float(gamma**((N-1)*k)))


from functools import cache


@cache
def kernel():
    lib = ct.CDLL(str(Path(__file__).with_name('kernel.so').resolve()))
    lib.propagate.restype = None
    return lib


def acquire(i,seed,policy,unit):
    terms = system(i,seed)
    scale = 1.12 if families[i]=='shared' else 1.
    noise = .009 if families[i]=='stochastic' else 0.
    r = np.random.default_rng([917,i,seed,policies.index('adapt' if policy=='fixed' else policy),int(unit=='cx')])
    # Two known-state attempts, one with a cancelling CX pair. One lost readout.
    blocks = []
    left = caps[unit]-2
    if policy in ('pai','shadow'):
        blocks.append(shadows(terms,scale,noise,policy=='pai',unit,r))
    else:
        order = dict(strang=2,fourth=4).get(policy,1)
        k = dict(two=2,four=4).get(policy,1)
        for stage in range(2):
            gates = layer(terms,k,order)
            depth = cx(gates)*k*(N-1)
            cost = N if unit=='shots' else depth*N//2
            div = 2 if policy=='mix' else 3 if policy in ('repeat','adapt','fixed') else 1
            n = left//cost
            if not stage:
                n //= div
            if not n:
                break
            reps = [n//2,n-n//2]
            if stage and policy=='repeat':
                best = int(np.argmax(y.var(axis=1)))
                reps[best] = n-n//4
                reps[1-best] = n//4
            mu = trace(gates,k,scale)*np.exp(-noise*np.arange(N)*depth/(N-1))
            num = np.array(reps)[:,None]
            sums = 2*r.binomial(num,(1+mu)/2)-num
            blocks.append(dict(k=k,n=reps,s=sums.tolist(),cx=depth*N*n//2,depth=depth))
            left -= cost*n
            y = sums/np.maximum(num,1)
            if stage or div==1:
                break
            if policy in ('mix','fixed') or (policy=='adapt' and decision(y,left,cost*4)=='change'):
                k = 4
    return blocks


def unpack(blocks):
    totals = {}
    for b in blocks:
        s,n = totals.get(b['k'],(0,0))
        totals[b['k']] = s+np.array(b['s']),n+np.asarray(b['n']).reshape(-1,1)
    return {k:s/n for k,(s,n) in totals.items()}


def generate():
    with gzip.open('records.jsonl.gz','wt') as out:
        for seed in [*range(8),*range(100,120)]:
            for i in range(len(families)):
                for unit in caps:
                    for policy in policies:
                        t = perf_counter_ns()
                        b = acquire(i,seed,policy,unit)
                        row = [seed,i,unit,policy,b,perf_counter_ns()-t]
                        print(json.dumps(row, separators=(',',':')),file=out)
            print(seed,flush=True)


if __name__=='__main__':
    generate()
