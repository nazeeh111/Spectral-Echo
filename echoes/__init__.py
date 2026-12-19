"""Small spin circuit compiler and grid-only inference."""
from functools import reduce
import numpy as np

P = dict(zip("IXYZ", map(np.array, [
    [[1,0],[0,1]], [[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]])))
N = 48
DT = .5
RES = 2*np.pi/(N*DT)


def matrix(word):
    return reduce(np.kron, (P[c] for c in word))


def layer(terms, k, order=1, dt=DT):
    if k < 1 or int(k) != k or order not in (1,2,4):
        raise ValueError("invalid formula")
    raw = [(p, float(a)*dt/k) for p,a in terms.items()]
    if order == 1:
        return raw
    half = [(p,a/2) for p,a in raw[:-1]]
    second = half + raw[-1:] + half[::-1]
    if order == 2:
        return second
    s = 1/(2-2**(1/3))
    return [(p,a*w) for w in (s,1-2*s,s) for p,a in second]


def cx(layer):
    return sum(2*(len(p.strip())-p.count('I')-1) for p,_ in layer)


def compile_qasm(state, obs, gates):
    """Product state in 01+-, Pauli observable, exp(-iaP) list. q[0] left."""
    n = len(state)
    if not n or set(state)-set("01+-"):
        raise ValueError("bad state")
    lines = ['OPENQASM 2.0;', 'include "qelib1.inc";', f'qreg q[{n}];', f'creg c[{n}];']
    def emit(op, i):
        lines.append(f"{op} q[{i}];")
    for i,b in enumerate(state):
        if b in '1-':
            emit('x',i)
        if b in '+-':
            emit('h',i)
    def basis(p, undo=False):
        if len(p)!=n or set(p)-P.keys() or set(p)=={'I'}:
            raise ValueError("bad Pauli")
        for i,b in enumerate(p):
            if b=='Y' and not undo:
                emit('sdg',i)
            if b in 'XY':
                emit('h',i)
            if b=='Y' and undo:
                emit('s',i)
        return [i for i,b in enumerate(p) if b!='I']
    for p,a in gates:
        if not np.isfinite(a):
            raise ValueError("invalid angle")
        ids = basis(p)
        chain = [f'cx q[{i}],q[{ids[-1]}];' for i in ids[:-1]]
        lines.extend(chain)
        emit(f'rz({2*a!r})',ids[-1])
        lines.extend(chain[::-1])
        basis(p,True)
    basis(obs)
    lines.append("measure q -> c;")
    return '\n'.join(lines)+'\n'


def decision(y=None, remaining=0, cost=1):
    if remaining < cost:
        return "stop"
    if y is None:
        return "pilot"
    z = np.asarray(y,float)
    amp = 2*np.abs(np.fft.rfft(z-z.mean(axis=-1,keepdims=True),axis=-1)).max()/N
    return "change" if amp>=.32 else "repeat"


def candidates(y, mode="pool"):
    """y maps substeps to channel by time arrays. No Hamiltonian access."""
    if mode=='zero' and len(y)>1:
        lo,hi = min(y),max(y)
        z = (hi*y[hi]-lo*y[lo])/(hi-lo)
    else:
        z = np.mean(list(y.values()),axis=0)
    w = np.hanning(N)
    f = np.abs(np.fft.rfft((z-z.mean(axis=-1,keepdims=True))*w,n=N*8))*2/w.sum()
    a = f.max(axis=0) if mode=='max' else np.sqrt((f*f).mean(axis=0))
    peaks, rejected = [], []
    for i in np.argsort(-a):
        if 0<i<len(a)-1 and a[i]>a[i-1] and a[i]>=a[i+1]:
            freq = float(i*RES/8)
            if i<8 or len(a)-1-i<8 or any(abs(freq-x)<RES-1e-10 for x,_ in peaks):
                rejected.append([freq,float(a[i])])
            else:
                peaks.append([freq,float(a[i])])
    return peaks,rejected


def infer(y, threshold=.25, mode="pool"):
    if not np.isfinite(threshold) or threshold<0:
        raise ValueError("invalid threshold")
    peaks,other = candidates(y,mode)
    hits = [dict(gap=x, amplitude=a, band=[x-.065,x+.065]) for x,a in peaks if a>=threshold]
    unresolved = [dict(frequency=x,reason="edge or below resolution") for x,a in other if a>=threshold]
    if not hits:
        unresolved.append(dict(reason="no resolved peak above threshold"))
    return dict(lines=hits, unresolved=unresolved, resolution=RES,
                assumptions="in band, negligible shared bias; bands are scoring diagnostics")
