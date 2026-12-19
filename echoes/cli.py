import argparse
import json
from pathlib import Path
import numpy as np
from . import N, layer, decision, compile_qasm, infer, cx


def plan(spec, rows):
    state, obs = spec['state'],spec['observables']
    if not obs or len(set(obs))!=len(obs):
        raise ValueError("need distinct observables")
    budget = spec['budget']
    if type(budget)!=int or budget<=0:
        raise ValueError("need positive integer budget")
    unit = spec.get('unit','shots')
    if unit not in ('shots','cx'):
        raise ValueError("unit must be shots or cx")
    terms = spec['terms']
    if not terms:
        raise ValueError("missing terms")
    compile_qasm(state,obs[0],layer(terms,1))
    def cost(k):
        return len(obs)*N*(1 if unit=='shots' else cx(layer(terms,k))*k*(N-1)//2)
    if not cost(1):
        raise ValueError("use shots for zero-CX evolutions")
    left = budget
    signals = {}
    sizes = {}
    if spec.get('mode','pool') not in ('max','zero','pool'):
        raise ValueError('bad estimator')
    sent = set()
    actions = []
    unresolved = []
    for stage in range(2):
        if not stage:
            k = 1
            reps = max(1,left//cost(k)//3) if left>=cost(k) else 0
        else:
            action = decision(signals[1],left,cost(1))
            if action=='stop':
                break
            k = 4 if action=='change' and left>=cost(4) else 1
            reps = left//cost(k)
        if not reps:
            unresolved.append({'reason':'insufficient budget for a grid'})
            break
        actions.append('pilot' if not stage else 'change' if k==4 else 'repeat')
        gates = layer(terms,k)
        requests = []
        y = np.zeros((len(obs),N))
        for j,o in enumerate(obs):
            for t in range(N):
                key = f'{stage}/{j}/{t}'
                sent.add(key)
                if key not in rows:
                    requests.append(dict(id=key,observable=o,t=t,k=k,shots=reps,
                                         qasm=compile_qasm(state,o,gates*(t*k))))
                    continue
                plus,minus = rows[key]
                if any(type(v)!=int or v<0 for v in (plus,minus)) or plus+minus!=reps:
                    raise ValueError(f"wrong counts at {key}")
                y[j,t] = (plus-minus)/reps
        if requests:
            if rows.keys()-sent:
                raise ValueError("unknown or premature outcomes")
            return dict(action=actions[-1],history=actions,requests=requests)
        left -= cost(k)*reps
        if k in signals:
            y = (signals[k]*pilot+y*reps)/(pilot+reps)
        sizes[k] = sizes.get(k,0)+reps
        signals[k] = y
        pilot = reps
    if rows.keys()-sent:
        raise ValueError("unknown outcomes")
    result = infer(signals,spec.get('threshold',.25),spec.get('mode','pool')) if signals else dict(lines=[],unresolved=[])
    if signals:
        # Union over both possible fixed schedules, channels, frequencies
        # and complex components, including the mean-subtraction projection.
        w = np.hanning(N)
        basis = np.exp(-2j*np.pi*np.outer(np.arange(4*N+1),np.arange(N))/(8*N))*w
        basis = 2*(basis-basis.mean(axis=1,keepdims=True))/w.sum()
        weights = [-1/3,4/3] if len(sizes)==2 and spec.get('mode')=='zero' else [1/len(sizes)]*len(sizes)
        variance = sum(a*a/n for a,n in zip(weights,sizes.values()))
        radius = np.sqrt(2*variance*np.log(8*len(obs)*len(basis)/.05)
                         *np.max(np.sum(abs(basis)**2,axis=1)))
        result['amplitude_radius_95'] = float(radius)
        for line in result['lines']:
            line['above_noise_bound'] = bool(line['amplitude']>radius)
    result['unresolved'].extend(unresolved)
    return dict(action='stop',history=actions,remaining=left,**result)


def main():
    parser = argparse.ArgumentParser(description="Emit pending OpenQASM jobs or score completed jobs")
    parser.add_argument('spec',type=Path)
    parser.add_argument('counts',type=Path,nargs='?')
    args = parser.parse_args()
    def distinct(pairs):
        d = dict(pairs)
        if len(d)!=len(pairs):
            raise ValueError("duplicate JSON key")
        return d
    def read(p):
        return json.loads(p.read_text(),object_pairs_hook=distinct)
    print(json.dumps(plan(read(args.spec),read(args.counts) if args.counts else {}),indent=2))
