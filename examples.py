import json
import numpy as np
from echoes.cli import plan
from echoes import layer
from study import trace


def run(name):
    rng = np.random.default_rng(302)
    spec = json.load(open(name+'.json'))
    counts = {}
    for _ in range(3):
        result = plan(spec,counts)
        print(result['action'])
        if result['action']=='stop':
            print(result)
            break
        k = result['requests'][0]['k']
        y = trace(layer(spec['terms'],k),k,1.)
        for job in result['requests']:
            _,j,t = map(int,job['id'].split('/'))
            n = job['shots']
            plus = int(rng.binomial(n,(1+y[j,t])/2))
            counts[job['id']] = [plus,n-plus]
    with open(name+'-counts.json','w') as file:
        json.dump(counts,file,indent=1)


if __name__=='__main__':
    for name in ['example','stationary']:
        run(name)
