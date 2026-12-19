import csv
from pathlib import Path

names = dict(single='Tuned single',repeat='Adaptive repetition',mix='Half mixture',
             fixed='Always switch',adapt='Adaptive step',strang='Symmetric',
             fourth='Fourth order',shadow='Pauli shadows',pai='TE-PAI shadows')
with open('results.csv') as f:
    data = {(r['budget'],r['policy']):r for r in csv.DictReader(f) if r['estimator']=='pool'}
with Path('paper/table.tex').open('w') as f:
    for p,name in names.items():
        cells = [f"{float(data[u,p][key]):.3f}" for u in ('shots','cx') for key in ('matched','hits','fp')]
        print(' & '.join([name]+cells)+r'\\',file=f)
    print(r'\bottomrule',file=f)
