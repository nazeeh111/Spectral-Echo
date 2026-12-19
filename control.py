"""Secondary paired always-switch control, added during acquisition."""
from study import acquire, families, caps, gzip, json, perf_counter_ns

with gzip.open("control.jsonl.gz","wt") as f:
    for seed in [*range(8),*range(100,120)]:
        for i in range(len(families)):
            for unit in caps:
                t = perf_counter_ns()
                b = acquire(i,seed,'fixed',unit)
                print(json.dumps([seed,i,unit,'fixed',b,perf_counter_ns()-t]),file=f)
