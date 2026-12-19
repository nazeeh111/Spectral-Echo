# Spectral Echo

Generate OpenQASM 2 circuits, choose a second batch from measured counts, and estimate observable angular gaps on a uniform time grid. Everything runs locally. The study uses simulated spin systems. See [the paper](paper/main.pdf), [locked design](PLAN.md), [paired contrasts](summary.txt) and [all policy and estimator combinations](results.csv).

At 0.25 false peaks per spectrum, step adaptation recovered 0.743 vs 0.721 gaps for the tuned single under a shot cap, 0.779 vs 0.721 under a CX cap. Both paired intervals include zero. The secondary fixed switch schedule tied adaptation. For example, adaptive repetition reached 0.836 under shots. There is no evidence here for a general advantage from feedback.

## Run from a checkout

Use Python 3.10 or newer. Analysis was tested with 3.12 and NumPy 2.3.5.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
spectral-echo example.json > pilot.json
spectral-echo example.json example-counts.json
spectral-echo stationary.json stationary-counts.json
python -m unittest -v
```

The example spends 384 shots on 48 times and two observables. The largest pilot Fourier amplitude crosses 0.32, so the next 768 shots use four substeps per half-time interval. RMS pooling finds 0.720 and 2.291 radians per unit time. The diagonal example repeats the coarse grid, stops and returns an unresolved spectrum. Regenerate those two count files with `python examples.py`.

## Supply an experiment

Copy example.json. Specify a product string over 0, 1, +, - and equal-length nonidentity Pauli words. The leftmost letter addresses q[0]. The order of the terms in the JSON object is circuit order. Keep the exact specification unchanged for a run. A budget is an integer upper bound in shots or cx (set unit). CX costs count emitted logical gates before routing. The CLI uses balanced channel batches, without the benchmark's calibration allowance. Set mode to pool, max or zero. The default score threshold 0.25 is illustrative. Calibrate it for your application.

Execute each pending QASM string for its requested shots. Multiply measured eigenvalues over nonidentity sites to get parity, mapping bit zero to +1. Reverse display order first if the backend prints the highest index on the left. Save a JSON object mapping each job id (stage/channel/time index) to [plus_count, minus_count]. Pass that file as the second argument and append later counts to the same object. Previously supplied jobs are skipped. Never combine different specifications or submit a partial job as complete. The tool has no provider connection. Failed device attempts require external accounting before resubmission.

The returned frequency band is a fixed scoring diagnostic. The separate 95% amplitude radius assumes independent bounded parity shots with fixed means. For each possible schedule, center the complex window coefficients, apply Hoeffding separately to their real and imaginary parts and union over both tails, components, channels, frequencies and two branches. Combine component radii in quadrature. RMS and max cannot increase the largest channel error. This bounds sampled Fourier noise including after peak selection. It does not bound aliasing, step bias, leakage or common drift. Close lines can merge without a visible second maximum.

## Reproduce the study

```sh
python analyze.py
python table.py
cd paper
pdflatex -halt-on-error main.tex
pdflatex -halt-on-error main.tex
```

Replay needs only NumPy and the two compressed logs. Each JSON line gives seed, family index in study.py order, budget unit, policy, blocks and elapsed simulation nanoseconds. Each block gives substeps k, sweeps n per observable (a scalar for shared shadows), channel-by-time signed sums s, total cx and maximum serial CX depth. Shadows store sufficient weighted sums and maximum-time norm gamma. Two fixed calibration attempts including one failed readout and two CX are added per row. The logs support spectral replay, not reconstruction of individual random bases. Truth is reconstructed by the scorer using the recorded system index. Timing fields vary on replay.

The results file contains means and paired stratified percentile limits. Matched is hits per spectrum at 0.25 false peaks using held-out interpolation. All subsequent metrics use tuning thresholds. Error is mean absolute localization error among matches, coverage uses the fixed half-width 0.065 among those matches, and abstain counts empty selections. Undefined ratios are NaN. Families are broken out in families.csv. The single row reuses the best tuning setting. The kernel is optional for replay.

To simulate again, use a fresh checkout since these commands replace the logs.

```sh
cc -O3 -shared -fPIC kernel.c -o kernel.so -lm
python study.py
python control.py
python analyze.py
```

The kernel supports only the study's three-term systems. Candidate TE-PAI sweeps are costed before execution. Only affordable whole sweeps enter the log. Simulation timings include proposal work. Gamma growth is severe here. This limited comparator does not explore optimized angle schedules. No hardware performance or scaling is inferred.
