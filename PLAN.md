# Locked experiment v1

Two spins, |00>, ZI and IZ. Use 48 times j/2 through 23.5 in every arm.
Only the generator gets terms. Analysis gets indexed Pauli estimates, grid,
known substeps per interval and order. Assume positive in-band lines below
2 pi and no unknown common drift for interpretation. Stress both assumptions.
Truth stays with scoring. Combine equal positive angular gaps within 1e-8
before taking maximum channel sinusoid amplitude, require >=0.15. Retain
out-of-band targets. Match in increasing order with tolerance 0.13,
one-to-one maximum cardinality. Resolution 2 pi /24. Suppress closer peaks
and flag shoulders. Report conditional coverage of selected matches with
fixed +/-0.13/2 localization bands, without nominal confidence claims.

Seeds 0..7 per family for tuning, 100..119 for test. Equal family weights.
Commuting, noncommuting, close, alias, stationary, stochastic, common scale.
Per spectrum 1152 attempted shots or 108288 executed CX. Charge one
calibration pair (two CX), failed readouts and all pilots. Complete uniform
sweeps only. Split adaptive arms after about a third. Repeat strongest
channel preferentially in repetition control. In step policy switch from
one to four substeps when max demeaned pilot Fourier amplitude >=0.32,
repeat otherwise. Stop at cap or when no next sweep fits.
Compare Lie 1,2,4 (select best on tuning), symmetric and fourth order,
fixed and adaptive mixtures, adaptive repetition and finite TE-PAI shadows.
Cross pooled and strongest-channel spectra and zero-step signal interpolation
(fallback to sole observed setting). Hann window, 8x padding, local maxima.
Select thresholds by best mean hits under 0.25 mean false peaks on tuning.
Report realized test rates. Separately interpolate held-out FROC curves at
0.25 via randomization between adjacent thresholds, descriptive only.
Bootstrap systems within family, paired across policies, 400 draws, fixed
tuning decisions, percentile 95% intervals. Primary contrast adaptive steps
minus tuned single, pooled estimator. No hardware or speedup inference.
