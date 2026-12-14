<p align="center"><img src="assets/logo.png" width="120" alt="Psychopompus logo"></p>

# Operational-self toys

These are the four toy scripts behind Section 10 and Appendix A of **"Does Predictive Processing Dissolve the Hard Problem?"** by Enguelberth Jiménez Mora (October 2026): https://psychopompus.substack.com/p/does-predictive-processing-dissolve

Section 10 proposes an *operational self*: a hub of the internal representation, defined by coverage, controllability and stability. These scripts check its structure in toy simulations. Every system is linear-Gaussian except the reinforcement network of Proposition 4. **There is no data from brains or machines.**

## Files

| Script | What it computes (article, Appendix A) |
|---|---|
| `selfhub.py` | Proposition 1 (covariance alone cannot tell a self factor from an exogenous one); a first version of Proposition 2 (reafference learning time, 8 channels, mean of 5 seeds); a first version of Proposition 3; Proposition 4 (preferential attachment with a head start) |
| `selfhub2.py` | Proposition 3 as published: regression in the simulation and in closed form (discrete Lyapunov), against the dither as instrument, for stable loop gains |
| `prop5_boundary.py` | Proposition 5: which variables the action moves, found by a lag-one conditional-information test with the dither |
| `check_misc.py` | Proposition 4 single-run maxima, the rerun of the 8-channel Proposition 2 setting, and the Proposition 5 null calibration |

## Run

    pip install -r requirements.txt
    python selfhub.py
    python selfhub2.py
    python prop5_boundary.py
    python check_misc.py

The seeds are fixed throughout. `check_misc.py` imports `prop5_boundary.py` from the same folder. It also imports `pa_runs`, the network-growth function, from `review/section10_toys.py`.

**`section10_toys.py` is not in this repository.** Alisha Rigsby wrote it as an independent re-run of Section 10, and the article prints it in full. To run `check_misc.py`, copy it from the article into `review/section10_toys.py`. Running another person's code unmodified reproduces that computation; it is not an independent check.

## Re-run check

On 14 December 2026 all four scripts were re-run, unchanged, with Python 3.12.10, numpy 2.5.5 and scipy 1.18.1 on Windows. **Every number that the article attributes to these scripts came out identical** at the precision the article prints:
- **Proposition 1:** mean off-diagonal covariance 0.998 in both scenarios; top eigenvalues 8.23 and 0.25 (S) and 8.24 and 0.25 (W); loading +1.000 and −0.002.
- **Proposition 2:** the 8-channel means of 5 runs were 29,566, 3,118, 286 and 27 (`selfhub.py`). The rerun in `check_misc.py` gave 29,864, 3,248, 300 and 31, with single-run sd 2,483, 241, 30 and 10.
- **Proposition 3:** all eight regression, closed-form and instrument triples (`selfhub2.py`).
- **Proposition 4:** the full table of 12 cells (`selfhub.py`), and the single-run maxima and the fitness table (`check_misc.py`).
- **Proposition 5:** every mean χ and every exact-recovery share (`prop5_boundary.py`); the null calibration, 5/2/2 and 7/5/4 flags in 3,000 runs (`check_misc.py`).

**Not produced by these four scripts:**
- the numbers the article marks as coming from the independent script (see above);
- the Monte Carlo check of the learner's stability, which was a one-off calculation that was not saved.

The full printed output of that re-run is in `reference-results/`.

`selfhub.py` also prints a closed loop at κ = 1.0. That is a unit root, which the article excludes ("only gains with g·β < 1 are used").

## Provenance

- **Who wrote the code.** Claude (Anthropic), an AI assistant, wrote and ran these four scripts to my specifications, in claude.ai sessions from 19 to 22 October 2026.
- **What is mine.** The question, the operational-self idea, the design decisions and the interpretation.
- **How the files were recovered.** On 14 December 2026, three scripts were recovered verbatim from the saved session transcript (`selfhub.py`, `selfhub2.py`, `check_misc.py`) and one from the session's saved files (`prop5_boundary.py`). Nothing in them has been changed. The results of the original runs were not saved, so the "Re-run check" above compares new runs with the numbers printed in the article.

## Licence

MIT: see `LICENSE`.

## Citing

Jiménez Mora, E. (2026). *Does Predictive Processing Dissolve the Hard Problem? Why does it feel like something to be a predictive system?* Substack, October 2026. Code: this repository.
