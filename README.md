# temp-answer-flip

> ⚠️ This repo is for submission to the **AAAI MATH4AI workshop** under single-blind review. If you come to the repo from a paper in the **ACL template** with a slightly different title, the code for that version is not yet available. Thank you.

Code for the paper **The Entropy Cost of Answer Flips under Label Merging and Temperature Scaling** (Bin Hu), AAAI MATH4AI workshop.

A language model's answer to a closed question is often scored by adding the probabilities of several single-token forms of the same label (`Yes`, `yes`, `␣Yes`, ...). Temperature never changes the order of individual tokens, but it can change which merged label wins, several times. The paper shows:

- **Classical bound.** With `n` forms per label, the merged winner flips at most `n-1` times, and this is attained. The number of sign changes of a running count over the tokens sorted by logit bounds the flips of each question from one forward pass.
- **Margin–flip trade-off.** If the winner leads by at least `ε` in each of the `k+1` intervals cut by `k` flips, then `k κ(ε) ≤ H(T_k) − H(T_0) ≤ ln n + h((1+ε)/2) ≤ ln(2n)` with `κ(ε) = ε ln((1+ε)/(1−ε))` and `h` the binary entropy. For fixed `ε` the maximum is `Θ(log n)`.
- **Placement.** The `n-1` unrestricted flips can be placed exactly at any prescribed temperatures.

Every number and figure in the paper is produced by the scripts below. Random seeds are fixed.

## Setup

```bash
pip install -r requirements.txt
```

Python 3.9 or later.

## Numerical checks (`checks/`)

| Script | Paper | Runtime |
|---|---|---|
| `01_examples.py` | Example 1 (six tokens), Prouhet–Thue–Morse family (Appendix E) | seconds |
| `02_prop_c_bound.py` | Proposition C on 400 random instances (Appendix G) | seconds |
| `03_theorem2_placement.py` | Theorem 2, first-order dipole construction at 60-digit precision (Appendix G) | about 1 min |
| `07_theorem2_exact.py` | Theorem 2, exact placement via the implicit function theorem (Appendix D) | seconds |
| `04_theorem1_entropy.py` | Theorem 1(i) on random instances; Theorem 1(ii) with real-valued group weights | seconds |
| `05_synthetic_experiments.py` | Synthetic experiments, Table 2 and Appendix F | a few minutes |
| `06_prop1_check.py` | Proposition 1 (Appendix C), constants and flip counts | seconds |

```bash
cd checks
python 01_examples.py
python 05_synthetic_experiments.py          # 40,000 vectors per setting
python 05_synthetic_experiments.py 5000     # quick run
```

The logit distributions in `05_synthetic_experiments.py` are hand-specified and are not fitted to any model.

## Figures (`figures/`)

| Script | Output |
|---|---|
| `fig1_example.py` | Figure 1, the six-token running example |
| `fig2_entropy_cost.py` | Figure 2, the entropy cost in the (entropy, margin) plane |
| `fig3_bounds.py` | Figure 3, upper and constructive lower bounds against `n` |

```bash
cd figures
python fig1_example.py            # writes fig1.pdf
python fig2_entropy_cost.py       # writes fig2.pdf
python fig3_bounds.py             # writes fig3.pdf
```

The figures use the STIX fonts bundled with matplotlib.
