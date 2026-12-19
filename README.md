# CV-2026

Portable LaTeX lecture sources now live in `sources/`.

The repository keeps two parallel views of the course:

- `Week_01` ... `Week_15` are student-facing delivery folders for PDFs and notebooks.
- `sources/` is the self-contained LaTeX authoring project that can be opened in Cursor, copied into Overleaf/Prism, or versioned here.

## LaTeX Authoring Layout

- `sources/template.tex`: shared document skeleton used by every lecture
- `sources/style.sty`: shared style, packages, macros, and defaults
- `sources/references.bib`: shared bibliography for all lectures
- `sources/figures/`: shared figure folder for all lectures
- `sources/syllabus/`: syllabus source files
- `sources/week_01` ... `sources/week_15`: one lecture root per week

## Workflow

Open `sources/` in Cursor and compile any `sources/week_XX/main.tex` with LaTeX Workshop.
Each week folder has:

- `main.tex`: the compile target and lecture metadata
- `content.tex`: week-specific content

All paths are relative to `sources/`, so that folder can be copied into Overleaf or Prism without restructuring.

If `latexmk` is unavailable locally, the project still compiles with:

1. `pdflatex main.tex`
2. `biber main`
3. `pdflatex main.tex`
4. `pdflatex main.tex`

## Research — uncertainty and active visual evidence acquisition

This repository also contains experiments on an observer network that estimates
whether a classifier's proposed answer is correct, whether further computation
could help, and what additional evidence is worth acquiring. The student remains
responsible for the final classification. The observer can accept the answer, use
a later training checkpoint, or reveal a previously covered image region.

### Method

The observer represents its uncertainty with a scalar certainty
$c=P(Y=h\mid S)$ for the student's current class $h$, and a conditional
distribution $r_k=P(Y=k\mid Y\ne h,S)$ over alternative classes. For a fixed
student, the expected utility of revealing quadrant $j$ is

$$
\Delta_j=(1-c)\sum_{k\ne h}r_k R_{jk}-cL_j-\lambda_j,
$$

where $R_{jk}$ estimates the probability of recovering class $k$ if it is the
true alternative, $L_j$ estimates the risk of spoiling the current answer if
it is correct, and $\lambda_j$ is the acquisition cost. A local spatial encoder
and ordered class-pair embeddings predict these conditional response probabilities.
Training supervises the true-class column with binary cross-entropy and a
pairwise ranking loss on legal reveals with different outcomes. At inference
the class probabilities weight the recovery matrix, and the observer can stop
when no legal reveal has a positive expected net benefit.

### Preliminary evidence

In the ten-seed [sequential CIFAR-10 experiment](research/answer_uncertainty/sequential_cifar_report.md),
the joint categorical belief readout improved utility over the joint direct
readout by 0.00515 (95% seed interval [0.00217, 0.00814]). The first
factorized alternatives selector improved forced patch accuracy by only 0.508
additional correct answers per 1,000 reveals relative to uniform alternative
weights (95% seed interval [−0.048, 1.064]). These experiments motivate explicit
class-dependent recovery estimates.

The first **three-epoch spatial pilot**, seed 200, completed with the redesigned
architecture. The table gives forced-reveal post-acquisition accuracy on the
15,000 internal states and the 50,000 official CIFAR-10 test states.

| Selector | Internal | Official test |
|---|---:|---:|
| Uniform legal quadrant | 70.72% | 70.51% |
| Concatenation selector | 70.98% | 70.97% |
| Matched spatial direct | 70.83% | 70.58% |
| Class-conditioned, F learned weights | 71.22% | 70.79% |
| Same model, F exchanged weights | 71.22% | 70.77% |
| Same model, F uniform weights | 71.29% | 70.83% |

See the [single-seed pilot summary](research/answer_uncertainty/hypothesis_guided_reveal_pilot_seed_200.json). This is a single-seed pilot at a reduced training budget. There is insufficient
evidence to establish a benefit from alternative identities, and the full
ten-seed, 25-epoch CUDA experiment is pending. The planned analysis compares
paired utility, recovery and damage rates, and confidence intervals across both
evaluation splits.

### Reproduction and reporting

- [Full experiment specification](research/answer_uncertainty/hypothesis_guided_reveal_spec.md)
- [L40 multi-GPU instructions](research/answer_uncertainty/HYPOTHESIS_GUIDED_REVEAL_L40.md)
- [Full CUDA launcher](research/answer_uncertainty/run_hypothesis_guided_reveal_full.py)

The launcher trains one seed per GPU worker, resumes completed seeds, creates
a detailed report and figures, and publishes the compact results on the
experiment branch when launched with `--publish`. The frozen feature caches
and per-image arrays are transferred separately.
