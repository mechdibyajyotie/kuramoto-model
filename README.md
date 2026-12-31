# Dynamical Analysis of the Kuramoto Model

**Dibyajyoti Mech** · Summer Research Programme 2023 · IISER Kolkata  
Supervisor: Dr. Rumi De

[Read the report (PDF)](report.pdf) · [LaTeX source](report.tex) · [Simulation code](code/) · [Numerical results](results/)

## Motivation

How do individual oscillators with different natural frequencies spontaneously develop a common rhythm? What is the minimum coupling needed for locking, and how does that change when noise disturbs the collective rhythm?

The Kuramoto model provides a tractable setting for these questions. The report follows the problem from the phase difference of two oscillators to the mean field of a large population. It distinguishes **frequency locking** (a common mean frequency) from **phase coherence** (clustering of phases), and tests analytical predictions against numerical simulations.

![Phase slipping and locking for an oscillator pair, and the onset of mean-field coherence for Lorentzian and Gaussian frequency distributions](assets/synchronization-overview.svg)

*Left: phase-flow curves for a pair at fixed detuning; filled and open markers are stable and unstable fixed points. Right: lines join the noise-free continuum predictions, with finite-population simulations shown as open circles (N = 10,000). Data: [results/p2_kuramoto.json](results/p2_kuramoto.json).*

## The model

For $N$ globally coupled phase oscillators with natural frequencies $\omega_i$ and coupling $K$,

$$
\dot{\theta}_i=\omega_i+\frac{K}{N}\sum_{j=1}^{N}\sin(\theta_j-\theta_i),
\qquad
re^{i\psi}=\frac{1}{N}\sum_{j=1}^{N}e^{i\theta_j}.
$$

The order parameter $r\in[0,1]$ measures collective phase coherence. Independent phase diffusion is introduced in the stochastic model, with diffusion coefficient $D=T^2/2$ in the report's noise convention.

## Inside the report

| Part | Topics | Explore the figures |
| --- | --- | --- |
| **Introduction** | Self-sustained oscillations, phase reduction and the transition from individual to coupled rhythms | [Limit cycles](figures/intro_cycles.pdf) · [Phase locking and slipping](figures/intro_pair.pdf) |
| **I · Dynamical analysis** | Two- and three-oscillator systems; fixed points, linear stability, bifurcations, partial and global frequency locking | [Two-oscillator phase portraits](figures/p1_two_portraits.pdf) · [Three-oscillator bifurcations](figures/p1_three_bif.pdf) |
| **II · Mean-field model** | Hamiltonian embedding, continuum self-consistency, coherence, noise, finite-size fluctuations and numerical integration | [Continuum predictions](figures/p2_kuramoto.pdf) · [Noise and frequency disorder](figures/p2_noise_lorentz.pdf) |

### Selected results

| Regime | Analytical result |
| --- | --- |
| Two oscillators, symmetric coupling | Stable phase locking for $K>\lvert\Delta\omega\rvert$; phase slips below threshold |
| Noise-free continuum with even, smooth, unimodal frequency density $g$ | Onset of collective coherence at $K_c=2/[\pi g(0)]$ |
| Noise-free Lorentzian frequencies of width $\gamma$ | $r=\sqrt{1-K_c/K}$ above threshold, where $K_c=2\gamma$ |
| Lorentzian frequencies with independent phase diffusion | Threshold shifts to $K_c=2(\gamma+D)$ |

The report compares these predictions with numerical trajectories, evaluates convergence of Euler, Heun and stochastic Taylor methods, and examines finite-size effects on the order parameter.

## Reproducibility

- [code/](code/) contains Python simulations, plotting routines and verification scripts. The computational appendix in the report maps the scripts to their corresponding figures.
- [figures/](figures/) contains the generated PDF figures; [results/](results/) preserves numerical summaries and verification logs.
- [report.tex](report.tex) is the LaTeX entry point, with other TeX files containing the chapters and references.

From the repository root, install NumPy, SciPy, Matplotlib and SciencePlots in your Python environment. A LaTeX distribution with the packages used by the report and its plotting scripts is also needed.

```bash
python -m pip install numpy scipy matplotlib SciencePlots

# Regenerate the introductory figures.
python3 code/intro_figures.py

# Rebuild the report; repeat until references settle.
pdflatex -halt-on-error report.tex
pdflatex -halt-on-error report.tex
```

## Citation

If you use the report, figures or accompanying calculations, please cite the project report.

**Plain text**

```text
Mech, D. (2023). Dynamical Analysis of the Kuramoto Model.
Summer Research Project Report, Indian Institute of Science Education
and Research (IISER) Kolkata.
https://github.com/mechdibyajyotie/kuramoto-model
```

**BibTeX**

```bibtex
@techreport{mech2023kuramoto,
  author      = {Mech, Dibyajyoti},
  title       = {Dynamical Analysis of the {Kuramoto} Model},
  institution = {Indian Institute of Science Education and Research, Kolkata},
  type        = {Summer Research Project Report},
  year        = {2023},
  url         = {https://github.com/mechdibyajyotie/kuramoto-model}
}
```
