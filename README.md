# Dynamical Analysis of the Kuramoto Model

Dibyajyoti Mech · Summer Research Programme 2023, IISER Kolkata  
Supervisor: Dr. Rumi De

This research project report explores synchronization in the Kuramoto model of coupled phase oscillators using nonlinear dynamics, analytical derivations and Python numerical simulations. It covers phase locking, bifurcation and stability analysis, the mean-field order parameter, critical coupling, Lorentzian and Gaussian frequency distributions, and stochastic phase diffusion.

[Report (PDF)](report.pdf) · [LaTeX source](report.tex) · [Simulation code](code/) · [Numerical results](results/)

## Motivation

How does a common rhythm emerge from oscillators with different natural frequencies, and how robust is that rhythm to noise? This report studies the onset of synchronization, beginning with phase locking and bifurcations in two- and three-oscillator systems and extending to coherence in a large, globally coupled population.

The Kuramoto model provides a simple description in terms of the phases $\theta_i$ and their collective order parameter $r$:

$$
\dot{\theta}_i=\omega_i+\frac{K}{N}\sum_{j=1}^{N}\sin(\theta_j-\theta_i),
\qquad
re^{i\psi}=\frac{1}{N}\sum_{j=1}^{N}e^{i\theta_j}.
$$

![Phase flow of a coupled pair and the onset of coherence in a large population](assets/kuramoto-scienceplots-contrast.svg)

*Top: phase slipping and locking at unit detuning; filled and open circles denote stable and unstable fixed points. Bottom: continuum predictions (lines) and simulations (open triangles and circles, respectively) for Lorentzian and Gaussian frequency distributions. Dotted lines mark the predicted thresholds. The figure is based on the report and [archived results](results/p2_kuramoto.json).*

## Main results

| Regime | Analytical result |
| --- | --- |
| Two oscillators, symmetric coupling | Stable locking for $K>\lvert\Delta\omega\rvert$ |
| Noise-free continuum, even unimodal frequency density $g$ | $K_c=2/[\pi g(0)]$ |
| Noise-free Lorentzian frequencies of width $\gamma$ | $K_c=2\gamma$; $r=\sqrt{1-K_c/K}$ above threshold |
| Lorentzian frequencies with phase diffusion $D$ | $K_c=2(\gamma+D)$ |

The report also examines the Hamiltonian formulation, finite-size fluctuations and the convergence of stochastic integration schemes.

## Reproducibility

The [computational appendix](report.pdf) maps each calculation to the Python scripts. The README figure can be reproduced with [readme_overview.py](code/readme_overview.py), using NumPy, Matplotlib, SciencePlots, LaTeX with MathPazo and the Poppler SVG converter (`pdftocairo`). To compile the report, run pdfLaTeX on [report.tex](report.tex) until the cross-references settle.

## Citation

If you use the report or accompanying calculations, please cite:

```text
Mech, D. (2023). Dynamical Analysis of the Kuramoto Model.
Summer Research Project Report, Indian Institute of Science Education
and Research (IISER) Kolkata.
https://github.com/mechdibyajyotie/kuramoto-model
```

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
