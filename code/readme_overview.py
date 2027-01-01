"""Generate the README's synchronization figure using SciencePlots and MathPazo.

Requires numpy, matplotlib, SciencePlots, pdfLaTeX with mathpazo, and pdftocairo.
Run from any directory: python code/readme_overview.py
Use --pdf to additionally save a vector PDF for inspection or reuse.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401 — registers the SciencePlots styles
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE = "#376591", "#C06B31"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="Also export vector PDF.")
    args = parser.parse_args()
    data = json.loads((ROOT / "results" / "p2_kuramoto.json").read_text())

    plt.style.use(["science"])
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{mathpazo}",
        "pgf.texsystem": "pdflatex",
        "pgf.preamble": r"\usepackage{mathpazo}",
        "pgf.rcfonts": False,
        "font.family": "serif",
        "font.serif": ["Palatino"],
        "font.size": 15,
        "axes.labelsize": 15,
        "axes.titlesize": 15,
        "legend.fontsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": False,
        "ytick.right": False,
        "legend.frameon": False,
        "svg.fonttype": "path",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10.9, 9.4), layout="constrained")

    # Part I: phase-flow equation, with the same parameters as the report's
    # introductory pair illustration (detuning = 1).
    phi = np.linspace(0, 2 * np.pi, 600)
    delta_omega = 1.0
    for coupling, color, linestyle in ((0.6, ORANGE, "--"), (1.5, BLUE, "-")):
        ax.plot(phi, delta_omega - coupling * np.sin(phi), ls=linestyle,
                color=color, lw=2.0, label=rf"$K={coupling:g}$")
    phi_stable = np.arcsin(delta_omega / 1.5)
    ax.axhline(0, color="0.5", lw=0.8, ls=":")
    ax.plot(phi_stable, 0, "o", ms=9.0, color=BLUE, zorder=5)
    ax.plot(np.pi - phi_stable, 0, "o", ms=9.0, mfc="white", mec=BLUE,
            mew=1.5, zorder=5)
    ax.set(xlim=(0, 2 * np.pi), ylim=(-0.7, 2.65),
           xlabel=r"Phase difference, $\phi$ (rad)", ylabel=r"$\dot{\phi}$")
    ax.set_xticks(np.linspace(0, 2 * np.pi, 5),
                  [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    ax.set_title(r"(a) Two oscillators: phase flow", loc="left")
    ax.legend(loc="upper left", ncol=1)

    # Part II: unchanged numerical and theory values from the archived results.
    k = np.asarray(data["ks"])
    handles = []
    for dist, color, style, marker, theory_key, sim_key, kc_key in (
        ("Lorentzian", BLUE, "-", "^", "r_lor_th", "r_lor_N1e4", "kc_lor"),
        ("Gaussian", ORANGE, "--", "o", "r_gau_th", "r_gau_N1e4", "kc_gau"),
    ):
        bx.plot(k, data[theory_key], color=color, lw=2.0, ls=style)
        bx.plot(k, data[sim_key], marker=marker, ms=7.8, mfc="white", mec=color,
                mew=1.5, ls="none", zorder=3, clip_on=False)
        bx.axvline(data[kc_key], color=color, lw=0.95, ls=":", alpha=0.85)
        handles.append(Line2D([], [], color=color, ls=style, marker=marker,
                              mfc="white", mec=color, mew=1.5, ms=7.8,
                              lw=2.0, label=dist))
    bx.set(xlim=(0, 4), ylim=(0, 1.04), xlabel=r"Coupling strength, $K$",
           ylabel=r"Phase coherence, $r$")
    bx.set_title(r"(b) Population: mean-field onset", loc="left")
    bx.legend(handles=handles, loc="lower right",
              title=r"Simulation markers, $N=10^4$", title_fontsize=12)

    for axis in (ax, bx):
        axis.tick_params(which="both", direction="in", top=False, right=False)
        axis.minorticks_on()

    output = ROOT / "assets" / "kuramoto-scienceplots-markers"
    # Use the PDF from the PGF backend to retain the genuine TeX glyphs in SVG.
    with TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "overview.pdf"
        fig.savefig(pdf, bbox_inches="tight", pad_inches=0.025)
        subprocess.run(["pdftocairo", "-svg", str(pdf), str(output.with_suffix(".svg"))], check=True)
        if args.pdf:
            shutil.copyfile(pdf, output.with_suffix(".pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()
