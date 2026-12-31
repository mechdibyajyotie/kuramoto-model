"""Generate the phase portraits and locking illustration for the introduction."""
import numpy as np

from common import BLUE, GREY, RED, panel, plt, rk4, save


def plot_isolated_oscillators():
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.8), layout="constrained")
    angle = np.linspace(0, 2 * np.pi, 500)
    axes[2].plot(np.cos(angle), np.sin(angle), "--", color=GREY, linewidth=1)

    def passive(state, damping):
        position, velocity = state
        return np.array([velocity, -position - 2 * damping * velocity])

    def stuart_landau(state, _time):
        real, imag = state
        radial_rate = 0.45 * (1 - real**2 - imag**2)
        return np.array([radial_rate * real - imag, real + radial_rate * imag])

    for start, color in [(0.45, BLUE), (1.45, RED)]:
        initial = np.array([start, 0.0])
        trajectories = (
            rk4(lambda state, _: passive(state, 0), initial, 0, 2 * np.pi, 2 * np.pi / 1000, record=True)[1],
            rk4(lambda state, _: passive(state, 0.22), initial, 0, 22, 0.01, record=True)[1],
            rk4(stuart_landau, initial, 0, 10, 0.01, record=True)[1],
        )
        for ax, trajectory in zip(axes, trajectories):
            ax.plot(*trajectory.T, color=color)
            ax.scatter(*initial, color=color, edgecolor="white", linewidth=0.7, s=27, zorder=4)

    titles = ["Undamped harmonic", "Damped harmonic", "Stuart–Landau"]
    for index, (ax, title) in enumerate(zip(axes, titles)):
        panel(ax, chr(ord("a") + index), x=0, y=1.035)
        ax.set(title=title, xlim=(-1.6, 1.6), ylim=(-1.6, 1.6), aspect="equal",
               xticks=[-1, 0, 1], yticks=[-1, 0, 1])
        ax.set_xlabel(r"$x$" if index < 2 else r"$\mathrm{Re}\,Q$")
        ax.set_ylabel(r"$\dot x$" if index < 2 else r"$\mathrm{Im}\,Q$")
        ax.grid(True, axis="both", which="major")
    save(fig, "intro_cycles")


def plot_pair_locking():
    fig, (interaction, dynamics) = plt.subplots(1, 2, figsize=(8.2, 2.65), layout="constrained")
    phase = np.linspace(0, 2 * np.pi, 500)
    mismatch = 1.0
    strong_coupling = 1.5
    fixed_phase = np.arcsin(mismatch / strong_coupling)
    for coupling, color, style in [(0.6, RED, "--"), (strong_coupling, BLUE, "-")]:
        interaction.plot(phase, coupling * np.sin(phase), style, color=color, label=fr"$K={coupling:g}$")
        time, difference = rk4(lambda phi, _: mismatch - coupling * np.sin(phi),
                               np.array([0.0]), 0, 21, 0.01, record=True)
        dynamics.plot(time, difference[:, 0], style, color=color)

    interaction.axhline(mismatch, color=GREY, linewidth=1, label=r"$\Delta\omega=1$")
    interaction.scatter(fixed_phase, mismatch, color=BLUE, zorder=3, s=28)
    interaction.scatter(np.pi - fixed_phase, mismatch, facecolor="white", edgecolor=BLUE, zorder=3, s=28)
    interaction.set(xlabel=r"Phase difference $\phi$ (rad)", ylabel=r"Coupling term $K\sin\phi$",
                    xlim=(0, 2 * np.pi), ylim=(-1.65, 2.1), xticks=[0, np.pi, 2 * np.pi],
                    xticklabels=["0", r"$\pi$", r"$2\pi$"])
    interaction.legend(loc="lower left")
    dynamics.axhline(fixed_phase, color=GREY, linewidth=1, linestyle=":")
    dynamics.text(20.5, fixed_phase + 0.8, r"$\phi_*$", color=BLUE, ha="right")
    dynamics.set(xlabel="Time", ylabel=r"Unwrapped $\phi$ (rad)", xlim=(0, 21), ylim=(-0.45, 19.7),
                 yticks=[0, 2 * np.pi, 4 * np.pi, 6 * np.pi],
                 yticklabels=["0", r"$2\pi$", r"$4\pi$", r"$6\pi$"])
    panel(interaction, "a", x=0, y=1.035)
    panel(dynamics, "b", x=0, y=1.035)
    save(fig, "intro_pair")


if __name__ == "__main__":
    plot_isolated_oscillators()
    plot_pair_locking()
