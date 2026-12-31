"""Measure coherence and frequency locking in two Kuramoto systems."""
import argparse
from pathlib import Path

import numpy as np


def measure(frequencies, coupling, phases, step, transient, window):
    """Average r and measure unwrapped phase velocities in the rotating frame."""
    def velocity(angles):
        unit_vectors = np.exp(1j * angles)
        return frequencies + coupling * (unit_vectors.mean() * unit_vectors.conj()).imag

    burn_steps = round(transient / step)
    sample_steps = round(window / step)
    if burn_steps < 1 or sample_steps < 1:
        raise ValueError("Use a time step smaller than the transient and the window.")
    total_coherence = 0.0
    for index in range(burn_steps + sample_steps):
        if index == burn_steps:
            start = phases.copy()
        a = velocity(phases)
        b = velocity(phases + step * a / 2)
        c = velocity(phases + step * b / 2)
        d = velocity(phases + step * c)
        phases = phases + step * (a + 2*b + 2*c + d) / 6
        if index >= burn_steps:
            total_coherence += abs(np.exp(1j * phases).mean())
    return total_coherence / sample_steps, (phases - start) / (step * sample_steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=3000, help="population size")
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--window", type=float, default=100.0, help="time after the transient")
    parser.add_argument("--tolerance", type=float, default=0.02, help="frequency tolerance")
    parser.add_argument("--output", type=Path, help="save population frequencies as a CSV")
    args = parser.parse_args()
    if args.size < 2 or min(args.step, args.window, args.tolerance) <= 0:
        parser.error("Use at least two oscillators and positive time and frequency scales.")
    quantiles = (np.arange(args.size) + 0.5) / args.size
    systems = [
        ("Pair", np.array([-0.5, 0.5]), 3 / np.sqrt(8), np.zeros(2)),
        ("Population", 0.5 * np.tan(np.pi * (quantiles - 0.5)), 3.0,
         np.random.default_rng(5).uniform(0, 2*np.pi, args.size)),
    ]
    for name, natural, coupling, initial in systems:
        coherence, measured = measure(natural, coupling, initial, args.step, 200, args.window)
        locked = np.mean(abs(measured) < args.tolerance)
        print(f"{name:10}  mean coherence {coherence:.5f}  locked fraction {locked:.4f}")
        if name == "Population" and args.output:
            np.savetxt(args.output, np.column_stack((natural, measured)), delimiter=",",
                       header="natural_frequency,mean_angular_velocity", comments="")


if __name__ == "__main__":
    main()
