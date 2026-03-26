#!/usr/bin/env python3
"""
Plot the asymptotic complexity comparison between the exhaustive article method
and the free-order graph method.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def article_complexity(n: int) -> float:
    return (2.0 ** n) * (n ** 0.5)


def graph_free_complexity(n: int, floors: int, tau: int) -> float:
    return (floors ** 2) * (tau ** 2) * (n ** 4)


def plot_complexities(
    n_values: Sequence[float],
    floors: int,
    tau: int,
    output_path: Path,
) -> None:
    y_article = [article_complexity(n) for n in n_values]
    y_graph = [graph_free_complexity(n, floors, tau) for n in n_values]

    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5), facecolor="#f7f7f7")
    line_specs = (
        (y_article, "#c0392b", r"Article: $2^N\sqrt{N}$"),
        (y_graph, "#1f77b4", rf"Graph free: $F^2\tau^2N^4$ with $F={floors}$, $\tau={tau}$"),
    )

    for ax in axes:
        ax.set_facecolor("white")
        for y_values, color, label in line_specs:
            ax.plot(
                n_values,
                y_values,
                color=color,
                linewidth=3.2,
                label=label,
            )
        ax.set_xlabel(r"Block size $N$", fontsize=18, fontweight="bold")
        ax.tick_params(axis="both", labelsize=14)
        ax.grid(True, which="major", axis="both", color="#dddddd", linewidth=0.9)

    axes[0].set_ylabel("Asymptotic value", fontsize=18, fontweight="bold")
    axes[0].set_title("Linear Scale", fontsize=20, fontweight="bold", pad=14)

    axes[1].set_yscale("log")
    axes[1].set_ylabel("Asymptotic value (log scale)", fontsize=18, fontweight="bold")
    axes[1].set_title("Log Scale", fontsize=20, fontweight="bold", pad=14)
    axes[1].grid(True, which="minor", axis="y", color="#eeeeee", linewidth=0.6)
    axes[1].legend(
        fontsize=14,
        frameon=True,
        facecolor="white",
        edgecolor="#333333",
        loc="upper left",
    )

    fig.suptitle("Complexity Comparison", fontsize=26, fontweight="bold", y=0.98)

    fig.text(
        0.5,
        0.02,
        r"Caption: complexity comparison between the exhaustive article method and the free-order graph method.",
        ha="center",
        fontsize=14,
    )
    fig.tight_layout(rect=(0.02, 0.06, 0.98, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=240, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    floors = 22
    tau = 3
    n_values = [2 + 0.1 * k for k in range(int((50 - 2) / 0.1) + 1)]
    output_path = RESULTS_DIR / "complexity_comparison.png"

    plot_complexities(n_values=n_values, floors=floors, tau=tau, output_path=output_path)
    print(f"Wrote {output_path.resolve()}")


if __name__ == "__main__":
    main()
