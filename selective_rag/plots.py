"""Plotting utilities for the reliability diagram and risk–coverage curve.

Saves figures to disk; does not call plt.show() so it works headlessly.
Requires matplotlib.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def reliability_diagram(
    bins_conf: np.ndarray,
    bins_acc: np.ndarray,
    counts: np.ndarray,
    *,
    label: str = "",
    out_path: str | Path = "reliability_diagram.png",
) -> None:
    """Bar chart of mean confidence vs mean accuracy per bin."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib is required for plotting: pip install matplotlib") from exc

    fig, ax = plt.subplots(figsize=(5, 5))
    valid = ~np.isnan(bins_conf)
    width = 1.0 / len(bins_conf)
    ax.bar(
        bins_conf[valid],
        bins_acc[valid],
        width=width * 0.8,
        color="steelblue",
        alpha=0.7,
        label="Accuracy",
    )
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.set_xlabel("Mean confidence")
    ax.set_ylabel("Fraction correct")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"Reliability diagram{' — ' + label if label else ''}")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def risk_coverage_plot(
    coverage_list: list[np.ndarray],
    risk_list: list[np.ndarray],
    labels: list[str],
    *,
    out_path: str | Path = "risk_coverage.png",
) -> None:
    """Overlaid risk–coverage curves for multiple confidence signals."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("matplotlib is required for plotting: pip install matplotlib") from exc

    fig, ax = plt.subplots(figsize=(6, 4))
    for cov, risk, label in zip(coverage_list, risk_list, labels):
        ax.plot(cov, risk, lw=2, label=label)
    ax.set_xlabel("Coverage (fraction answered)")
    ax.set_ylabel("Risk (error rate on answered)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Risk–coverage curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
