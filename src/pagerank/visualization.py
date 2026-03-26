from __future__ import annotations

import os
from pathlib import Path
from typing import Union

_default_mpl_dir = Path(os.environ.get("MPLCONFIGDIR", Path.cwd() / ".mpl-cache"))
_default_mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_default_mpl_dir))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _prepare_path(output_path: Union[str, Path]) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_convergence(
    residual_history: list[float],
    output_path: Union[str, Path],
    title: str,
) -> None:
    if not residual_history:
        return
    path = _prepare_path(output_path)
    plt.figure(figsize=(7, 4.5))
    plt.plot(range(1, len(residual_history) + 1), residual_history, marker="o", linewidth=1.5)
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel("L1 residual")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_p_sweep_scores(
    sweep_frame: pd.DataFrame,
    output_path: Union[str, Path],
    title: str,
    top_n: int = 5,
) -> None:
    path = _prepare_path(output_path)
    reference = sweep_frame.loc[sweep_frame["p"] == sweep_frame["p"].min()]
    tracked_nodes = reference.nsmallest(top_n, "rank")["node_label"].tolist()

    plt.figure(figsize=(8, 5))
    for node_label in tracked_nodes:
        subset = sweep_frame.loc[sweep_frame["node_label"] == node_label].sort_values("p")
        plt.plot(subset["p"], subset["score"], marker="o", linewidth=1.5, label=node_label)

    plt.xlabel("Teleport probability p")
    plt.ylabel("PageRank score")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_p_sweep_ranks(
    sweep_frame: pd.DataFrame,
    output_path: Union[str, Path],
    title: str,
    top_n: int = 5,
) -> None:
    path = _prepare_path(output_path)
    reference = sweep_frame.loc[sweep_frame["p"] == sweep_frame["p"].min()]
    tracked_nodes = reference.nsmallest(top_n, "rank")["node_label"].tolist()

    plt.figure(figsize=(8, 5))
    for node_label in tracked_nodes:
        subset = sweep_frame.loc[sweep_frame["node_label"] == node_label].sort_values("p")
        plt.plot(subset["p"], subset["rank"], marker="o", linewidth=1.5, label=node_label)

    plt.gca().invert_yaxis()
    plt.xlabel("Teleport probability p")
    plt.ylabel("Rank position (1 = highest)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_top_nodes_bar(
    top_frame: pd.DataFrame,
    output_path: Union[str, Path],
    title: str,
    value_column: str = "score",
) -> None:
    path = _prepare_path(output_path)
    plt.figure(figsize=(9, 5))
    plt.bar(top_frame["node_label"], top_frame[value_column])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel(value_column.replace("_", " ").title())
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_runtime_summary(
    runtime_frame: pd.DataFrame,
    output_path: Union[str, Path],
    title: str,
) -> None:
    if runtime_frame.empty:
        return
    path = _prepare_path(output_path)
    labels = runtime_frame["label"].tolist()
    values = runtime_frame["runtime_seconds"].tolist()

    plt.figure(figsize=(10, 5))
    plt.bar(labels, values)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Runtime (seconds)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()
