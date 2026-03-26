from __future__ import annotations

from typing import Dict, Literal, Union

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from .graph_builder import WebGraph
from .pagerank_closed_form import solve_pagerank_closed_form
from .pagerank_iterative import solve_pagerank_power_iteration
from .utils import PageRankResult


def compare_pagerank_vectors(
    reference: np.ndarray,
    candidate: np.ndarray,
    top_k: int = 20,
) -> dict[str, float]:
    reference = np.asarray(reference, dtype=float).reshape(-1)
    candidate = np.asarray(candidate, dtype=float).reshape(-1)
    if reference.shape != candidate.shape:
        raise ValueError("Both PageRank vectors must have the same shape.")

    reference_order = np.argsort(-reference)
    candidate_order = np.argsort(-candidate)
    top_k = min(top_k, reference.size)
    reference_top = set(reference_order[:top_k])
    candidate_top = set(candidate_order[:top_k])

    spearman_value = spearmanr(reference, candidate).statistic
    kendall_value = kendalltau(reference, candidate).statistic

    return {
        "l1_error": float(np.linalg.norm(reference - candidate, ord=1)),
        "l2_error": float(np.linalg.norm(reference - candidate, ord=2)),
        "max_abs_error": float(np.max(np.abs(reference - candidate))),
        "spearman_rho": float(spearman_value) if spearman_value is not None else float("nan"),
        "kendall_tau": float(kendall_value) if kendall_value is not None else float("nan"),
        "top_k_overlap_fraction": float(len(reference_top & candidate_top) / top_k),
    }


def run_p_sweep(
    graph: WebGraph,
    p_values: list[float],
    solver: Literal["iterative", "closed_form"] = "iterative",
    tolerance: float = 1e-10,
    max_iter: int = 500,
    dense_inverse_threshold: int = 250,
) -> tuple[pd.DataFrame, list[PageRankResult]]:
    records: list[Dict[str, Union[float, int, str]]] = []
    results: list[PageRankResult] = []

    for p in p_values:
        if solver == "iterative":
            result = solve_pagerank_power_iteration(
                graph=graph,
                p=p,
                tolerance=tolerance,
                max_iter=max_iter,
            )
        else:
            result = solve_pagerank_closed_form(
                graph=graph,
                p=p,
                tolerance=tolerance,
                max_iter=max_iter,
                dense_inverse_threshold=dense_inverse_threshold,
            )

        results.append(result)
        rank_order = np.argsort(-result.scores)
        ranks = np.empty_like(rank_order)
        ranks[rank_order] = np.arange(1, len(rank_order) + 1)

        for index, score in enumerate(result.scores):
            records.append(
                {
                    "graph": graph.name,
                    "solver": solver,
                    "p": float(p),
                    "node_index": int(index),
                    "node_label": graph.index_to_node[index],
                    "score": float(score),
                    "rank": int(ranks[index]),
                }
            )

    return pd.DataFrame.from_records(records), results


def compute_rank_stability(
    sweep_frame: pd.DataFrame,
    top_k: int = 20,
) -> pd.DataFrame:
    required_columns = {"p", "node_index", "score"}
    if not required_columns.issubset(sweep_frame.columns):
        raise ValueError(f"sweep_frame must include columns {required_columns}.")

    unique_ps = sorted(sweep_frame["p"].unique())
    records: list[dict[str, float]] = []

    indexed_frames: dict[float, pd.DataFrame] = {
        float(p): subset.sort_values("node_index").reset_index(drop=True)
        for p, subset in sweep_frame.groupby("p")
    }

    for left_index, p_left in enumerate(unique_ps):
        left_frame = indexed_frames[float(p_left)]
        left_scores = left_frame["score"].to_numpy()
        left_top = set(left_frame.nlargest(top_k, "score")["node_index"].tolist())

        for p_right in unique_ps[left_index + 1 :]:
            right_frame = indexed_frames[float(p_right)]
            right_scores = right_frame["score"].to_numpy()
            right_top = set(right_frame.nlargest(top_k, "score")["node_index"].tolist())

            spearman_value = spearmanr(left_scores, right_scores).statistic
            kendall_value = kendalltau(left_scores, right_scores).statistic
            records.append(
                {
                    "p_left": float(p_left),
                    "p_right": float(p_right),
                    "top_k": int(top_k),
                    "top_k_overlap_fraction": float(len(left_top & right_top) / min(top_k, len(left_scores))),
                    "spearman_rho": float(spearman_value) if spearman_value is not None else float("nan"),
                    "kendall_tau": float(kendall_value) if kendall_value is not None else float("nan"),
                    "mean_abs_score_delta": float(np.mean(np.abs(left_scores - right_scores))),
                }
            )

    return pd.DataFrame.from_records(records)


def solver_comparison_frame(
    graph: WebGraph,
    p_values: list[float],
    tolerance: float = 1e-10,
    max_iter: int = 500,
    dense_inverse_threshold: int = 250,
    top_k: int = 20,
) -> pd.DataFrame:
    records: list[Dict[str, Union[float, int, str]]] = []
    for p in p_values:
        iterative = solve_pagerank_power_iteration(
            graph=graph,
            p=p,
            tolerance=tolerance,
            max_iter=max_iter,
        )
        closed_form = solve_pagerank_closed_form(
            graph=graph,
            p=p,
            tolerance=min(tolerance, 1e-12),
            max_iter=max_iter,
            dense_inverse_threshold=dense_inverse_threshold,
        )
        metrics = compare_pagerank_vectors(iterative.scores, closed_form.scores, top_k=top_k)
        metrics.update(
            {
                "graph": graph.name,
                "p": float(p),
                "iterative_runtime_seconds": float(iterative.runtime_seconds),
                "closed_form_runtime_seconds": float(closed_form.runtime_seconds),
                "iterative_iterations": int(iterative.iterations),
                "closed_form_iterations": int(closed_form.iterations),
            }
        )
        records.append(metrics)

    return pd.DataFrame.from_records(records)
