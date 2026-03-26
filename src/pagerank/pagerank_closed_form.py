from __future__ import annotations

from time import perf_counter
from typing import Optional

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from .graph_builder import WebGraph, to_dense_stochastic_matrix
from .utils import PageRankResult, normalize_distribution, validate_teleport_probability


def solve_pagerank_closed_form(
    graph: WebGraph,
    p: float = 0.15,
    teleport_vector: Optional[np.ndarray] = None,
    dense_inverse_threshold: int = 250,
    tolerance: float = 1e-12,
    max_iter: Optional[int] = 500,
) -> PageRankResult:
    validate_teleport_probability(p)
    uniform = graph.uniform_teleport
    teleport = normalize_distribution(teleport_vector) if teleport_vector is not None else uniform
    rhs = p * teleport
    start_time = perf_counter()

    if graph.num_nodes <= dense_inverse_threshold:
        stochastic = to_dense_stochastic_matrix(graph)
        system_matrix = np.eye(graph.num_nodes, dtype=float) - (1.0 - p) * stochastic
        inverse = np.linalg.inv(system_matrix)
        scores = p * (inverse @ teleport)
        scores = normalize_distribution(np.maximum(scores, 0.0))
        residual_vector = system_matrix @ scores - rhs
        residual = float(np.linalg.norm(residual_vector, ord=1))
        runtime = perf_counter() - start_time
        return PageRankResult(
            scores=scores,
            iterations=1,
            residual=residual,
            convergence_history=[residual],
            runtime_seconds=runtime,
            method="dense_inverse_formula",
            p=p,
            metadata={"dense_inverse_threshold": dense_inverse_threshold},
        )

    dangling_mask = graph.dangling.astype(float)

    def matvec(vector: np.ndarray) -> np.ndarray:
        vector = np.asarray(vector, dtype=float).reshape(-1)
        dangling_mass = float(dangling_mask @ vector)
        return vector - (1.0 - p) * (graph.transition @ vector + dangling_mass * uniform)

    operator = LinearOperator(
        shape=(graph.num_nodes, graph.num_nodes),
        matvec=matvec,
        dtype=float,
    )
    residual_history: list[float] = []

    def callback(value: float) -> None:
        residual_history.append(float(value))

    scores, info = gmres(
        operator,
        rhs,
        atol=tolerance,
        rtol=tolerance,
        restart=50,
        maxiter=max_iter,
        callback=callback,
        callback_type="pr_norm",
    )
    runtime = perf_counter() - start_time

    if info != 0:
        raise RuntimeError(
            f"GMRES did not converge for graph {graph.name!r}. info={info}, last_residual={residual_history[-1] if residual_history else 'n/a'}."
        )

    scores = normalize_distribution(np.maximum(np.asarray(scores, dtype=float), 0.0))
    final_residual = float(np.linalg.norm(matvec(scores) - rhs, ord=1))
    if not residual_history:
        residual_history = [final_residual]

    return PageRankResult(
        scores=scores,
        iterations=len(residual_history),
        residual=final_residual,
        convergence_history=residual_history,
        runtime_seconds=runtime,
        method="linear_system_gmres",
        p=p,
        metadata={
            "dense_inverse_threshold": dense_inverse_threshold,
            "gmres_max_iter": max_iter,
            "gmres_tolerance": tolerance,
        },
    )
