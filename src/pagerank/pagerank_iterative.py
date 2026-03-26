from __future__ import annotations

from time import perf_counter
from typing import Optional

import numpy as np

from .graph_builder import WebGraph
from .utils import PageRankResult, normalize_distribution, validate_teleport_probability


def solve_pagerank_power_iteration(
    graph: WebGraph,
    p: float = 0.15,
    tolerance: float = 1e-10,
    max_iter: int = 500,
    initial_distribution: Optional[np.ndarray] = None,
    teleport_vector: Optional[np.ndarray] = None,
) -> PageRankResult:
    validate_teleport_probability(p)
    if tolerance <= 0:
        raise ValueError("tolerance must be positive.")
    if max_iter <= 0:
        raise ValueError("max_iter must be positive.")

    uniform = graph.uniform_teleport
    teleport = normalize_distribution(teleport_vector) if teleport_vector is not None else uniform
    scores = (
        normalize_distribution(initial_distribution)
        if initial_distribution is not None
        else teleport.copy()
    )

    convergence_history: list[float] = []
    dangling_mask = graph.dangling
    start_time = perf_counter()
    residual = np.inf

    for iteration in range(1, max_iter + 1):
        dangling_mass = float(scores[dangling_mask].sum())
        propagated = graph.transition @ scores
        updated = (1.0 - p) * (propagated + dangling_mass * uniform) + p * teleport
        updated = normalize_distribution(updated)
        residual = float(np.linalg.norm(updated - scores, ord=1))
        convergence_history.append(residual)
        scores = updated
        if residual < tolerance:
            runtime = perf_counter() - start_time
            return PageRankResult(
                scores=scores,
                iterations=iteration,
                residual=residual,
                convergence_history=convergence_history,
                runtime_seconds=runtime,
                method="power_iteration",
                p=p,
                metadata={"tolerance": tolerance, "max_iter": max_iter},
            )

    runtime = perf_counter() - start_time
    return PageRankResult(
        scores=scores,
        iterations=max_iter,
        residual=residual,
        convergence_history=convergence_history,
        runtime_seconds=runtime,
        method="power_iteration",
        p=p,
        metadata={
            "tolerance": tolerance,
            "max_iter": max_iter,
            "converged": False,
        },
    )
