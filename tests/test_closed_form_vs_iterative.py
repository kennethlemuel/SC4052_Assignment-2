from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pagerank.graph_builder import get_toy_graphs
from pagerank.pagerank_closed_form import solve_pagerank_closed_form
from pagerank.pagerank_iterative import solve_pagerank_power_iteration


def test_iterative_and_closed_form_match_on_small_graphs() -> None:
    graph = get_toy_graphs()["hub_authority"]
    for p in (0.05, 0.15, 0.5, 0.85):
        iterative = solve_pagerank_power_iteration(
            graph=graph,
            p=p,
            tolerance=1e-12,
            max_iter=2000,
        )
        closed_form = solve_pagerank_closed_form(
            graph=graph,
            p=p,
            tolerance=1e-12,
            max_iter=2000,
            dense_inverse_threshold=100,
        )
        assert np.allclose(iterative.scores, closed_form.scores, atol=1e-10)
        assert np.isclose(closed_form.scores.sum(), 1.0)
