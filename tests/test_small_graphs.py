from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pagerank.graph_builder import build_graph_from_adjacency_dict
from pagerank.pagerank_iterative import solve_pagerank_power_iteration


def test_pagerank_is_a_probability_distribution() -> None:
    graph = build_graph_from_adjacency_dict(
        {
            "A": ["B", "C"],
            "B": ["C"],
            "C": ["A"],
        },
        name="distribution_test",
    )
    result = solve_pagerank_power_iteration(graph=graph, p=0.15, tolerance=1e-12, max_iter=1000)
    assert np.isclose(result.scores.sum(), 1.0)
    assert np.all(result.scores >= 0.0)


def test_symmetric_nodes_receive_equal_pagerank() -> None:
    graph = build_graph_from_adjacency_dict(
        {
            "A": ["B", "C"],
            "B": ["A", "C"],
            "C": ["A", "B"],
        },
        name="symmetric_triangle",
    )
    result = solve_pagerank_power_iteration(graph=graph, p=0.15, tolerance=1e-12, max_iter=1000)
    expected = np.full(3, 1.0 / 3.0)
    assert np.allclose(result.scores, expected, atol=1e-10)
