from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pagerank.graph_builder import build_graph_from_adjacency_dict, to_dense_stochastic_matrix
from pagerank.pagerank_iterative import solve_pagerank_power_iteration


def test_dangling_node_column_becomes_uniform() -> None:
    graph = build_graph_from_adjacency_dict(
        {
            "A": ["B"],
            "B": [],
        },
        name="dangling_column_test",
    )
    stochastic = to_dense_stochastic_matrix(graph)
    dangling_index = graph.node_to_index["B"]
    assert np.allclose(stochastic[:, dangling_index], np.array([0.5, 0.5]))


def test_pagerank_with_dangling_node_is_valid() -> None:
    graph = build_graph_from_adjacency_dict(
        {
            "landing": ["article"],
            "article": ["landing"],
            "archive": [],
        },
        name="dangling_validity_test",
    )
    result = solve_pagerank_power_iteration(graph=graph, p=0.15, tolerance=1e-12, max_iter=1000)
    assert np.isclose(result.scores.sum(), 1.0)
    assert np.all(result.scores >= 0.0)


def test_pagerank_approaches_uniform_when_p_is_high() -> None:
    graph = build_graph_from_adjacency_dict(
        {
            "A": ["B", "C"],
            "B": ["C"],
            "C": ["A"],
        },
        name="high_p_uniformity_test",
    )
    result = solve_pagerank_power_iteration(graph=graph, p=0.999, tolerance=1e-14, max_iter=2000)
    uniform = np.full(graph.num_nodes, 1.0 / graph.num_nodes)
    assert np.allclose(result.scores, uniform, atol=1e-3)
