from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional

import numpy as np
import scipy.sparse as sp

from .utils import uniform_distribution


@dataclass
class WebGraph:
    transition: sp.csc_matrix
    dangling: np.ndarray
    out_degree: np.ndarray
    index_to_node: list[str]
    node_to_index: dict[str, int]
    name: str = "graph"

    @property
    def num_nodes(self) -> int:
        return len(self.index_to_node)

    @property
    def uniform_teleport(self) -> np.ndarray:
        return uniform_distribution(self.num_nodes)


def build_graph_from_indexed_edges(
    rows: list[int],
    cols: list[int],
    index_to_node: list[str],
    out_degree: np.ndarray,
    name: str = "graph",
) -> WebGraph:
    if not index_to_node:
        raise ValueError("Graph must contain at least one node.")

    num_nodes = len(index_to_node)
    adjacency = sp.coo_matrix(
        (np.ones(len(rows), dtype=float), (rows, cols)),
        shape=(num_nodes, num_nodes),
        dtype=float,
    ).tocsc()

    scale = np.zeros(num_nodes, dtype=float)
    non_dangling = out_degree > 0
    scale[non_dangling] = 1.0 / out_degree[non_dangling]
    transition = (adjacency @ sp.diags(scale, offsets=0, format="csc")).tocsc()

    node_to_index = {label: index for index, label in enumerate(index_to_node)}
    return WebGraph(
        transition=transition,
        dangling=~non_dangling,
        out_degree=out_degree.astype(int, copy=False),
        index_to_node=index_to_node,
        node_to_index=node_to_index,
        name=name,
    )


def build_graph_from_edge_pairs(
    edges: Iterable[tuple[Any, Any]],
    nodes: Optional[Iterable[Any]] = None,
    name: str = "graph",
) -> WebGraph:
    node_to_index: dict[str, int] = {}
    index_to_node: list[str] = []
    rows: list[int] = []
    cols: list[int] = []
    out_degree: list[int] = []

    def ensure_node(label: Any) -> int:
        key = str(label)
        if key not in node_to_index:
            node_to_index[key] = len(index_to_node)
            index_to_node.append(key)
            out_degree.append(0)
        return node_to_index[key]

    if nodes is not None:
        for node in nodes:
            ensure_node(node)

    for source, target in edges:
        source_index = ensure_node(source)
        target_index = ensure_node(target)
        cols.append(source_index)
        rows.append(target_index)
        out_degree[source_index] += 1

    return build_graph_from_indexed_edges(
        rows=rows,
        cols=cols,
        index_to_node=index_to_node,
        out_degree=np.asarray(out_degree, dtype=int),
        name=name,
    )


def build_graph_from_adjacency_dict(
    adjacency: dict[Any, list[Any]],
    name: str = "graph",
) -> WebGraph:
    ordered_nodes: list[Any] = list(adjacency.keys())
    seen = {str(node) for node in ordered_nodes}
    for targets in adjacency.values():
        for target in targets:
            if str(target) not in seen:
                ordered_nodes.append(target)
                seen.add(str(target))

    edge_pairs: list[tuple[Any, Any]] = []
    for source, targets in adjacency.items():
        unique_targets = list(dict.fromkeys(targets))
        edge_pairs.extend((source, target) for target in unique_targets)

    return build_graph_from_edge_pairs(edge_pairs, nodes=ordered_nodes, name=name)


def to_dense_stochastic_matrix(graph: WebGraph) -> np.ndarray:
    dense = graph.transition.toarray()
    if np.any(graph.dangling):
        dense[:, graph.dangling] = graph.uniform_teleport[:, None]
    return dense


def get_toy_graphs() -> dict[str, WebGraph]:
    hub_authority = build_graph_from_adjacency_dict(
        {
            "hub": ["auth_a", "auth_b", "trap_1"],
            "auth_a": ["hub"],
            "auth_b": ["hub"],
            "trap_1": ["trap_2"],
            "trap_2": ["trap_1"],
        },
        name="hub_authority",
    )

    dangling_example = build_graph_from_adjacency_dict(
        {
            "landing": ["article", "faq"],
            "article": ["landing", "faq"],
            "faq": ["article"],
            "archive": [],
        },
        name="dangling_example",
    )

    community_trap = build_graph_from_adjacency_dict(
        {
            "portal": ["guide", "news", "trap_a"],
            "guide": ["reference", "news", "portal"],
            "news": ["portal", "guide"],
            "reference": ["guide", "news"],
            "trap_a": ["trap_b"],
            "trap_b": ["trap_a"],
        },
        name="community_trap",
    )

    return {
        hub_authority.name: hub_authority,
        dangling_example.name: dangling_example,
        community_trap.name: community_trap,
    }
