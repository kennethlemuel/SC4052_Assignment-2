from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from .graph_builder import WebGraph, build_graph_from_indexed_edges
from .utils import save_dataframe, save_json


def load_graph_from_edge_list(
    path: Union[str, Path],
    comment_prefix: str = "#",
    name: Optional[str] = None,
) -> WebGraph:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Edge-list dataset not found: {file_path}. Place the file in data/ or pass an explicit path."
        )

    node_to_index: dict[str, int] = {}
    index_to_node: list[str] = []
    rows: list[int] = []
    cols: list[int] = []
    out_degree: list[int] = []

    def ensure_node(label: str) -> int:
        if label not in node_to_index:
            node_to_index[label] = len(index_to_node)
            index_to_node.append(label)
            out_degree.append(0)
        return node_to_index[label]

    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith(comment_prefix):
                continue

            parts = stripped.split()
            if len(parts) < 2:
                raise ValueError(
                    f"Malformed line {line_number} in {file_path}: expected at least 2 columns, got {parts!r}."
                )

            source_raw, target_raw = parts[0], parts[1]
            source_index = ensure_node(source_raw)
            target_index = ensure_node(target_raw)
            cols.append(source_index)
            rows.append(target_index)
            out_degree[source_index] += 1

    return build_graph_from_indexed_edges(
        rows=rows,
        cols=cols,
        index_to_node=index_to_node,
        out_degree=np.asarray(out_degree, dtype=int),
        name=name or file_path.stem,
    )


def save_results_dataframe(
    dataframe: pd.DataFrame,
    output_path: Union[str, Path],
    index: bool = False,
) -> None:
    save_dataframe(dataframe, output_path, index=index)


def save_results_json(data: dict, output_path: Union[str, Path]) -> None:
    save_json(data, output_path)
