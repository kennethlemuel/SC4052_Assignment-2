from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Union

import numpy as np
import pandas as pd


@dataclass
class PageRankResult:
    scores: np.ndarray
    iterations: int
    residual: float
    convergence_history: list[float]
    runtime_seconds: float
    method: str
    p: float
    metadata: Optional[dict[str, Any]] = None

    def as_dict(
        self,
        node_labels: Optional[Sequence[Any]] = None,
        top_k: Optional[int] = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "method": self.method,
            "p": float(self.p),
            "iterations": int(self.iterations),
            "residual": float(self.residual),
            "runtime_seconds": float(self.runtime_seconds),
            "score_sum": float(np.sum(self.scores)),
            "score_min": float(np.min(self.scores)),
            "score_max": float(np.max(self.scores)),
            "convergence_history": [float(value) for value in self.convergence_history],
            "metadata": self.metadata or {},
        }
        if node_labels is not None and top_k is not None:
            payload["top_k"] = top_k_frame(self.scores, node_labels, top_k).to_dict(
                orient="records"
            )
        return payload


def validate_teleport_probability(p: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError(f"Teleport probability p must satisfy 0 < p < 1, got {p}.")
    return p


def normalize_distribution(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.size == 0:
        raise ValueError("Cannot normalize an empty vector.")
    total = float(array.sum())
    if total <= 0.0:
        raise ValueError("Distribution sum must be positive.")
    return array / total


def uniform_distribution(size: int) -> np.ndarray:
    if size <= 0:
        raise ValueError("Distribution size must be positive.")
    return np.full(size, 1.0 / size, dtype=float)


def ensure_output_dirs(root: Union[Path, str]) -> dict[str, Path]:
    root_path = Path(root)
    figure_dir = root_path / "figures"
    table_dir = root_path / "tables"
    json_dir = root_path / "json"
    for directory in (root_path, figure_dir, table_dir, json_dir):
        directory.mkdir(parents=True, exist_ok=True)
    return {
        "root": root_path,
        "figures": figure_dir,
        "tables": table_dir,
        "json": json_dir,
    }


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    raise TypeError(f"Object of type {type(value)!r} is not JSON serializable.")


def save_json(data: Any, output_path: Union[Path, str]) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=_json_default)


def save_dataframe(
    dataframe: pd.DataFrame,
    output_path: Union[Path, str],
    index: bool = False,
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(path, index=index)


def top_k_frame(
    scores: np.ndarray,
    node_labels: Sequence[Any],
    top_k: int = 20,
    score_column: str = "score",
) -> pd.DataFrame:
    array = np.asarray(scores, dtype=float).reshape(-1)
    if len(node_labels) != array.size:
        raise ValueError("node_labels length must match score vector length.")
    top_k = min(top_k, array.size)
    order = np.argsort(-array)[:top_k]
    records = [
        {
            "rank": rank + 1,
            "node_index": int(node_index),
            "node_label": str(node_labels[node_index]),
            score_column: float(array[node_index]),
        }
        for rank, node_index in enumerate(order)
    ]
    return pd.DataFrame.from_records(records)


def resolve_output_root(project_root: Path, output_root: Union[str, Path]) -> Path:
    output_path = Path(output_root)
    if output_path.is_absolute():
        return output_path
    return project_root / output_path


def pairwise(values: Sequence[float]) -> Iterable[tuple[float, float]]:
    for index in range(len(values) - 1):
        yield values[index], values[index + 1]
