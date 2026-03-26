from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pagerank.graph_builder import get_toy_graphs
from pagerank.io_utils import load_graph_from_edge_list, save_results_dataframe, save_results_json
from pagerank.pagerank_analysis import compute_rank_stability, run_p_sweep, solver_comparison_frame
from pagerank.utils import ensure_output_dirs, resolve_output_root
from pagerank.visualization import plot_p_sweep_ranks, plot_p_sweep_scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a focused teleport-probability sensitivity sweep.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument("--toy-graph", type=str, help="Toy graph name from get_toy_graphs().")
    source_group.add_argument("--dataset", type=str, help="Path to an edge-list dataset.")
    parser.add_argument(
        "--p-values",
        nargs="+",
        type=float,
        default=[0.05, 0.15, 0.30, 0.50, 0.85],
        help="Teleport probabilities to evaluate.",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Top-k used in stability metrics.")
    parser.add_argument("--tolerance", type=float, default=1e-10, help="Iterative solver tolerance.")
    parser.add_argument("--max-iter", type=int, default=500, help="Maximum power-iteration steps.")
    parser.add_argument(
        "--output-root",
        type=str,
        default="outputs",
        help="Directory where figures, tables, and JSON files are written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dirs = ensure_output_dirs(resolve_output_root(PROJECT_ROOT, args.output_root))

    if args.toy_graph:
        toy_graphs = get_toy_graphs()
        if args.toy_graph not in toy_graphs:
            available = ", ".join(sorted(toy_graphs))
            raise ValueError(f"Unknown toy graph {args.toy_graph!r}. Available graphs: {available}.")
        graph = toy_graphs[args.toy_graph]
    else:
        dataset_path = Path(args.dataset)
        if not dataset_path.is_absolute():
            dataset_path = PROJECT_ROOT / dataset_path
        graph = load_graph_from_edge_list(dataset_path)

    sweep_frame, _ = run_p_sweep(
        graph=graph,
        p_values=args.p_values,
        solver="iterative",
        tolerance=args.tolerance,
        max_iter=args.max_iter,
    )
    stability_frame = compute_rank_stability(sweep_frame, top_k=args.top_k)

    save_results_dataframe(sweep_frame, output_dirs["tables"] / f"{graph.name}_standalone_p_sweep.csv")
    save_results_dataframe(
        stability_frame,
        output_dirs["tables"] / f"{graph.name}_standalone_rank_stability.csv",
    )
    plot_p_sweep_scores(
        sweep_frame,
        output_dirs["figures"] / f"{graph.name}_standalone_score_vs_p.png",
        title=f"{graph.name}: standalone score sensitivity to p",
        top_n=min(args.top_k, 10),
    )
    plot_p_sweep_ranks(
        sweep_frame,
        output_dirs["figures"] / f"{graph.name}_standalone_rank_vs_p.png",
        title=f"{graph.name}: standalone rank sensitivity to p",
        top_n=min(args.top_k, 10),
    )

    summary_payload: dict[str, object] = {
        "graph": graph.name,
        "p_values": args.p_values,
        "rank_stability": stability_frame.to_dict(orient="records"),
    }

    if graph.num_nodes <= 5000:
        comparison_frame = solver_comparison_frame(
            graph=graph,
            p_values=args.p_values,
            tolerance=args.tolerance,
            max_iter=args.max_iter,
            dense_inverse_threshold=500,
            top_k=args.top_k,
        )
        save_results_dataframe(
            comparison_frame,
            output_dirs["tables"] / f"{graph.name}_standalone_solver_comparison.csv",
        )
        summary_payload["solver_comparison"] = comparison_frame.to_dict(orient="records")

    save_results_json(summary_payload, output_dirs["json"] / f"{graph.name}_standalone_p_sweep.json")
    print(f"[p-sweep] Completed sensitivity sweep for {graph.name}. Outputs written to {output_dirs['root']}")


if __name__ == "__main__":
    main()
