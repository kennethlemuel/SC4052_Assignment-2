from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pagerank.io_utils import load_graph_from_edge_list, save_results_dataframe, save_results_json
from pagerank.pagerank_analysis import compare_pagerank_vectors, compute_rank_stability, run_p_sweep
from pagerank.pagerank_closed_form import solve_pagerank_closed_form
from pagerank.pagerank_iterative import solve_pagerank_power_iteration
from pagerank.utils import ensure_output_dirs, resolve_output_root, top_k_frame
from pagerank.visualization import (
    plot_convergence,
    plot_p_sweep_ranks,
    plot_p_sweep_scores,
    plot_runtime_summary,
    plot_top_nodes_bar,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PageRank experiments on web graph datasets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["data/web-Google_10k.txt", "data/web-Google.txt"],
        help="One or more edge-list datasets.",
    )
    parser.add_argument("--p", type=float, default=0.15, help="Baseline teleport probability.")
    parser.add_argument(
        "--p-values",
        nargs="+",
        type=float,
        default=[0.05, 0.15, 0.30, 0.50, 0.85],
        help="Teleport probabilities for sensitivity analysis.",
    )
    parser.add_argument("--top-k", type=int, default=20, help="Top-k nodes to export.")
    parser.add_argument("--tolerance", type=float, default=1e-10, help="Iterative solver tolerance.")
    parser.add_argument("--max-iter", type=int, default=500, help="Maximum power-iteration steps.")
    parser.add_argument(
        "--linear-system-max-nodes",
        type=int,
        default=15000,
        help="Only attempt the closed-form / linear-system comparison up to this size.",
    )
    parser.add_argument(
        "--p-sweep-max-nodes",
        type=int,
        default=15000,
        help="Only run multi-p sweeps up to this size.",
    )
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
    runtime_rows: list[dict[str, object]] = []
    processed_datasets = 0

    for dataset in args.datasets:
        dataset_path = Path(dataset)
        if not dataset_path.is_absolute():
            dataset_path = PROJECT_ROOT / dataset_path

        if not dataset_path.exists():
            print(f"[dataset] Skipping missing dataset: {dataset_path}")
            continue

        graph = load_graph_from_edge_list(dataset_path)
        processed_datasets += 1
        print(f"[dataset] Loaded {graph.name} with {graph.num_nodes} nodes.")

        iterative = solve_pagerank_power_iteration(
            graph=graph,
            p=args.p,
            tolerance=args.tolerance,
            max_iter=args.max_iter,
        )
        top_frame = top_k_frame(iterative.scores, graph.index_to_node, top_k=args.top_k)
        save_results_dataframe(top_frame, output_dirs["tables"] / f"{graph.name}_top_{args.top_k}.csv")
        save_results_json(
            iterative.as_dict(node_labels=graph.index_to_node, top_k=args.top_k),
            output_dirs["json"] / f"{graph.name}_iterative_summary.json",
        )
        plot_convergence(
            iterative.convergence_history,
            output_dirs["figures"] / f"{graph.name}_convergence.png",
            title=f"{graph.name}: power-iteration convergence at p={args.p:.2f}",
        )
        plot_top_nodes_bar(
            top_frame,
            output_dirs["figures"] / f"{graph.name}_top_nodes_bar.png",
            title=f"{graph.name}: top {args.top_k} PageRank nodes",
        )

        runtime_rows.append(
            {
                "label": f"{graph.name}-iterative",
                "graph": graph.name,
                "solver": iterative.method,
                "p": iterative.p,
                "runtime_seconds": iterative.runtime_seconds,
                "iterations": iterative.iterations,
                "residual": iterative.residual,
            }
        )

        summary_payload: dict[str, object] = {
            "graph": graph.name,
            "num_nodes": graph.num_nodes,
            "baseline_p": args.p,
            "iterative": iterative.as_dict(node_labels=graph.index_to_node, top_k=args.top_k),
        }

        if graph.num_nodes <= args.linear_system_max_nodes:
            closed_form = solve_pagerank_closed_form(
                graph=graph,
                p=args.p,
                tolerance=min(args.tolerance, 1e-12),
                max_iter=args.max_iter,
                dense_inverse_threshold=250,
            )
            comparison = compare_pagerank_vectors(iterative.scores, closed_form.scores, top_k=args.top_k)
            comparison_frame = pd.DataFrame([comparison])
            save_results_dataframe(
                comparison_frame,
                output_dirs["tables"] / f"{graph.name}_solver_comparison.csv",
            )
            summary_payload["closed_form"] = closed_form.as_dict(
                node_labels=graph.index_to_node,
                top_k=args.top_k,
            )
            summary_payload["comparison"] = comparison
            runtime_rows.append(
                {
                    "label": f"{graph.name}-closed",
                    "graph": graph.name,
                    "solver": closed_form.method,
                    "p": closed_form.p,
                    "runtime_seconds": closed_form.runtime_seconds,
                    "iterations": closed_form.iterations,
                    "residual": closed_form.residual,
                }
            )
        else:
            summary_payload["closed_form"] = {
                "skipped": True,
                "reason": f"graph size {graph.num_nodes} exceeds linear-system-max-nodes={args.linear_system_max_nodes}",
            }

        if graph.num_nodes <= args.p_sweep_max_nodes:
            sweep_frame, sweep_results = run_p_sweep(
                graph=graph,
                p_values=args.p_values,
                solver="iterative",
                tolerance=args.tolerance,
                max_iter=args.max_iter,
            )
            stability_frame = compute_rank_stability(sweep_frame, top_k=args.top_k)
            save_results_dataframe(
                sweep_frame,
                output_dirs["tables"] / f"{graph.name}_p_sweep.csv",
            )
            save_results_dataframe(
                stability_frame,
                output_dirs["tables"] / f"{graph.name}_rank_stability.csv",
            )
            plot_p_sweep_scores(
                sweep_frame,
                output_dirs["figures"] / f"{graph.name}_score_vs_p.png",
                title=f"{graph.name}: PageRank score sensitivity to p",
                top_n=min(args.top_k, 10),
            )
            plot_p_sweep_ranks(
                sweep_frame,
                output_dirs["figures"] / f"{graph.name}_rank_vs_p.png",
                title=f"{graph.name}: rank sensitivity to p",
                top_n=min(args.top_k, 10),
            )
            summary_payload["p_sweep"] = {
                "p_values": args.p_values,
                "stability_rows": stability_frame.to_dict(orient="records"),
            }

            for result in sweep_results:
                runtime_rows.append(
                    {
                        "label": f"{graph.name}-sweep-p={result.p:.2f}",
                        "graph": graph.name,
                        "solver": result.method,
                        "p": result.p,
                        "runtime_seconds": result.runtime_seconds,
                        "iterations": result.iterations,
                        "residual": result.residual,
                    }
                )
        else:
            summary_payload["p_sweep"] = {
                "skipped": True,
                "reason": f"graph size {graph.num_nodes} exceeds p-sweep-max-nodes={args.p_sweep_max_nodes}",
            }

        save_results_json(summary_payload, output_dirs["json"] / f"{graph.name}_experiment_summary.json")
        print(f"[dataset] Saved outputs for {graph.name} to {output_dirs['root']}")

    if processed_datasets == 0:
        raise FileNotFoundError(
            "No datasets were processed. Place edge-list files in data/ or pass them with --datasets."
        )

    runtime_frame = pd.DataFrame.from_records(runtime_rows)
    save_results_dataframe(runtime_frame, output_dirs["tables"] / "dataset_runtime_summary.csv")
    plot_runtime_summary(
        runtime_frame,
        output_dirs["figures"] / "dataset_runtime_summary.png",
        title="Dataset runtime summary",
    )
    print(f"[dataset] Completed dataset experiments. Outputs written to {output_dirs['root']}")


if __name__ == "__main__":
    main()
