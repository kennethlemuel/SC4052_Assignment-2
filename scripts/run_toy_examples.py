from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pagerank.graph_builder import get_toy_graphs
from pagerank.io_utils import save_results_dataframe, save_results_json
from pagerank.pagerank_analysis import (
    compute_rank_stability,
    run_p_sweep,
    solver_comparison_frame,
)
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
        description="Run report-ready PageRank experiments on toy graphs.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--p-values",
        nargs="+",
        type=float,
        default=[0.05, 0.15, 0.30, 0.50, 0.85],
        help="Teleport probabilities to evaluate.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of top nodes to export.")
    parser.add_argument("--tolerance", type=float, default=1e-10, help="Iterative solver tolerance.")
    parser.add_argument("--max-iter", type=int, default=500, help="Maximum power-iteration steps.")
    parser.add_argument(
        "--baseline-p",
        type=float,
        default=0.15,
        help="Teleport probability used for convergence plots and top-node summaries.",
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
    toy_graphs = get_toy_graphs()

    runtime_rows: list[dict[str, object]] = []

    for graph_name, graph in toy_graphs.items():
        sweep_frame, sweep_results = run_p_sweep(
            graph=graph,
            p_values=args.p_values,
            solver="iterative",
            tolerance=args.tolerance,
            max_iter=args.max_iter,
        )
        stability_frame = compute_rank_stability(sweep_frame, top_k=args.top_k)
        comparison_frame = solver_comparison_frame(
            graph=graph,
            p_values=args.p_values,
            tolerance=args.tolerance,
            max_iter=args.max_iter,
            dense_inverse_threshold=500,
            top_k=args.top_k,
        )

        baseline_result = solve_pagerank_power_iteration(
            graph=graph,
            p=args.baseline_p,
            tolerance=args.tolerance,
            max_iter=args.max_iter,
        )
        top_frame = top_k_frame(
            baseline_result.scores,
            graph.index_to_node,
            top_k=args.top_k,
        )

        save_results_dataframe(
            sweep_frame,
            output_dirs["tables"] / f"{graph_name}_p_sweep.csv",
        )
        save_results_dataframe(
            stability_frame,
            output_dirs["tables"] / f"{graph_name}_rank_stability.csv",
        )
        save_results_dataframe(
            comparison_frame,
            output_dirs["tables"] / f"{graph_name}_solver_comparison.csv",
        )
        save_results_dataframe(
            top_frame,
            output_dirs["tables"] / f"{graph_name}_top_{args.top_k}_baseline_p_{args.baseline_p:.2f}.csv",
        )

        plot_convergence(
            baseline_result.convergence_history,
            output_dirs["figures"] / f"{graph_name}_convergence_p_{args.baseline_p:.2f}.png",
            title=f"{graph_name}: convergence at p={args.baseline_p:.2f}",
        )
        plot_p_sweep_scores(
            sweep_frame,
            output_dirs["figures"] / f"{graph_name}_score_vs_p.png",
            title=f"{graph_name}: PageRank score sensitivity to p",
            top_n=args.top_k,
        )
        plot_p_sweep_ranks(
            sweep_frame,
            output_dirs["figures"] / f"{graph_name}_rank_vs_p.png",
            title=f"{graph_name}: rank sensitivity to p",
            top_n=args.top_k,
        )
        plot_top_nodes_bar(
            top_frame,
            output_dirs["figures"] / f"{graph_name}_top_nodes_bar.png",
            title=f"{graph_name}: top PageRank nodes at p={args.baseline_p:.2f}",
        )

        low_p = min(args.p_values)
        high_p = max(args.p_values)
        low_frame = sweep_frame.loc[sweep_frame["p"] == low_p].nsmallest(args.top_k, "rank")
        high_frame = sweep_frame.loc[sweep_frame["p"] == high_p].nsmallest(args.top_k, "rank")

        summary = {
            "graph": graph_name,
            "num_nodes": graph.num_nodes,
            "baseline_p": args.baseline_p,
            "low_p": low_p,
            "high_p": high_p,
            "top_nodes_low_p": low_frame[["rank", "node_label", "score"]].to_dict(orient="records"),
            "top_nodes_high_p": high_frame[["rank", "node_label", "score"]].to_dict(orient="records"),
            "solver_comparison_summary": comparison_frame.to_dict(orient="records"),
        }
        save_results_json(summary, output_dirs["json"] / f"{graph_name}_summary.json")

        for result in sweep_results:
            runtime_rows.append(
                {
                    "label": f"{graph_name}-iterative-p={result.p:.2f}",
                    "graph": graph_name,
                    "solver": result.method,
                    "p": result.p,
                    "runtime_seconds": result.runtime_seconds,
                    "iterations": result.iterations,
                    "residual": result.residual,
                }
            )

        for row in comparison_frame.to_dict(orient="records"):
            runtime_rows.append(
                {
                    "label": f"{graph_name}-closed-p={row['p']:.2f}",
                    "graph": graph_name,
                    "solver": "closed_form",
                    "p": row["p"],
                    "runtime_seconds": row["closed_form_runtime_seconds"],
                    "iterations": row["closed_form_iterations"],
                    "residual": row["max_abs_error"],
                }
            )

        print(
            f"[toy] {graph_name}: saved sweep table, stability table, solver comparison, and figures to {output_dirs['root']}"
        )

    runtime_frame = pd.DataFrame.from_records(runtime_rows)
    save_results_dataframe(runtime_frame, output_dirs["tables"] / "toy_runtime_summary.csv")
    plot_runtime_summary(
        runtime_frame,
        output_dirs["figures"] / "toy_runtime_summary.png",
        title="Toy graph runtime summary",
    )

    print(f"[toy] Completed toy experiments. Outputs written to {output_dirs['root']}")


if __name__ == "__main__":
    main()
