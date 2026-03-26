from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from pagerank.crawler_priority import default_demo_crawler_data, prioritize_crawl
from pagerank.graph_builder import build_graph_from_adjacency_dict
from pagerank.io_utils import save_results_dataframe, save_results_json
from pagerank.pagerank_iterative import solve_pagerank_power_iteration
from pagerank.utils import ensure_output_dirs, resolve_output_root, top_k_frame
from pagerank.visualization import plot_top_nodes_bar


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the AI crawler prioritization demo.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--p", type=float, default=0.15, help="Teleport probability for the demo PageRank run.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of URLs to prioritize.")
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
    url_graph, metadata = default_demo_crawler_data()
    graph = build_graph_from_adjacency_dict(url_graph, name="crawler_demo")
    pagerank_result = solve_pagerank_power_iteration(graph=graph, p=args.p, tolerance=1e-12, max_iter=1000)
    pagerank_mapping = {
        graph.index_to_node[index]: float(score)
        for index, score in enumerate(pagerank_result.scores)
    }

    prioritized = prioritize_crawl(
        url_graph=url_graph,
        pagerank_scores=pagerank_mapping,
        top_k=args.top_k,
        metadata=metadata,
        use_live_robots=False,
    )
    pagerank_frame = top_k_frame(
        pagerank_result.scores,
        graph.index_to_node,
        top_k=len(graph.index_to_node),
    )

    save_results_dataframe(
        prioritized,
        output_dirs["tables"] / "crawler_demo_priorities.csv",
    )
    save_results_dataframe(
        pagerank_frame,
        output_dirs["tables"] / "crawler_demo_pagerank.csv",
    )
    save_results_json(
        {
            "graph": graph.name,
            "teleport_probability": args.p,
            "pagerank": pagerank_frame.to_dict(orient="records"),
            "crawl_priorities": prioritized.to_dict(orient="records"),
            "explanation": (
                "High-PageRank pages are prioritized because authoritative pages are more likely to be central, "
                "well-linked, and information-rich. The heuristic then filters these candidates through crawl "
                "permission and content-quality signals to favor useful training data over login or search pages."
            ),
        },
        output_dirs["json"] / "crawler_demo_summary.json",
    )
    plot_top_nodes_bar(
        prioritized.rename(columns={"url": "node_label", "priority_score": "score"}),
        output_dirs["figures"] / "crawler_demo_priority_scores.png",
        title="Crawler demo: crawl priority scores",
    )

    print("[crawler] Top URLs to crawl first:")
    for row in prioritized.itertuples(index=False):
        print(f"  {row.priority_rank}. {row.url} | priority={row.priority_score:.6f} | {row.reason}")

    print(f"[crawler] Outputs written to {output_dirs['root']}")


if __name__ == "__main__":
    main()
