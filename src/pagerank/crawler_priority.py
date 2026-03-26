from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import pandas as pd


@dataclass
class CrawlDecision:
    url: str
    pagerank_score: float
    robots_allowed: bool
    quality_multiplier: float
    priority_score: float
    reason: str


def _local_robots_allowed(url: str, metadata: Optional[dict[str, Any]]) -> bool:
    if metadata is None:
        return True
    return bool(metadata.get("robots_allowed", True))


def _live_robots_allowed(url: str, user_agent: str = "GPTBot") -> bool:
    parsed = urlparse(url)
    if not parsed.scheme or not parsed.netloc:
        return True

    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    parser = RobotFileParser()
    try:
        parser.set_url(robots_url)
        parser.read()
        return bool(parser.can_fetch(user_agent, url))
    except Exception:
        return False


def quality_multiplier(
    url: str,
    metadata: Optional[dict[str, Any]] = None,
) -> Tuple[float, List[str]]:
    score = 1.0
    reasons: list[str] = []
    lowered = url.lower()

    if any(token in lowered for token in ("/docs", "/reference", "/guide", "/tutorial", "/article", "/blog")):
        score *= 1.35
        reasons.append("content-like path bonus")

    utility_patterns = (
        "/login",
        "/admin",
        "/cart",
        "/checkout",
        "/filter/",
        "/search?",
        "/search/",
        "?q=",
        "&q=",
    )
    if any(token in lowered for token in utility_patterns):
        score *= 0.2
        reasons.append("utility-page penalty")

    query_count = lowered.count("?") + lowered.count("&")
    if query_count > 0:
        score *= 0.85 ** min(query_count, 3)
        reasons.append("query-parameter penalty")

    if metadata:
        page_type = str(metadata.get("page_type", "")).lower()
        if page_type in {"docs", "article", "blog", "reference"}:
            score *= 1.15
            reasons.append("metadata page-type bonus")

        content_length = int(metadata.get("content_length", 0))
        if content_length >= 1500:
            score *= 1.15
            reasons.append("long-form content bonus")
        elif 0 < content_length < 400:
            score *= 0.8
            reasons.append("thin-content penalty")

        if metadata.get("noindex", False):
            score *= 0.6
            reasons.append("noindex penalty")

    return score, reasons


def prioritize_crawl(
    url_graph: dict[str, list[str]],
    pagerank_scores: dict[str, float],
    top_k: int,
    metadata: Optional[dict[str, dict[str, Any]]] = None,
    use_live_robots: bool = False,
    user_agent: str = "GPTBot",
) -> pd.DataFrame:
    decisions: list[CrawlDecision] = []

    for url in url_graph:
        page_metadata = metadata.get(url) if metadata else None
        local_allowed = _local_robots_allowed(url, page_metadata)
        live_allowed = (
            _live_robots_allowed(url, user_agent=user_agent) if use_live_robots else True
        )
        robots_allowed = local_allowed and live_allowed
        multiplier, multiplier_reasons = quality_multiplier(url, page_metadata)
        priority = float(pagerank_scores.get(url, 0.0)) * (1.0 if robots_allowed else 0.0) * multiplier

        reason_parts = [
            f"PageRank={pagerank_scores.get(url, 0.0):.6f}",
            f"robots_allowed={robots_allowed}",
            f"quality_multiplier={multiplier:.3f}",
        ]
        if multiplier_reasons:
            reason_parts.append(", ".join(multiplier_reasons))

        decisions.append(
            CrawlDecision(
                url=url,
                pagerank_score=float(pagerank_scores.get(url, 0.0)),
                robots_allowed=robots_allowed,
                quality_multiplier=float(multiplier),
                priority_score=float(priority),
                reason="; ".join(reason_parts),
            )
        )

    frame = pd.DataFrame(
        [
            {
                "url": decision.url,
                "pagerank_score": decision.pagerank_score,
                "robots_allowed": decision.robots_allowed,
                "quality_multiplier": decision.quality_multiplier,
                "priority_score": decision.priority_score,
                "reason": decision.reason,
            }
            for decision in decisions
        ]
    ).sort_values(["priority_score", "pagerank_score"], ascending=[False, False])

    frame.insert(0, "priority_rank", range(1, len(frame) + 1))
    return frame.head(top_k).reset_index(drop=True)


def default_demo_crawler_data() -> tuple[dict[str, list[str]], dict[str, dict[str, Any]]]:
    url_graph = {
        "https://example.edu/docs/pagerank-overview": [
            "https://example.edu/docs/markov-chains",
            "https://example.edu/blog/search-quality",
        ],
        "https://example.edu/docs/markov-chains": [
            "https://example.edu/docs/pagerank-overview",
            "https://example.edu/reference/eigenvectors",
        ],
        "https://example.edu/reference/eigenvectors": [
            "https://example.edu/docs/pagerank-overview",
        ],
        "https://example.edu/blog/search-quality": [
            "https://example.edu/docs/pagerank-overview",
            "https://example.edu/blog/crawler-design",
        ],
        "https://example.edu/blog/crawler-design": [
            "https://example.edu/docs/pagerank-overview",
        ],
        "https://example.edu/login": [
            "https://example.edu/docs/pagerank-overview",
        ],
        "https://example.edu/search?q=pagerank": [
            "https://example.edu/docs/pagerank-overview",
        ],
    }

    metadata = {
        "https://example.edu/docs/pagerank-overview": {
            "robots_allowed": True,
            "page_type": "docs",
            "content_length": 2400,
        },
        "https://example.edu/docs/markov-chains": {
            "robots_allowed": True,
            "page_type": "docs",
            "content_length": 2200,
        },
        "https://example.edu/reference/eigenvectors": {
            "robots_allowed": True,
            "page_type": "reference",
            "content_length": 1800,
        },
        "https://example.edu/blog/search-quality": {
            "robots_allowed": True,
            "page_type": "blog",
            "content_length": 1600,
        },
        "https://example.edu/blog/crawler-design": {
            "robots_allowed": True,
            "page_type": "blog",
            "content_length": 1300,
        },
        "https://example.edu/login": {
            "robots_allowed": False,
            "page_type": "utility",
            "content_length": 150,
        },
        "https://example.edu/search?q=pagerank": {
            "robots_allowed": True,
            "page_type": "utility",
            "content_length": 200,
        },
    }

    return url_graph, metadata
