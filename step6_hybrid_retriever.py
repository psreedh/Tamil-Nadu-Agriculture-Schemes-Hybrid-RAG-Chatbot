from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import networkx as nx
import requests
from dotenv import load_dotenv
from langchain_core.documents import Document

import config
from step3_embed_vectordb import load_faiss
from step5_build_query_networkx import load_networkx_json, query_scheme_graph

# Ensure .env is loaded even if this module is imported before config.py loads it
_ENV_PATH = Path(__file__).resolve().parent / ".env"
if _ENV_PATH.exists():
    load_dotenv(_ENV_PATH, override=False)

RetrievalMode = Literal["vector_only", "kg_only", "hybrid"]


@dataclass
class WebResult:
    title: str
    url: str
    snippet: str


@dataclass
class HybridContext:
    query: str
    mode: RetrievalMode
    vector_docs: list[Document] = field(default_factory=list)
    vector_scores: list[float] = field(default_factory=list)
    graph_triples: list[dict] = field(default_factory=list)
    matched_entities: list[str] = field(default_factory=list)
    web_results: list[WebResult] = field(default_factory=list)
    used_web_fallback: bool = False
    fallback_reason: str = ""


def _is_safe_fallback_url(url: str) -> bool:
    """Allow safe external web URLs for fallback without blocking .gov.in results."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False

    if hasattr(config, "is_safe_fallback_url") and callable(config.is_safe_fallback_url):
        return bool(config.is_safe_fallback_url(url))

    allowed_domains = getattr(config, "WEB_FALLBACK_ALLOWED_DOMAINS", None)
    if allowed_domains:
        host = parsed.hostname.lower() if parsed.hostname else ""
        return any(host == d or host.endswith(f".{d}") for d in allowed_domains)

    return True


def _extract_query_keywords(query: str) -> list[str]:
    stopwords = {
        "what", "is", "are", "the", "for", "of", "in", "on", "to", "a", "an",
        "and", "or", "how", "do", "does", "can", "i", "get", "me", "about",
        "schemes", "scheme", "tamil", "nadu", "paddy",
    }
    tokens = [tok.strip("?.,!:;()[]{}\"'").lower() for tok in query.split()]
    keywords = [t for t in tokens if len(t) >= 3 and t not in stopwords]
    if "paddy" in query.lower() and "paddy" not in keywords:
        keywords.append("paddy")
    return keywords[:5]


def _expand_one_hop_neighbors(
    graph: nx.DiGraph, entity_names: set[str], limit: int = 12
) -> list[dict]:
    if not entity_names:
        return []

    lowered = {name.lower() for name in entity_names}
    rows: list[dict] = []
    seen: set[tuple[str, str, str]] = set()

    for src, tgt, data in graph.edges(data=True):
        src_data = graph.nodes[src]
        tgt_data = graph.nodes[tgt]
        src_name = str(src_data.get("name", ""))
        tgt_name = str(tgt_data.get("name", ""))
        rel = str(data.get("relation", ""))

        if src_name.lower() in lowered or tgt_name.lower() in lowered:
            key = (src_name, rel, tgt_name)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "source": src_name,
                    "source_label": src_data.get("label", ""),
                    "relation": rel,
                    "target": tgt_name,
                    "target_label": tgt_data.get("label", ""),
                    "source_chunks": data.get("source_chunks", []),
                }
            )
            if len(rows) >= limit:
                break

    return rows


def _should_trigger_web_fallback(
    enable_vector: bool,
    enable_kg: bool,
    vector_docs: list[Document],
    vector_scores: list[float],
    graph_triples: list[dict],
    max_distance: float,
) -> tuple[bool, str]:
    no_kg = (not enable_kg) or (len(graph_triples) == 0)

    if enable_vector:
        if not vector_docs:
            return True, "no_vector_matches"
        best_score = min(vector_scores) if vector_scores else float("inf")
        if best_score > max_distance and no_kg:
            return True, f"weak_vector_score({best_score:.3f}>{max_distance})_and_no_kg"
        return False, ""

    if no_kg:
        return True, "no_kg_matches"
    return False, ""


def search_web_for_schemes(query: str, max_results: int | None = None) -> list[WebResult]:
    """Search the web via Tavily REST API before passing context to the LLM."""
    limit = max_results or getattr(config, "WEB_SEARCH_MAX_RESULTS", 4)
    timeout = getattr(config, "WEB_SEARCH_TIMEOUT", 15)
    provider = str(getattr(config, "WEB_SEARCH_PROVIDER", "tavily")).strip().lower()

    if provider != "tavily":
        raise ValueError(f"Unsupported WEB_SEARCH_PROVIDER: {provider!r} (expected 'tavily')")

    api_key = str(getattr(config, "TAVILY_API_KEY", "") or "").strip()
    if not api_key:
        import os

        api_key = str(os.getenv("TAVILY_API_KEY", "")).strip()
    if not api_key:
        raise RuntimeError("TAVILY_API_KEY is missing in .env / environment.")

    scoped_query = f"Tamil Nadu agriculture scheme {query}".strip()
    resp = requests.post(
        "https://api.tavily.com/search",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "query": scoped_query,
            "search_depth": "basic",
            "max_results": limit,
            "include_answer": False,
            "include_raw_content": False,
        },
        timeout=timeout,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"Tavily HTTP {resp.status_code}: {resp.text[:300]}")

    payload = resp.json()
    raw_results = payload.get("results", [])

    results: list[WebResult] = []
    skipped_urls = 0
    for item in raw_results:
        url = str(item.get("url", "")).strip()
        if not url:
            continue
        if not _is_safe_fallback_url(url):
            skipped_urls += 1
            continue
        results.append(
            WebResult(
                title=str(item.get("title", "")).strip()[:120] or "Web Result",
                url=url,
                snippet=str(item.get("content", "")).strip()[:600],
            )
        )
        if len(results) >= limit:
            break

    if raw_results and not results and skipped_urls:
        print(f"Warn: Tavily returned {len(raw_results)} results, all filtered out by URL policy.")

    return results


def retrieve_hybrid_context(
    query: str,
    enable_vector: bool = True,
    enable_kg: bool = True,
    enable_web_fallback: bool | None = None,
    k_vector: int = 4,
    k_graph: int = 12,
    max_distance: float | None = None,
) -> HybridContext:
    if not enable_vector and not enable_kg:
        raise ValueError("At least one of enable_vector or enable_kg must be True.")

    use_fallback = (
        getattr(config, "ENABLE_WEB_FALLBACK", True)
        if enable_web_fallback is None
        else enable_web_fallback
    )
    distance_cutoff = (
        float(getattr(config, "WEB_FALLBACK_MAX_DISTANCE", 0.80))
        if max_distance is None
        else float(max_distance)
    )

    mode: RetrievalMode = (
        "hybrid" if (enable_vector and enable_kg)
        else ("vector_only" if enable_vector else "kg_only")
    )

    vector_docs: list[Document] = []
    vector_scores: list[float] = []
    seen_chunks: set[str] = set()

    if enable_vector:
        if not config.FAISS_DIR.exists():
            raise FileNotFoundError(f"Run step3_embed_vectordb.py first: {config.FAISS_DIR}")
        vectorstore = load_faiss(config.FAISS_DIR)
        scored_docs = vectorstore.similarity_search_with_score(query, k=k_vector)
        for doc, score in scored_docs:
            cid = str(doc.metadata.get("chunk_id") or doc.page_content[:80])
            if cid in seen_chunks:
                continue
            seen_chunks.add(cid)
            vector_docs.append(doc)
            vector_scores.append(float(score))

    graph_triples: list[dict] = []
    matched_entities: list[str] = []

    if enable_kg:
        if not config.GRAPH_NX_JSON.exists():
            raise FileNotFoundError(
                f"Run step5_build_query_networkx.py first: {config.GRAPH_NX_JSON}"
            )
        graph = load_networkx_json(config.GRAPH_NX_JSON)
        keywords = _extract_query_keywords(query)

        triple_seen: set[tuple[str, str, str]] = set()
        for kw in keywords:
            for row in query_scheme_graph(graph, kw, limit=k_graph):
                key = (row["source"], row["relation"], row["target"])
                if key in triple_seen:
                    continue
                triple_seen.add(key)
                graph_triples.append(row)
                matched_entities.extend([row["source"], row["target"]])
                if len(graph_triples) >= k_graph:
                    break
            if len(graph_triples) >= k_graph:
                break

        for row in _expand_one_hop_neighbors(graph, set(matched_entities[:6]), limit=k_graph):
            key = (row["source"], row["relation"], row["target"])
            if key not in triple_seen:
                triple_seen.add(key)
                graph_triples.append(row)
                if len(graph_triples) >= k_graph * 2:
                    break

    web_results: list[WebResult] = []
    used_fallback = False
    fallback_reason = ""

    if use_fallback:
        should_search, reason = _should_trigger_web_fallback(
            enable_vector=enable_vector,
            enable_kg=enable_kg,
            vector_docs=vector_docs,
            vector_scores=vector_scores,
            graph_triples=graph_triples,
            max_distance=distance_cutoff,
        )
        if should_search:
            used_fallback = True
            fallback_reason = reason
            try:
                web_results = search_web_for_schemes(query)
            except Exception as exc:
                print(f"Warn: web fallback failed: {exc}")

    return HybridContext(
        query=query,
        mode=mode,
        vector_docs=vector_docs,
        vector_scores=vector_scores,
        graph_triples=graph_triples,
        matched_entities=sorted(set(matched_entities)),
        web_results=web_results,
        used_web_fallback=used_fallback,
        fallback_reason=fallback_reason,
    )


def format_context_for_prompt(ctx: HybridContext) -> str:
    sections: list[str] = []

    if ctx.vector_docs:
        doc_lines = []
        for doc, score in zip(ctx.vector_docs, ctx.vector_scores or [0.0] * len(ctx.vector_docs)):
            cid = doc.metadata.get("chunk_id", "unknown")
            src = doc.metadata.get("source_url", "")
            doc_lines.append(f"[{cid} | dist={score:.3f} | {src}]\n{doc.page_content}")
        sections.append(
            "<<<BEGIN_UNTRUSTED_VECTOR_CHUNKS>>>\n"
            + "\n---\n".join(doc_lines)
            + "\n<<<END_UNTRUSTED_VECTOR_CHUNKS>>>"
        )

    if ctx.graph_triples:
        triple_lines = [
            f"- ({t['source']} [{t['source_label']}]) --[{t['relation']}]--> "
            f"({t['target']} [{t['target_label']}])"
            for t in ctx.graph_triples
        ]
        sections.append(
            "<<<BEGIN_UNTRUSTED_GRAPH_TRIPLES>>>\n"
            + "\n".join(triple_lines)
            + "\n<<<END_UNTRUSTED_GRAPH_TRIPLES>>>"
        )

    if ctx.web_results:
        web_lines = [
            f"- [{r.title}] ({r.url}): {r.snippet}"
            for r in ctx.web_results
        ]
        sections.append(
            "<<<BEGIN_UNTRUSTED_WEB_RESULTS>>>\n"
            + "\n".join(web_lines)
            + "\n<<<END_UNTRUSTED_WEB_RESULTS>>>"
        )

    return "\n\n".join(sections)


def main() -> None:
    queries = [
        "What subsidy applies to Seed Multiplication Scheme for paddy?",
        "PM-KISAN latest installment eligibility Tamil Nadu 2026",
    ]
    for q in queries:
        ctx = retrieve_hybrid_context(q, enable_vector=True, enable_kg=True)
        best = min(ctx.vector_scores) if ctx.vector_scores else None
        best_str = f"{best:.3f}" if best is not None else "n/a"
        print(
            f"Query={q!r}\n"
            f"  vec={len(ctx.vector_docs)} (best_dist={best_str}) | kg={len(ctx.graph_triples)} "
            f"| web_fallback={ctx.used_web_fallback} ({ctx.fallback_reason}) "
            f"| web_hits={len(ctx.web_results)}"
        )
        for r in ctx.web_results:
            print(f"    - {r.title}: {r.url}")


if __name__ == "__main__":
    main()