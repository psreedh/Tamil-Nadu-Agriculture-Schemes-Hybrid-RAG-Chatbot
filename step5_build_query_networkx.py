import json
from pathlib import Path

import networkx as nx

import config

ALLOWED_LABELS = frozenset(config.ENTITY_TYPES)
ALLOWED_RELATIONS = frozenset(config.RELATION_TYPES)


def build_networkx_graph(graph_data: dict) -> nx.DiGraph:
    graph = nx.DiGraph()
    graph.graph["source_url"] = graph_data.get("source_url", "")
    graph.graph["sha256"] = graph_data.get("sha256", "")

    for node in graph_data.get("nodes", []):
        if node.get("label") not in ALLOWED_LABELS:
            continue
        graph.add_node(
            node["id"],
            name=node["name"],
            label=node["label"],
            source_chunks=node.get("source_chunks", []),
        )

    for edge in graph_data.get("edges", []):
        rel = edge.get("relation")
        src = edge.get("source")
        tgt = edge.get("target")
        if rel not in ALLOWED_RELATIONS or src not in graph or tgt not in graph:
            continue
        graph.add_edge(
            src,
            tgt,
            relation=rel,
            source_chunks=edge.get("source_chunks", []),
        )

    return graph


def save_networkx_json(graph: nx.DiGraph, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = nx.node_link_data(graph)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_networkx_json(input_path: Path) -> nx.DiGraph:
    payload = json.loads(input_path.read_text(encoding="utf-8"))
    return nx.node_link_graph(payload, directed=True)


def query_scheme_graph(graph: nx.DiGraph, keyword: str, limit: int = 10) -> list[dict]:
    needle = keyword.strip().lower()
    if not needle:
        return []

    rows: list[dict] = []
    for src, tgt, data in graph.edges(data=True):
        src_data = graph.nodes[src]
        tgt_data = graph.nodes[tgt]
        src_name = str(src_data.get("name", ""))
        tgt_name = str(tgt_data.get("name", ""))

        if needle in src_name.lower() or needle in tgt_name.lower():
            rows.append(
                {
                    "source": src_name,
                    "source_label": src_data.get("label", ""),
                    "relation": data.get("relation", ""),
                    "target": tgt_name,
                    "target_label": tgt_data.get("label", ""),
                }
            )
            if len(rows) >= limit:
                break

    return rows


def main() -> None:
    if not config.GRAPH_EXTRACTED_JSON.exists():
        raise FileNotFoundError(
            f"Run step4_extract_kg.py first: {config.GRAPH_EXTRACTED_JSON}"
        )

    graph_data = json.loads(config.GRAPH_EXTRACTED_JSON.read_text(encoding="utf-8"))
    graph = build_networkx_graph(graph_data)
    save_networkx_json(graph, config.GRAPH_NX_JSON)

    loaded = load_networkx_json(config.GRAPH_NX_JSON)
    sample_rows = query_scheme_graph(loaded, "paddy", limit=5)

    print(
        f"Step 5 OK (NetworkX) | nodes={loaded.number_of_nodes()} "
        f"| edges={loaded.number_of_edges()}"
    )
    for row in sample_rows:
        print(" ", row)


if __name__ == "__main__":
    main()