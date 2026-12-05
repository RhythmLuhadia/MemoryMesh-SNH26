"""Build a NetworkX graph strictly from persisted memory records and relations."""
from __future__ import annotations
import json
import sqlite3
import networkx as nx


def build_graph(conn: sqlite3.Connection) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    for row in conn.execute("SELECT * FROM entities").fetchall():
        graph.add_node(row["entity_id"], node_type="entity", label=row["canonical_name"])
    for row in conn.execute(
        "SELECT m.*,e.canonical_name FROM memories m JOIN entities e USING(entity_id)"
    ).fetchall():
        graph.add_node(row["memory_id"], node_type="memory", label=f"{row['predicate']}: {row['value']}",
                       status=row["status"], needs_review=bool(row["needs_review"]),
                       context=json.loads(row["context"] or "{}"))
        graph.add_edge(row["entity_id"], row["memory_id"], key=f"same:{row['memory_id']}",
                       rel_type="SAME_ENTITY")
    for row in conn.execute("SELECT * FROM sources").fetchall():
        graph.add_node(row["source_id"], node_type="source", label=f"{row['source_type']} · {row['source_id']}")
    for row in conn.execute("SELECT * FROM relations").fetchall():
        graph.add_edge(row["from_memory"], row["to_memory"], key=f"rel:{row['rel_id']}",
                       rel_type=row["rel_type"], event_id=row["event_id"])
    for row in conn.execute("SELECT * FROM memory_sources").fetchall():
        graph.add_edge(row["memory_id"], row["source_id"], key=f"source:{row['memory_id']}:{row['source_id']}:{row['role']}",
                       rel_type="SUPPORTED_BY", role=row["role"], excerpt=row["excerpt"])
    return graph
