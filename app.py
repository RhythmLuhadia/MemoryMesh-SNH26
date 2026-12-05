"""MemoryMesh Streamlit interface.

The UI is intentionally thin: all memory decisions and writes are delegated to
MemoryMeshEngine and the deterministic resolver/store modules.
"""
from __future__ import annotations

import html
import json
import os
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from memorymesh.config import CACHE_PATH, DB_PATH, load_settings
from memorymesh.database import connect, init_db
from memorymesh.demo_runner import run_demo_storyline
from memorymesh.engine import MemoryMeshEngine
from memorymesh.evaluation import score_answers
from memorymesh.graph import build_graph
from memorymesh.llm import LLMClient
from memorymesh.ui import inject_styles, page_header, section_header


st.set_page_config(
    page_title="MemoryMesh | Conflict-aware AI memory",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

settings = load_settings()
inject_styles()


def _as_dict(value: Any) -> dict:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return value
    return {}


def _json_load(value: str | None, fallback: Any = None) -> Any:
    if not value:
        return {} if fallback is None else fallback
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return {} if fallback is None else fallback


def _make_engine(mode: str, fixed_now: str, db_path: str | Path = DB_PATH) -> MemoryMeshEngine:
    # A fresh client per Streamlit rerun keeps the selected live/replay mode explicit.
    client = LLMClient(
        api_key=settings.api_key,
        model=settings.model,
        mode=mode.lower(),
        cache_path=CACHE_PATH,
        db_path=db_path,
    )
    return MemoryMeshEngine(db_path, client, fixed_now=fixed_now)


def _reset_database(db_path: str | Path = DB_PATH) -> None:
    db_path = Path(db_path)
    for suffix in ("", "-wal", "-shm"):
        path = Path(str(db_path) + suffix)
        if path.exists():
            path.unlink()
    init_db(db_path)


def _query(sql: str, params: tuple = ()) -> list[sqlite3.Row]:
    with connect(DB_PATH) as conn:
        return conn.execute(sql, params).fetchall()


def _counts() -> dict[str, int]:
    with connect(DB_PATH) as conn:
        memories = conn.execute("SELECT status, COUNT(*) AS n FROM memories GROUP BY status").fetchall()
        return {
            "total": conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0],
            "active": next((r["n"] for r in memories if r["status"] == "ACTIVE"), 0),
            "historical": next((r["n"] for r in memories if r["status"] == "HISTORICAL"), 0),
            "disputed": next((r["n"] for r in memories if r["status"] == "DISPUTED"), 0),
            "needs_review": conn.execute("SELECT COUNT(*) FROM memories WHERE needs_review=1").fetchone()[0],
            "events": conn.execute("SELECT COUNT(*) FROM resolution_events").fetchone()[0],
        }


def _badge_for(value: str) -> str:
    return {
        "ADD": "🟢 ADD",
        "REPLACE": "🔁 REPLACE",
        "MODIFY": "🛠️ MODIFY",
        "COEXIST": "🟠 COEXIST",
        "REJECT": "🔴 REJECT",
        "CURRENT": "🟢 CURRENT",
        "HISTORICAL": "🔵 HISTORICAL",
        "DISPUTED": "🟠 DISPUTED",
        "UNKNOWN": "⚪ UNKNOWN",
        "NEEDS_REVIEW": "🟡 NEEDS REVIEW",
    }.get(value, value)


def _render_source_list(sources: list[dict]) -> None:
    if not sources:
        st.caption("No linked source records.")
        return
    for source in sources:
        with st.expander(f"{source.get('source_id', 'Source')} · {source.get('source_type', 'unknown')} · {source.get('role', '')}"):
            st.write(source.get("excerpt") or source.get("raw_text") or "No excerpt stored.")
            st.caption(f"Recorded: {source.get('recorded_at', 'unknown')}")


def _render_ingest_result(result: dict) -> None:
    decision = result.get("decision") or {}
    operation = result.get("operation", decision.get("operation", "UNKNOWN"))
    reason = result.get("reason_code", decision.get("reason_code", ""))
    explanation = decision.get("explanation") or reason.replace("_", " ").title()
    symbols = {"ADD": "+", "REPLACE": "↻", "MODIFY": "✎", "COEXIST": "⇄", "REJECT": "×"}
    with st.container(border=True):
        st.markdown(
            f"<div class='mm-decision'><div class='mm-decision-row'><span class='mm-op'><span class='mm-op-mark'>{symbols.get(operation, '·')}</span>{html.escape(operation)}</span><span class='mm-pill'>{html.escape(reason.replace('_', ' ').title() or 'Decision recorded')}</span></div><p class='mm-decision-copy'>{html.escape(explanation)}</p></div>",
            unsafe_allow_html=True,
        )
        left, middle, right = st.columns(3)
        left.metric("Resolution rule", reason or "—")
        middle.metric("Decision heuristic", f"{decision.get('resolution_confidence', 0):.2f}")
        right.metric("Clarification", "Required" if decision.get("requires_clarification") else "Not needed")
        memory_ids = result.get("memory_ids") or []
        target_ids = decision.get("target_memory_ids", [])
        pills = []
        if memory_ids:
            pills.append("<span class='mm-pill'>Result record(s): " + html.escape(", ".join(memory_ids)) + "</span>")
        if target_ids:
            pills.append("<span class='mm-pill'>Existing target(s): " + html.escape(", ".join(target_ids)) + "</span>")
        if pills:
            st.markdown("<div class='mm-pill-row'>" + "".join(pills) + "</div>", unsafe_allow_html=True)
        event_id = result.get("event_id")
        if event_id:
            signal_rows = _query(
                "SELECT e.fact_json, e.resolution_conf, s.reliability FROM resolution_events e JOIN sources s USING(source_id) WHERE e.event_id=?",
                (event_id,),
            )
            if signal_rows:
                row = signal_rows[0]
                fact = _json_load(row["fact_json"], {})
                extraction_conf = fact.get("extraction_confidence")
                with st.expander("Confidence details · heuristic signals", expanded=False):
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Extraction estimate", "—" if extraction_conf is None else f"{float(extraction_conf):.2f}")
                    c2.metric("Source reliability", f"{float(row['reliability']):.2f}")
                    c3.metric("Resolution heuristic", f"{float(row['resolution_conf']):.2f}")
                    st.caption("These are model estimates and configured heuristics, not calibrated probabilities.")
        if decision.get("requires_clarification"):
            st.warning("The system preserved the uncertainty instead of arbitrarily choosing a winner.")
        if operation == "REJECT":
            st.info("This input is retained as a resolution event, not as an accepted memory.")

def _render_answer(answer) -> None:
    answer_data = _as_dict(answer)
    status = answer_data.get("status", "UNKNOWN")
    answer_text = answer_data.get("text", "No answer returned.")
    st.markdown(
        f"<div class='mm-answer'><div class='mm-answer-label'>{html.escape(status)} · Retrieved from stored memory</div><div class='mm-answer-text'>{html.escape(answer_text)}</div></div>",
        unsafe_allow_html=True,
    )
    memories = answer_data.get("memories", [])
    if memories:
        section_header("Evidence trail")
        for memory in memories:
            with st.expander(f"{memory.get('id')} · {memory.get('value')}", expanded=False):
                a, b, c = st.columns(3)
                a.metric("Status", ", ".join(memory.get("labels", [])) or status)
                b.metric("Valid from", memory.get("valid_from") or "Start unknown")
                c.metric("Valid until", memory.get("valid_to") or "Open-ended")
                if memory.get("context"):
                    st.caption("Context")
                    st.json(memory.get("context", {}))
                _render_source_list(memory.get("sources", []))
    if answer_data.get("used_llm"):
        st.caption("The LLM phrased the response. Python selected the supporting memories and checked the references.")
    else:
        st.caption("Deterministic response · assembled from retrieved SQLite records.")

def _render_chat(engine: MemoryMeshEngine, mode: str) -> None:
    page_header("01 / MEMORY INTERFACE", "Memory Chat", "Give MemoryMesh a new fact, or ask it to retrieve what it knows.",
                "LIVE MEMORY ENGINE" if mode == "live" else "REPLAY MODE")
    demo_summary = st.session_state.get("demo_summary")
    if demo_summary:
        with st.expander("Latest synthetic demo run · D01–D11", expanded=False):
            demo_rows = []
            for item in demo_summary:
                for result in item.get("results", []):
                    decision = result.get("decision") or {}
                    demo_rows.append({
                        "Scenario": item.get("id"),
                        "Operation": result.get("operation", decision.get("operation", "UNKNOWN")),
                        "Reason": result.get("reason_code", decision.get("reason_code", "")),
                        "Memory IDs": ", ".join(result.get("memory_ids", [])),
                    })
            if demo_rows:
                st.dataframe(pd.DataFrame(demo_rows), use_container_width=True, hide_index=True)
            else:
                st.caption("The demo ran but did not return extracted fact decisions. Check extraction errors in the Conflict Center.")
    action = st.radio("Choose an action", ["Tell · Add or update a memory", "Ask · Retrieve a memory"], horizontal=True)
    if action.startswith("Tell"):
        source_options = ["user_statement", "system_record", "official_document", "colleague_report", "third_party", "rumor"]
        source_type = st.selectbox("Source type", source_options, index=0,
                                   help="Source reliability is a configured heuristic, not proof that a statement is true.")
        statement = st.text_area("What should MemoryMesh remember?", height=120,
                                 placeholder="Example: Server A in production migrated to Python 3.12 in March 2026.",
                                 key="tell_text")
        if st.button("Process information  →", type="primary", disabled=not statement.strip()):
            st.session_state.pop("last_answer", None)
            st.session_state.pop("last_ingest_results", None)
            with st.spinner("Extracting facts and applying deterministic memory rules…"):
                try:
                    results = engine.ingest(statement.strip(), source_type)
                    st.session_state["last_ingest_results"] = results
                    st.session_state["last_ingest_text"] = statement.strip()
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")
                    st.info("Check the selected LLM mode. For a first-time extraction, select Live; Replay requires a previously cached response.")
        results = st.session_state.get("last_ingest_results")
        if results:
            st.markdown("---")
            st.subheader("Memory decision")
            st.caption(f"Input: {st.session_state.get('last_ingest_text', '')}")
            for index, result in enumerate(results, start=1):
                if len(results) > 1:
                    st.markdown(f"#### Extracted fact {index}")
                _render_ingest_result(result)
    else:
        question = st.text_area("Ask about stored information", height=100,
                                placeholder="Example: What Python version does Server A run in production now?",
                                key="ask_text")
        if st.button("Ask MemoryMesh  →", type="primary", disabled=not question.strip()):
            st.session_state.pop("last_answer", None)
            with st.spinner("Retrieving relevant memories…"):
                try:
                    answer = engine.ask(question.strip())
                    st.session_state["last_answer"] = _as_dict(answer)
                except Exception as exc:
                    st.session_state.pop("last_answer", None)
                    st.error(f"Question failed: {exc}")
        saved = st.session_state.get("last_answer")
        if saved:
            st.markdown("---")
            # Rehydrate display-only values; answer is already a validated structured result.
            from memorymesh.schemas import Answer
            _render_answer(Answer.model_validate(saved))
    if mode == "replay":
        st.info("Replay mode uses cached Gemini responses. A cache miss on fact extraction means you need to switch to Live for that input once.")


def _render_conflict_center() -> None:
    page_header("02 / GOVERNANCE", "Conflict Center", "An audit view of how new claims were reconciled with existing memory.", "TRACEABLE DECISIONS")
    rows = _query(
        """SELECT e.event_id, e.operation, e.reason_code, e.explanation, e.target_memory_ids,
                  e.resolution_conf, e.requires_clarification, e.decided_by, e.created_at,
                  s.source_type, s.raw_text
           FROM resolution_events e JOIN sources s USING(source_id)
           ORDER BY e.created_at DESC, e.rowid DESC"""
    )
    if rows:
        section_header("Decision ledger")
        frame = pd.DataFrame([dict(r) for r in rows])
        frame["requires_clarification"] = frame["requires_clarification"].map(lambda v: "Yes" if v else "No")
        st.dataframe(frame[["event_id", "operation", "reason_code", "source_type", "requires_clarification", "created_at"]],
                     use_container_width=True, hide_index=True)
        event_ids = [r["event_id"] for r in rows]
        selected = st.selectbox("Inspect resolution event", event_ids)
        event = next(r for r in rows if r["event_id"] == selected)
        with st.container(border=True):
            st.markdown(f"### {_badge_for(event['operation'])} · {event['event_id']}")
            st.write(event["explanation"])
            st.write(f"**Reason:** `{event['reason_code']}`")
            st.write(f"**Source type:** {event['source_type']}")
            st.write(f"**Input:** {event['raw_text']}")
            st.write(f"**Target memories:** {', '.join(_json_load(event['target_memory_ids'], [])) or 'None'}")
            st.write(f"**Resolution heuristic:** {event['resolution_conf']:.2f}")
            if event["requires_clarification"]:
                st.warning("Clarification required.")
    else:
        st.info("No resolution events yet. Use Memory Chat or load the synthetic demo storyline.")

    disputed = _query(
        """SELECT m.memory_id, e.canonical_name, m.predicate, m.value, m.context, m.recorded_at
           FROM memories m JOIN entities e USING(entity_id)
           WHERE m.status='DISPUTED' ORDER BY m.recorded_at"""
    )
    review = _query(
        """SELECT m.memory_id, e.canonical_name, m.predicate, m.value, m.review_reason
           FROM memories m JOIN entities e USING(entity_id)
           WHERE m.needs_review=1 ORDER BY m.recorded_at"""
    )
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Disputed memories")
        if disputed:
            data = [dict(r) for r in disputed]
            for item in data:
                item["context"] = _json_load(item["context"])
            st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)
        else:
            st.caption("No disputed memories.")
    with col2:
        st.subheader("Needs review")
        if review:
            st.dataframe(pd.DataFrame([dict(r) for r in review]), use_container_width=True, hide_index=True)
        else:
            st.caption("No dependent memories currently flagged for review.")


def _render_memory_explorer() -> None:
    page_header("03 / KNOWLEDGE STORE", "Memory Explorer", "Inspect retained facts, their time validity and the evidence behind them.", "SOURCE-TRACEABLE MEMORY")
    rows = _query(
        """SELECT m.*, e.canonical_name FROM memories m JOIN entities e USING(entity_id)
           ORDER BY m.recorded_at DESC"""
    )
    if not rows:
        st.info("No memories stored yet. Add information in Memory Chat or load the demo storyline.")
        return
    records = [dict(r) for r in rows]
    entities = sorted({r["canonical_name"] for r in records})
    predicates = sorted({r["predicate"] for r in records})
    statuses = sorted({r["status"] for r in records})
    section_header("Filter memory")
    c1, c2, c3 = st.columns(3)
    with c1:
        entity_filter = st.selectbox("Entity", ["All", *entities])
    with c2:
        predicate_filter = st.selectbox("Predicate", ["All", *predicates])
    with c3:
        status_filter = st.selectbox("Status", ["All", *statuses])
    filtered = [r for r in records
                if (entity_filter == "All" or r["canonical_name"] == entity_filter)
                and (predicate_filter == "All" or r["predicate"] == predicate_filter)
                and (status_filter == "All" or r["status"] == status_filter)]
    display = []
    for r in filtered:
        display.append({
            "memory_id": r["memory_id"], "entity": r["canonical_name"],
            "predicate": r["predicate"], "value": r["value"],
            "context": _json_load(r["context"]), "status": r["status"],
            "valid_from": r["valid_from"], "valid_to": r["valid_to"],
            "recorded_at": r["recorded_at"], "needs_review": bool(r["needs_review"]),
        })
    section_header("Stored records")
    st.dataframe(pd.DataFrame(display), use_container_width=True, hide_index=True)
    if not filtered:
        st.warning("No memories match the selected filters.")
        return
    selected_id = st.selectbox("Inspect memory", [r["memory_id"] for r in filtered])
    selected = next(r for r in filtered if r["memory_id"] == selected_id)
    with st.container(border=True):
        st.markdown(f"### {selected['memory_id']} · {selected['canonical_name']}")
        st.subheader(selected["value"])
        st.write({
            "predicate": selected["predicate"],
            "context": _json_load(selected["context"]),
            "status": selected["status"],
            "valid_from": selected["valid_from"],
            "valid_from_precision": selected["valid_from_precision"],
            "valid_to": selected["valid_to"],
            "recorded_at": selected["recorded_at"],
            "extraction_confidence": selected["extraction_conf"],
            "source_reliability": selected["source_reliability"],
            "resolution_confidence": selected["resolution_conf"],
            "combined_confidence_heuristic": selected["combined_conf"],
            "needs_review": bool(selected["needs_review"]),
            "review_reason": selected["review_reason"],
        })
        sources = _query(
            """SELECT s.source_id, s.source_type, s.raw_text, s.recorded_at, ms.role, ms.excerpt
               FROM memory_sources ms JOIN sources s USING(source_id)
               WHERE ms.memory_id=? ORDER BY s.recorded_at""", (selected_id,)
        )
        st.markdown("#### Provenance")
        _render_source_list([dict(r) for r in sources])
        versions = _query("SELECT * FROM memory_versions WHERE memory_id=? ORDER BY version_no", (selected_id,))
        st.markdown("#### Previous versions")
        if versions:
            st.dataframe(pd.DataFrame([dict(r) for r in versions]), use_container_width=True, hide_index=True)
        else:
            st.caption("No MODIFY version snapshots.")
        relations = _query(
            """SELECT from_memory, to_memory, rel_type, event_id FROM relations
               WHERE from_memory=? OR to_memory=? ORDER BY rel_id""", (selected_id, selected_id)
        )
        st.markdown("#### Relationships")
        if relations:
            st.dataframe(pd.DataFrame([dict(r) for r in relations]), use_container_width=True, hide_index=True)
        else:
            st.caption("No stored relationships.")


def _graph_figure(graph: nx.MultiDiGraph) -> go.Figure:
    fig = go.Figure()
    if graph.number_of_nodes() == 0:
        fig.update_layout(title="No graph data yet", height=450)
        return fig
    positions = nx.spring_layout(graph, seed=17, k=0.9)
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for source, target, _key, attrs in graph.edges(keys=True, data=True):
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        edge_x.extend([float(x0), float(x1), None])
        edge_y.extend([float(y0), float(y1), None])
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line={"width": 1, "color": "#64748b"},
                             hoverinfo="none", name="Relationships"))

    groups = [
        ("Entity", [n for n, d in graph.nodes(data=True) if d.get("node_type") == "entity"], "#2563eb", "circle"),
        ("Source", [n for n, d in graph.nodes(data=True) if d.get("node_type") == "source"], "#a855f7", "diamond"),
    ]
    for label, nodes, color, symbol in groups:
        if not nodes:
            continue
        fig.add_trace(go.Scatter(
            x=[float(positions[n][0]) for n in nodes], y=[float(positions[n][1]) for n in nodes],
            mode="markers+text", text=[graph.nodes[n].get("label", n) for n in nodes],
            textposition="bottom center", marker={"size": 18, "color": color, "symbol": symbol,
                                                    "line": {"width": 1, "color": "white"}},
            customdata=[[n, graph.nodes[n].get("node_type", "")] for n in nodes],
            hovertemplate="%{text}<br>ID: %{customdata[0]}<extra>" + label + "</extra>", name=label,
        ))
    for status, color in [("ACTIVE", "#16a34a"), ("HISTORICAL", "#64748b"), ("DISPUTED", "#ea580c")]:
        nodes = [n for n, d in graph.nodes(data=True)
                 if d.get("node_type") == "memory" and d.get("status") == status]
        if not nodes:
            continue
        fig.add_trace(go.Scatter(
            x=[float(positions[n][0]) for n in nodes], y=[float(positions[n][1]) for n in nodes],
            mode="markers+text", text=[graph.nodes[n].get("label", n) for n in nodes],
            textposition="top center", marker={"size": 22, "color": color, "symbol": "circle",
                                                "line": {"width": 1.5, "color": "white"}},
            customdata=[[n, graph.nodes[n].get("needs_review", False)] for n in nodes],
            hovertemplate="%{text}<br>ID: %{customdata[0]}<br>Needs review: %{customdata[1]}<extra>Memory · " + status + "</extra>",
            name=f"Memory · {status}",
        ))
    fig.update_layout(
        height=620, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(8,18,15,.18)", font={"family": "DM Sans", "color": "#cfe0d5"}, showlegend=True,
        margin={"l": 10, "r": 10, "t": 35, "b": 10},
        xaxis={"visible": False}, yaxis={"visible": False},
        title="Persisted memory relationships",
        legend={"orientation": "h", "y": 1.02, "x": 0},
    )
    return fig


def _render_graph_timeline(fixed_now: str) -> None:
    page_header("04 / TEMPORAL KNOWLEDGE", "Graph & Timeline", "Explore how entities, memories and sources connect—and how facts change over time.", "RELATIONSHIP MAP")
    with connect(DB_PATH) as conn:
        graph = build_graph(conn)
    if graph.number_of_nodes():
        section_header("Persisted relationship map")
        st.plotly_chart(_graph_figure(graph), use_container_width=True, config={"displayModeBar": False})
        node_options = [n for n, d in graph.nodes(data=True) if d.get("node_type") in {"memory", "entity", "source"}]
        selected = st.selectbox("Inspect graph node", node_options,
                                format_func=lambda n: f"{n} · {graph.nodes[n].get('label', '')}")
        st.write({"id": selected, **graph.nodes[selected]})
        adjacent = []
        for source, target, data in graph.edges(selected, data=True):
            adjacent.append({"direction": "outgoing", "node": target, **data})
        for source, target, data in graph.in_edges(selected, data=True):
            adjacent.append({"direction": "incoming", "node": source, **data})
        if adjacent:
            st.dataframe(pd.DataFrame(adjacent), use_container_width=True, hide_index=True)
    else:
        st.info("The graph will appear after memories have been ingested.")

    st.markdown("---")
    section_header("Temporal history")
    rows = _query(
        """SELECT m.memory_id, e.canonical_name, m.predicate, m.value, m.context,
                  m.valid_from, m.valid_to, m.valid_from_precision, m.status
           FROM memories m JOIN entities e USING(entity_id) ORDER BY e.canonical_name, m.predicate, m.recorded_at"""
    )
    if not rows:
        st.caption("No timeline data yet.")
        return
    data = [dict(r) for r in rows]
    unknown = [r for r in data if not r["valid_from"]]
    known = [r for r in data if r["valid_from"]]
    if known:
        cap_end = pd.to_datetime(fixed_now, errors="coerce") + pd.Timedelta(days=1)
        timeline_rows = []
        for row in known:
            start = pd.to_datetime(row["valid_from"], errors="coerce")
            end = pd.to_datetime(row["valid_to"], errors="coerce") if row["valid_to"] else cap_end
            if pd.isna(start) or pd.isna(end) or end <= start:
                continue
            timeline_rows.append({
                "Memory": row["memory_id"],
                "Entity / predicate / value": f"{row['canonical_name']} · {row['predicate']} · {row['value']}",
                "Start": start, "End": end, "Status": row["status"],
            })
        if timeline_rows:
            frame = pd.DataFrame(timeline_rows)
            fig = px.timeline(frame, x_start="Start", x_end="End", y="Entity / predicate / value",
                              color="Status", hover_data=["Memory", "Start", "End"])
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(8,18,15,.18)", font={"family": "DM Sans", "color": "#cfe0d5"}, height=max(300, 65 * len(timeline_rows)), margin={"l": 10, "r": 10, "t": 25, "b": 10})
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Open-ended intervals are visually capped at {fixed_now} for display only; the database keeps valid_to empty.")
        else:
            st.info("No valid date intervals could be plotted.")
    else:
        st.info("No memories have a known valid_from date yet.")
    if unknown:
        st.markdown("**Memories with unknown start dates**")
        st.dataframe(pd.DataFrame([{
            "memory_id": r["memory_id"], "entity": r["canonical_name"], "predicate": r["predicate"],
            "value": r["value"], "status": r["status"], "valid_to": r["valid_to"],
            "date_precision": r["valid_from_precision"],
        } for r in unknown]), use_container_width=True, hide_index=True)


def _render_evaluation(engine: MemoryMeshEngine) -> None:
    page_header("05 / MEASUREMENT", "Evaluation Lab", "A transparent, hand-labelled prototype evaluation—not a general benchmark.", "EVIDENCE OVER CLAIMS")
    counts = _counts()
    if counts["events"] == 0:
        st.info("Load the synthetic demo storyline before running evaluation.")
        return
    if st.button("Run evaluation", type="primary"):
        with st.spinner("Scoring structured answers against the synthetic evaluation set…"):
            try:
                results = score_answers(engine)
                output_path = Path(DB_PATH).parent / "eval_results.json"
                output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
                st.session_state["evaluation_results"] = results
                st.success(f"Evaluation saved to {output_path}")
            except Exception as exc:
                st.error(f"Evaluation failed: {exc}")
    results = st.session_state.get("evaluation_results")
    eval_path = Path(DB_PATH).parent / "eval_results.json"
    if results is None and eval_path.exists():
        try:
            results = json.loads(eval_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            results = None
    if not results:
        st.caption("Run evaluation to populate measured results.")
        return
    a, b, c, d = st.columns(4)
    decision_accuracy = results.get("demo_decision_accuracy")
    a.metric("Decision event match", "Not measured" if decision_accuracy is None else f"{decision_accuracy:.1%}")
    b.metric("Strict question accuracy", f"{results.get('memorymesh_question_accuracy', 0):.1%}")
    baseline = results.get("baseline_question_accuracy")
    c.metric("Append-only baseline", "Not measured" if baseline is None else f"{baseline:.1%}")
    state_accuracy = results.get("demo_state_accuracy")
    d.metric("Persisted state checks", "Not measured" if state_accuracy is None else f"{results.get('demo_state_checks_passed', 0)}/{results.get('demo_state_check_count', 0)}")
    st.caption(results.get("demo_decision_metric_definition", "Decision event matching is scored against the fixed synthetic storyline."))
    st.caption(results.get("question_metric_definition", "Question answers are scored against the hand-labelled expected set."))
    if results.get("baseline_metric_definition"):
        st.caption("Baseline comparison: " + results["baseline_metric_definition"])
    decision_details = results.get("demo_decision_details", [])
    if decision_details:
        st.subheader("Expected vs actual decisions")
        st.dataframe(pd.DataFrame(decision_details), use_container_width=True, hide_index=True)
    if results.get("demo_state_checks"):
        st.subheader("Persisted memory-state checks")
        st.dataframe(pd.DataFrame(results["demo_state_checks"]), use_container_width=True, hide_index=True)
    if results.get("details"):
        st.subheader("Question evaluation")
        st.dataframe(pd.DataFrame(results["details"]), use_container_width=True, hide_index=True)
    telemetry = results.get("llm_live_telemetry", {})
    st.subheader("Live Gemini telemetry")
    x, y, z, w = st.columns(4)
    x.metric("Live calls", telemetry.get("live_call_count", 0))
    y.metric("Prompt tokens", telemetry.get("prompt_tokens", 0))
    z.metric("Output tokens", telemetry.get("output_tokens", 0))
    median_ms = telemetry.get("live_latency_median_ms")
    w.metric("Median live LLM latency", "Not measured" if median_ms is None else f"{median_ms:.0f} ms")
    if results.get("memorymesh_answer_latency_median_ms") is not None:
        p, q, r = st.columns(3)
        p.metric("Structured answer median · local retrieval",
                 f"{results['memorymesh_answer_latency_median_ms']:.2f} ms")
        p95 = results.get("memorymesh_answer_latency_p95_ms")
        q.metric("Nearest-rank p95 · local retrieval",
                 "Not measured" if p95 is None else f"{p95:.2f} ms")
        max_ms = results.get("memorymesh_answer_latency_max_ms")
        r.metric("Maximum observed · local retrieval",
                 "Not measured" if max_ms is None else f"{max_ms:.2f} ms")
        st.caption(f"Local retrieval sample count: {results.get('memorymesh_answer_latency_sample_count', 0)}. {results.get('latency_percentile_method', '')}")
    st.caption("LLM token/latency telemetry counts uncached live API calls only. Replay timings are local retrieval measurements, not end-to-end Gemini latency.")


# Sidebar and runtime selection. Advanced controls stay tucked away to keep the workspace focused.
st.sidebar.markdown(
    "<div class='mm-brand'><div class='mm-brand-mark'>✳</div><div><div class='mm-brand-name'>MemoryMesh</div><div class='mm-brand-sub'>Conflict-aware AI memory</div></div></div><div class='mm-side-label'>Workspace</div>",
    unsafe_allow_html=True,
)
# Respect the explicit .env setting. Credentials being present does not mean
# the user intended to make live API calls (and may be rate-limited).
mode_default = settings.llm_mode.capitalize()
mode_default = mode_default if mode_default in {"Live", "Replay"} else "Replay"
fixed_now_default = settings.fixed_now or date.today().isoformat()
try:
    fixed_now_default = date.fromisoformat(fixed_now_default[:10])
except ValueError:
    fixed_now_default = date(2026, 12, 6)
with st.sidebar.expander("Runtime settings", expanded=False):
    mode_label = st.selectbox("LLM mode", ["Live", "Replay"],
                              index=0 if mode_default == "Live" else 1,
                              help="Live calls Gemini on cache misses. Replay uses cached responses only.")
    fixed_now_date = st.date_input("Fixed demo date", value=fixed_now_default)
mode = mode_label.lower()
fixed_now = fixed_now_date.isoformat()
api_configured = bool(settings.api_key and settings.model)
st.sidebar.markdown(
    f"<div class='mm-status-card'><div class='mm-status-row'><span class='mm-status-key'>Runtime</span><span class='mm-status-value'><span class='mm-dot'></span>{mode_label}</span></div><div class='mm-status-row'><span class='mm-status-key'>Model</span><span class='mm-status-value'>{html.escape(settings.model or 'Not set')}</span></div><div class='mm-status-row'><span class='mm-status-key'>API access</span><span class='mm-status-value'>{'Configured' if api_configured else 'Not configured'}</span></div><div class='mm-status-row'><span class='mm-status-key'>Storage</span><span class='mm-status-value'>Local SQLite</span></div></div>",
    unsafe_allow_html=True,
)
if mode == "live" and not api_configured:
    st.sidebar.error("Live mode requires GEMINI_API_KEY and GEMINI_MODEL in .env.")
page_labels = {
    "◈  Chat": "Chat",
    "⌁  Conflict Center": "Conflict Center",
    "▦  Memory Explorer": "Memory Explorer",
    "⌘  Graph & Timeline": "Graph and Timeline",
    "▤  Evaluation": "Evaluation",
}
if "nav_choice" not in st.session_state:
    st.session_state["nav_choice"] = "◈  Chat"
selected_label = st.sidebar.radio("", list(page_labels.keys()), key="nav_choice", label_visibility="collapsed")
page = page_labels[selected_label]
with st.sidebar.expander("Demo & data controls", expanded=False):
    st.caption("Synthetic scenarios D01–D11. Loading builds a staging database first and replaces the active demo only after all scenarios succeed.")
    if st.button("Load demo storyline", type="primary", use_container_width=True,
                 help="Builds D01–D11 in a temporary database, using the documented fixture fallback if the cache/API is unavailable."):
        if mode == "live" and not api_configured:
            st.error("Configure your Gemini API key and model in .env first.")
        else:
            staging_db = DB_PATH.with_name(DB_PATH.stem + ".staging" + DB_PATH.suffix)
            staging_metadata = DB_PATH.parent / (DB_PATH.stem + ".demo_run_metadata.staging.json")
            final_metadata = DB_PATH.parent / "demo_run_metadata.json"
            progress = None
            try:
                _reset_database(staging_db)
                engine_for_demo = _make_engine(mode, fixed_now, staging_db)
                progress = st.progress(0, text="Loading demo storyline into staging database…")

                def update_progress(index, total, scenario_id):
                    progress.progress(index / total, text=f"Processed {scenario_id} · {index}/{total}")

                summary, metadata = run_demo_storyline(
                    engine_for_demo, mode=mode, fixed_now=fixed_now,
                    metadata_path=staging_metadata, on_progress=update_progress,
                )
                # Ensure SQLite has checkpointed all WAL data before replacing the
                # active database. A failed staging run leaves the previous demo intact.
                with connect(staging_db) as staging_conn:
                    staging_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                for suffix in ("-wal", "-shm"):
                    sidecar = Path(str(staging_db) + suffix)
                    if sidecar.exists():
                        sidecar.unlink()
                for suffix in ("-wal", "-shm"):
                    sidecar = Path(str(DB_PATH) + suffix)
                    if sidecar.exists():
                        sidecar.unlink()
                os.replace(staging_db, DB_PATH)
                os.replace(staging_metadata, final_metadata)
                stale_eval = DB_PATH.parent / "eval_results.json"
                if stale_eval.exists():
                    stale_eval.unlink()
                st.session_state["demo_summary"] = summary
                for key in ("last_ingest_results", "last_answer", "evaluation_results"):
                    st.session_state.pop(key, None)
                progress.empty()
                fixture_ids = metadata.get("fixture_fallback_ids", [])
                if fixture_ids:
                    st.warning(
                        "Demo loaded with explicitly authored synthetic extraction fixtures for "
                        + ", ".join(fixture_ids)
                        + ". These scenarios are not represented as live Gemini extractions."
                    )
                else:
                    st.success("Demo storyline processed from Gemini/cache responses.")
            except Exception as exc:
                if progress is not None:
                    progress.empty()
                for candidate in (staging_db, Path(str(staging_db) + "-wal"),
                                  Path(str(staging_db) + "-shm"), staging_metadata):
                    if candidate.exists():
                        candidate.unlink()
                st.error(f"Demo stopped; the previous active database was preserved: {exc}")
    confirm_reset = st.checkbox("I understand reset deletes local demo memories")
    if st.button("Reset local database", disabled=not confirm_reset, use_container_width=True):
        _reset_database()
        for key in ("last_ingest_results", "last_answer", "evaluation_results", "demo_summary"):
            st.session_state.pop(key, None)
        st.success("Local database reset.")
engine = _make_engine(mode, fixed_now)
counts = _counts()
st.sidebar.markdown(
    f"<div class='mm-status-card'><div class='mm-status-row'><span class='mm-status-key'>Stored memories</span><span class='mm-status-value'>{counts['total']}</span></div><div class='mm-status-row'><span class='mm-status-key'>Resolution events</span><span class='mm-status-value'>{counts['events']}</span></div><div class='mm-status-row'><span class='mm-status-key'>Open review flags</span><span class='mm-status-value'>{counts['needs_review']}</span></div></div>",
    unsafe_allow_html=True,
)
if page == "Chat":
    _render_chat(engine, mode)
elif page == "Conflict Center":
    _render_conflict_center()
elif page == "Memory Explorer":
    _render_memory_explorer()
elif page == "Graph and Timeline":
    _render_graph_timeline(fixed_now)
elif page == "Evaluation":
    _render_evaluation(engine)
st.markdown("<div class='mm-footer-note'>MEMORYMESH · SYNTHETIC DEMONSTRATION DATA · CONFIDENCE SIGNALS ARE HEURISTICS, NOT CALIBRATED PROBABILITIES.</div>", unsafe_allow_html=True)
