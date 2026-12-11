import json

import settings
from schemas import Entity, Relation
from src.storage import knowledge_graph


def test_graph_reloads_when_another_process_replaces_graph_file(tmp_path, monkeypatch):
    graph_path = tmp_path / "graph.json"
    monkeypatch.setattr(settings, "GRAPH_PATH", graph_path)
    knowledge_graph.build_graph(
        [Entity("ACC-001", "account", "Figma", {"domain": "figma.example"})], []
    )
    knowledge_graph.save_graph()
    assert knowledge_graph.find_entities_in_text("Figma") == ["ACC-001"]

    payload = json.loads(graph_path.read_text(encoding="utf-8"))
    payload["nodes"] = [{
        "id": "ACC-002",
        "type": "account",
        "name": "Northwind",
        "aliases": [],
        "attributes": {"domain": "northwind.example"},
    }]
    graph_path.write_text(json.dumps(payload), encoding="utf-8")

    assert knowledge_graph.find_entities_in_text("Northwind") == ["ACC-002"]
    assert knowledge_graph.find_entities_in_text("northwind.example") == ["ACC-002"]
    assert knowledge_graph.find_entities_in_text("Figma") == []


def test_fuzzy_entity_lookup_uses_indexed_candidates_and_caches_results(monkeypatch):
    knowledge_graph.build_graph(
        [
            Entity("ACC-001", "account", "Figma"),
            Entity("ACC-002", "account", "Northwind"),
            Entity("ACC-003", "account", "Allied Corp"),
        ],
        [],
    )
    calls = []
    original_ratio = knowledge_graph._ratio

    def counting_ratio(left, right):
        calls.append((left, right))
        return original_ratio(left, right)

    monkeypatch.setattr(knowledge_graph, "_ratio", counting_ratio)
    assert knowledge_graph.find_entities_in_text("What happened at Figmaa?") == ["ACC-001"]
    first_call_count = len(calls)
    assert first_call_count < 20

    assert knowledge_graph.find_entities_in_text("What happened at Figmaa?") == ["ACC-001"]
    assert len(calls) == first_call_count


def test_visualization_enforces_account_scope_without_crossing_shared_nodes():
    knowledge_graph.build_graph(
        [
            Entity("ACC-001", "account", "Figma"),
            Entity("ACC-002", "account", "Northwind"),
            Entity("OPP-001", "opportunity", "Figma deal", {"account_id": "ACC-001"}),
            Entity("OPP-002", "opportunity", "Northwind deal", {"account_id": "ACC-002"}),
            Entity("CON-001", "contact", "Shared CRM contact", {"account_id": "ACC-001"}),
            Entity("CON-002", "contact", "Denied contact", {"account_id": "ACC-002"}),
            Entity("EM-001", "email", "Shared thread"),
            Entity("EM-002", "email", "Denied-only thread", {"thread_id": "TH-DENIED"}),
            Entity(
                "INT:alice@example.com", "contact", "Alice",
                {"internal": True, "seen_in": ["EM-001", "EM-002"]},
            ),
        ],
        [
            Relation("OPP-001", "ACC-001", "belongs_to"),
            Relation("OPP-002", "ACC-002", "belongs_to"),
            Relation("CON-001", "ACC-001", "works_at"),
            Relation("EM-001", "ACC-001", "about"),
            Relation("EM-001", "ACC-002", "about"),
            Relation("EM-001", "CON-002", "sent_to"),
            Relation("EM-001", "INT:alice@example.com", "sent_by"),
            Relation("EM-002", "ACC-002", "about"),
            Relation("EM-002", "CON-001", "sent_to"),
        ],
    )

    scoped = knowledge_graph.get_visualization(["ACC-001"])
    node_ids = {node["id"] for node in scoped["nodes"]}
    assert node_ids == {"ACC-001", "OPP-001", "CON-001", "EM-001", "INT:alice@example.com"}
    assert "EM-002" not in node_ids
    assert all("ACC-002" not in (edge["source"], edge["target"]) for edge in scoped["edges"])
    assert all("seen_in" not in node["attributes"] for node in scoped["nodes"])

    unrestricted = knowledge_graph.get_visualization(["*"])
    assert len(unrestricted["nodes"]) == 9
    assert all("seen_in" not in node["attributes"] for node in unrestricted["nodes"])
    assert knowledge_graph.get_visualization([])["nodes"] == []
