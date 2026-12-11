import json

import settings
from schemas import Entity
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
