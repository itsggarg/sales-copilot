from schemas import QueryPlan
from src.query import retrieval_orchestrator


def test_relevant_relationship_conflicts_use_display_names(monkeypatch):
    monkeypatch.setattr(
        retrieval_orchestrator.sql_store,
        "get_memory_conflicts",
        lambda _scope, **_kwargs: [{
            "memory_key": "key",
            "insight_type": "relationship",
            "subject": "CONTACT-1",
            "predicate": "works_at",
            "candidates": [
                {
                    "entry_id": "entry-a",
                    "value": "ACCOUNT-1",
                    "evidence": "CONTACT-1 works_at ACCOUNT-1",
                    "source_file": "crm/contacts.csv",
                    "source_record_id": "CONTACT-1",
                },
                {
                    "entry_id": "entry-b",
                    "value": "ACCOUNT-2",
                    "evidence": "CONTACT-1 works_at ACCOUNT-2",
                    "source_file": "emails/a.jsonl",
                    "source_record_id": "EM-001",
                },
            ],
        }],
    )

    def neighborhood(entity_id, depth):
        names = {
            "CONTACT-1": "Jordan Blake",
            "ACCOUNT-1": "Figma",
            "ACCOUNT-2": "Acme",
        }
        return {
            "nodes": [{"entity_id": entity_id, "name": names[entity_id]}],
            "edges": [],
        }

    monkeypatch.setattr(
        retrieval_orchestrator.knowledge_graph,
        "get_neighborhood",
        neighborhood,
    )

    insights = retrieval_orchestrator._relationship_conflict_insights(
        QueryPlan(
            query="Where does Jordan Blake work?",
            route="hybrid",
            account_ids=["*"],
        )
    )

    assert [row["value"] for row in insights] == ["Figma", "Acme"]
    assert all(row["subject"] == "Jordan Blake" for row in insights)
    assert all(row["conflict_status"] == "unresolved conflict" for row in insights)
    assert "CONTACT-1" not in insights[0]["evidence"]
