import xml.etree.ElementTree as ET

from main import print_answer
from schemas import AnswerResult, Chunk, RetrievedContext, User
from src.inference import output_guardrails
from src.query.prompt_builder import build_prompt, strip_source_citations


def test_prompt_requests_customer_ready_language_and_relevant_follow_up():
    system_prompt = build_prompt(
        "Why did this opportunity stall and what should we do next?",
        RetrievedContext(),
    )[0]["content"]

    assert "suitable to share directly with a customer" in system_prompt
    assert "Do not include source markers, citations" in system_prompt
    assert "end with one concise, relevant follow-up question" in system_prompt
    assert "You cannot send emails, schedule meetings, update CRM records" in system_prompt
    assert '"You could schedule a follow-up"' in system_prompt


def test_external_action_claim_is_replaced_with_capability_notice(monkeypatch):
    monkeypatch.setattr(output_guardrails, "get_client", lambda: None)
    answer, flags = output_guardrails.run_output_guardrails(
        "I'll schedule a meeting with the customer and update the CRM record.",
        RetrievedContext(),
        User(user_id="carol", name="Internal User 03", role="manager", allowed_account_ids=["*"]),
    )

    assert answer == output_guardrails.ACTION_LIMITATION_MESSAGE
    assert flags == ["unsupported_external_action_claim"]
    assert not output_guardrails.has_unsupported_external_action_claim(
        "You could schedule the meeting; I can draft an invitation for you."
    )
    assert output_guardrails.has_unsupported_external_action_claim(
        "I can help you schedule a meeting."
    )


def test_prompt_uses_escaped_xml_sections_for_context_and_question():
    graph_fact = "Jordan Blake <not-a-tag> & Figma"
    question = "What did Jordan say about <pricing>?"
    context = RetrievedContext(
        graph_facts=[graph_fact],
        sql_rows=[{"row_type": "query_result", "opportunity_id": "OPP-001", "name": "Figma & Co"}],
        chunks=[Chunk(
            chunk_id="chunk-1",
            text="The quote was below $350k & included support.",
            source_type="email",
            source_file="emails/emails.jsonl",
            source_record_id="EM-0001",
        )],
        conversation_summary="Jordan asked about <pricing>.",
    )

    content = build_prompt(question, context)[1]["content"]
    root = ET.fromstring(content)

    assert root.findtext("./conversation_memory") == context.conversation_summary
    assert root.findtext("./retrieved_context/graph_facts/fact") == graph_fact
    assert root.findtext("./current_question") == question
    assert "<not-a-tag>" not in content


def test_prompt_includes_owner_user_id_for_opportunity_rows():
    context = RetrievedContext(
        sql_rows=[{
            "row_type": "opportunity",
            "opportunity_id": "OPP-030",
            "account_id": "ACC-015",
            "name": "Maintenance Readiness Pilot",
            "owner_user_id": "arjun",
        }]
    )

    content = build_prompt("Who owns this opportunity?", context)[1]["content"]

    assert "owner_user_id" in content
    assert "arjun" in content


def test_prompt_includes_structured_memory_and_marks_unresolved_conflicts():
    context = RetrievedContext(memory_insights=[{
        "entry_id": "entry-1",
        "memory_key": "internal-key",
        "insight_type": "fact",
        "subject": "Enterprise Q4",
        "predicate": "budget concern",
        "value": "too high",
        "evidence": "The budget is too high.",
        "conflict_status": "unresolved conflict",
        "corroborating_sources": 1,
        "source_file": "emails/a.jsonl",
        "source_record_id": "EM-001",
    }])

    content = build_prompt("What was the concern?", context)[1]["content"]
    root = ET.fromstring(content)

    claim = root.find("./retrieved_context/structured_memory/claim")
    assert claim is not None
    assert claim.findtext("value") == "too high"
    assert claim.findtext("conflict_status") == "unresolved conflict"
    assert "internal-key" not in content


def test_source_markers_are_removed_from_customer_answer():
    answer = "The budget was the main concern [1] & [2]. Consider a phased rollout [3]."

    assert strip_source_citations(answer) == (
        "The budget was the main concern. Consider a phased rollout."
    )


def test_cli_hides_internal_sources_unless_debug(capsys):
    result = AnswerResult(
        answer="A concise customer-ready answer.",
        sources=[{"id": 1, "label": "Knowledge graph facts", "source_file": ""}],
        guardrail_flags=["internal-check"],
    )

    print_answer(result)
    normal_output = capsys.readouterr().out
    assert "A concise customer-ready answer." in normal_output
    assert "Sources:" not in normal_output
    assert "Knowledge graph facts" not in normal_output
    assert "Guardrail flags:" not in normal_output

    print_answer(result, debug=True)
    debug_output = capsys.readouterr().out
    assert "Sources:" in debug_output
    assert "Knowledge graph facts" in debug_output
    assert "Guardrail flags:" in debug_output
