from schemas import RawRecord
from src.ingestion import cleaner


def test_email_and_meeting_metadata_are_normalized_and_masked():
    records = [
        RawRecord(
            source_type="email",
            source_file="emails/emails.jsonl",
            record_id="EM-1",
            content="Body",
            metadata={
                "subject": "Call 123-456-7890",
                "from": {"name": " Alice ", "email": "ALICE@EXAMPLE.COM"},
                "sent_at": "2026-03-01T10:00:00Z",
            },
        ),
        RawRecord(
            source_type="meeting",
            source_file="meetings/review.json",
            record_id="MT-1",
            content="Transcript",
            metadata={
                "title": "Review 123-45-6789",
                "summary": "Contact 123-456-7890",
                "transcript_turns": [{"speaker": "Alice", "text": "Call 123-456-7890"}],
            },
        ),
    ]

    cleaned = cleaner.clean_all(records)
    email, meeting = cleaned

    assert "123-456-7890" not in email.metadata["subject"]
    assert "[PHONE]" in email.metadata["subject"]
    assert email.metadata["from"]["email"] == "alice@example.com"
    assert email.metadata["sent_at"].startswith("2026-03-01T10:00:00")
    assert "123-45-6789" not in meeting.metadata["title"]
    assert "[SSN]" in meeting.metadata["title"]
    assert "[PHONE]" in meeting.metadata["summary"]
    assert "[PHONE]" in meeting.metadata["transcript_turns"][0]["text"]


def test_crm_metadata_is_not_pii_masked():
    record = RawRecord(
        source_type="crm_contact",
        source_file="crm/contacts.csv",
        record_id="CON-1",
        content="",
        metadata={"full_name": "Example Person", "phone": "123-456-7890"},
    )

    assert cleaner.clean_all([record])[0].metadata["phone"] == "123-456-7890"
