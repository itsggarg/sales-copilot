import csv
import json
import re
from pathlib import Path


RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
EMAIL_RE = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
PERSON_NAME_RE = re.compile(r"[A-Z][a-z]+ [A-Z][a-z]+")
FICTIONAL_PHONE_RE = re.compile(r"\+1-202-555-01\d{2}")


def test_all_sample_email_addresses_use_reserved_example_domains():
    addresses = set()
    for path in RAW.rglob("*"):
        if path.is_file():
            addresses.update(
                address.lower()
                for address in EMAIL_RE.findall(path.read_text(encoding="utf-8-sig"))
            )

    assert addresses
    assert all(address.endswith(".example") for address in addresses)


def test_structured_sample_contacts_and_participants_are_synthetic():
    with (RAW / "crm" / "accounts.csv").open(encoding="utf-8-sig", newline="") as stream:
        accounts = list(csv.DictReader(stream))
    with (RAW / "crm" / "contacts.csv").open(encoding="utf-8-sig", newline="") as stream:
        contacts = list(csv.DictReader(stream))
    users = json.loads((RAW / "users.json").read_text(encoding="utf-8"))["users"]

    assert all(account["domain"].endswith(".example") for account in accounts)
    assert all(
        PERSON_NAME_RE.fullmatch(contact["full_name"])
        and contact["email"].endswith(".example")
        and contact["email"].split("@", 1)[0] == contact["full_name"].lower().replace(" ", ".")
        and FICTIONAL_PHONE_RE.fullmatch(contact["phone"])
        for contact in contacts
    )
    assert all(
        PERSON_NAME_RE.fullmatch(user["name"])
        and user["email"].endswith(".example")
        and user["email"].split("@", 1)[0] == user["name"].lower().replace(" ", ".")
        for user in users
    )

    for line in (RAW / "emails" / "emails.jsonl").read_text(encoding="utf-8").splitlines():
        message = json.loads(line)
        participants = [
            message.get("from") or {},
            *(message.get("to") or []),
            *(message.get("cc") or []),
        ]
        for participant in participants:
            assert PERSON_NAME_RE.fullmatch(participant["name"])
            assert participant["email"].endswith(".example")

    for path in (RAW / "meetings").glob("*.json"):
        meeting = json.loads(path.read_text(encoding="utf-8"))
        for attendee in meeting.get("attendees", []):
            assert PERSON_NAME_RE.fullmatch(attendee["name"])
            assert attendee["email"].endswith(".example")
        for turn in meeting.get("transcript", []):
            assert PERSON_NAME_RE.fullmatch(turn["speaker"])
