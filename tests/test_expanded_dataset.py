import csv
import json
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


def _csv(name):
    with (RAW / "crm" / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_expanded_dataset_counts_and_references():
    accounts = _csv("accounts.csv")
    contacts = _csv("contacts.csv")
    opportunities = _csv("opportunities.csv")
    history = _csv("opportunity_history.csv")
    users = json.loads((RAW / "users.json").read_text(encoding="utf-8"))["users"]
    emails = [
        json.loads(line)
        for line in (RAW / "emails" / "emails.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    meetings = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (RAW / "meetings").glob("*.json")
    ]

    assert (len(accounts), len(contacts), len(opportunities)) == (100, 200, 50)
    assert (len(emails), len(meetings), len(users)) == (200, 70, 100)
    assert len(history) >= 70

    account_ids = {row["account_id"] for row in accounts}
    contact_ids = {row["contact_id"] for row in contacts}
    opportunity_ids = {row["opportunity_id"] for row in opportunities}
    user_ids = {row["user_id"] for row in users}
    assert len(account_ids) == 100
    assert len(contact_ids) == 200
    assert len(opportunity_ids) == 50
    assert len(user_ids) == 100
    assert len({row["email_id"] for row in emails}) == 200
    assert {row["email_id"] for row in emails} == {f"EM-{i:04d}" for i in range(1, 201)}
    assert len({row["meeting_id"] for row in meetings}) == 70

    assert all(row["account_id"] in account_ids and row["owner_user_id"] in user_ids for row in accounts)
    assert all(row["account_id"] in account_ids for row in contacts)
    assert all(
        row["account_id"] in account_ids
        and row["primary_contact_id"] in contact_ids
        and row["owner_user_id"] in user_ids
        for row in opportunities
    )
    assert all(row["opportunity_id"] in opportunity_ids for row in history)
    assert all(
        row["allowed_account_ids"] == ["*"]
        or set(row["allowed_account_ids"]) <= account_ids
        for row in users
    )

    # The original records retain their original positions and identifiers.
    assert [row["account_id"] for row in accounts[:15]] == [f"ACC-{i:03d}" for i in range(1, 16)]
    assert [row["contact_id"] for row in contacts[:30]] == [f"CON-{i:03d}" for i in range(1, 31)]
    assert [row["opportunity_id"] for row in opportunities[:30]] == [f"OPP-{i:03d}" for i in range(1, 31)]
    assert [row["email_id"] for row in emails[:7]] == [f"EM-{i:04d}" for i in range(1, 8)]
    assert emails[74]["email_id"] == "EM-0075"
    assert [row["user_id"] for row in users[:15]] == [
        "alice", "bob", "carol", "maya", "devin", "nia", "luis", "ava",
        "ethan", "priya", "theo", "zuri", "noah", "leila", "arjun",
    ]


def test_new_closed_opportunity_histories_end_at_the_recorded_close():
    opportunities = {
        row["opportunity_id"]: row
        for row in _csv("opportunities.csv")
        if row["opportunity_id"] >= "OPP-031" and row["stage"].startswith("Closed")
    }
    history = _csv("opportunity_history.csv")
    for opportunity_id, opportunity in opportunities.items():
        transitions = sorted(
            (
                row for row in history
                if row["opportunity_id"] == opportunity_id and row["field"] == "stage"
            ),
            key=lambda row: row["changed_at"],
        )
        assert transitions[-1]["new_value"] == opportunity["stage"]
        assert transitions[-1]["changed_at"].startswith(opportunity["close_date"])


def test_new_users_have_varied_non_wildcard_access_and_every_new_account_has_contacts():
    users = json.loads((RAW / "users.json").read_text(encoding="utf-8"))["users"]
    contacts = _csv("contacts.csv")

    new_users = users[15:]
    assert len(new_users) == 85
    assert {len(user["allowed_account_ids"]) for user in new_users} == {1, 2, 3, 6}
    assert {user["role"] for user in new_users} == {"rep", "manager"}
    assert all(user["allowed_account_ids"] != ["*"] for user in new_users)
    assert all(
        len([row for row in contacts if row["account_id"] == f"ACC-{index:03d}"]) == 2
        for index in range(16, 101)
    )
