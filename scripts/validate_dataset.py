"""Validate raw and processed Sales Copilot data consistency.

Run from the project root with `python scripts/validate_dataset.py`.
The command is read-only and exits nonzero when a concrete integrity violation is found.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import settings  # noqa: E402
from src.ingestion import change_detector  # noqa: E402
from src.storage import knowledge_graph, sql_store, vector_store  # noqa: E402

RAW = ROOT / "data" / "raw"
EXPECTED_COUNTS = {
    "accounts": 100,
    "contacts": 200,
    "opportunities": 50,
    "history": 152,
    "emails": 200,
    "meetings": 70,
    "users": 100,
}
STAGES = ("Prospecting", "Qualification", "Proposal", "Negotiation", "Closed Won", "Closed Lost")
STAGE_ORDER = {stage: index for index, stage in enumerate(STAGES[:-2])}
STAGE_ORDER.update({"Closed Won": 4, "Closed Lost": 4})


class Validation:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.checks = 0

    def require(self, condition: bool, message: str) -> None:
        self.checks += 1
        if not condition:
            self.errors.append(message)

    def unique(self, values: list[str], label: str) -> None:
        duplicates = sorted(value for value, count in Counter(values).items() if count > 1)
        self.require(not duplicates, f"{label} contains duplicate IDs: {duplicates[:10]}")


def read_csv(name: str) -> list[dict[str, str]]:
    with (RAW / "crm" / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_raw() -> dict[str, Any]:
    return {
        "accounts": read_csv("accounts.csv"),
        "contacts": read_csv("contacts.csv"),
        "opportunities": read_csv("opportunities.csv"),
        "history": read_csv("opportunity_history.csv"),
        "users": json.loads((RAW / "users.json").read_text(encoding="utf-8"))["users"],
        "emails": [
            json.loads(line)
            for line in (RAW / "emails" / "emails.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ],
        "meetings": [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((RAW / "meetings").glob("*.json"))
        ],
    }


def parse_time(value: str, label: str, validation: Validation) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed
    except (TypeError, ValueError):
        validation.require(False, f"{label} has invalid ISO timestamp: {value!r}")
        return None


def participants(record: dict[str, Any], meeting: bool = False) -> list[dict[str, str]]:
    if meeting:
        return record.get("attendees") or []
    return [record.get("from") or {}, *(record.get("to") or []), *(record.get("cc") or [])]


def validate_raw(data: dict[str, Any], v: Validation) -> dict[str, Any]:
    for key, expected in EXPECTED_COUNTS.items():
        v.require(len(data[key]) == expected, f"{key}: expected {expected}, found {len(data[key])}")

    accounts = data["accounts"]
    contacts = data["contacts"]
    opportunities = data["opportunities"]
    history = data["history"]
    users = data["users"]
    emails = data["emails"]
    meetings = data["meetings"]

    v.unique([row["account_id"] for row in accounts], "accounts")
    v.unique([row["contact_id"] for row in contacts], "contacts")
    v.unique([row["opportunity_id"] for row in opportunities], "opportunities")
    v.unique([row["history_id"] for row in history], "opportunity history")
    v.unique([row["email_id"] for row in emails], "emails")
    v.unique([row["meeting_id"] for row in meetings], "meetings")
    v.unique([row["user_id"] for row in users], "users")
    v.unique([row["domain"].lower() for row in accounts], "account domains")
    v.unique([row["email"].lower() for row in contacts], "contact email addresses")
    v.unique([row["email"].lower() for row in users], "user email addresses")

    account_by_id = {row["account_id"]: row for row in accounts}
    contact_by_id = {row["contact_id"]: row for row in contacts}
    opportunity_by_id = {row["opportunity_id"]: row for row in opportunities}
    user_by_id = {row["user_id"]: row for row in users}
    user_by_email = {row["email"].lower(): row for row in users}
    contact_by_email = {row["email"].lower(): row for row in contacts}

    for row in accounts:
        account_id = row["account_id"]
        v.require(bool(re.fullmatch(r"ACC-\d{3}", account_id)), f"Invalid account ID: {account_id}")
        v.require(row["domain"].endswith(".example"), f"{account_id} uses a non-synthetic domain")
        v.require(row["owner_user_id"] in user_by_id, f"{account_id} has unknown owner {row['owner_user_id']}")
        parse_time(row["created_date"], account_id, v)
        owner = user_by_id.get(row["owner_user_id"])
        if owner:
            v.require(
                "*" in owner["allowed_account_ids"] or account_id in owner["allowed_account_ids"],
                f"{account_id} owner {owner['user_id']} lacks account access",
            )

    primary_counts = Counter(row["account_id"] for row in contacts if row["is_primary"].lower() == "true")
    for row in contacts:
        contact_id = row["contact_id"]
        account_id = row["account_id"]
        v.require(bool(re.fullmatch(r"CON-\d{3}", contact_id)), f"Invalid contact ID: {contact_id}")
        v.require(account_id in account_by_id, f"{contact_id} references unknown {account_id}")
        if account_id in account_by_id:
            v.require(
                row["email"].lower().endswith("@" + account_by_id[account_id]["domain"]),
                f"{contact_id} email domain does not match {account_id}",
            )
        v.require(row["is_primary"].lower() in {"true", "false"}, f"{contact_id} has invalid is_primary")
        v.require(bool(re.fullmatch(r"\+1-202-555-\d{4}", row["phone"])), f"{contact_id} has non-synthetic phone")
    for account_id in account_by_id:
        v.require(primary_counts[account_id] == 1, f"{account_id} has {primary_counts[account_id]} primary contacts")

    for row in opportunities:
        opportunity_id = row["opportunity_id"]
        account_id = row["account_id"]
        v.require(bool(re.fullmatch(r"OPP-\d{3}", opportunity_id)), f"Invalid opportunity ID: {opportunity_id}")
        v.require(row["stage"] in STAGES, f"{opportunity_id} has invalid stage {row['stage']}")
        v.require(account_id in account_by_id, f"{opportunity_id} references unknown {account_id}")
        contact = contact_by_id.get(row["primary_contact_id"])
        v.require(contact is not None, f"{opportunity_id} has unknown primary contact")
        if contact:
            v.require(contact["account_id"] == account_id, f"{opportunity_id} primary contact belongs to another account")
        v.require(row["owner_user_id"] in user_by_id, f"{opportunity_id} has unknown owner")
        try:
            v.require(float(row["amount"]) > 0, f"{opportunity_id} amount must be positive")
        except (TypeError, ValueError):
            v.require(False, f"{opportunity_id} has invalid amount {row['amount']!r}")
        created = parse_time(row["created_date"], opportunity_id, v)
        close = parse_time(row["close_date"], opportunity_id, v)
        modified = parse_time(row["last_modified"], opportunity_id, v)
        if created and close:
            v.require(close >= created, f"{opportunity_id} closes before creation")
        if created and modified:
            v.require(modified >= created, f"{opportunity_id} was modified before creation")
        if row["stage"] == "Closed Lost":
            v.require(bool(row["loss_reason"].strip()), f"{opportunity_id} is Closed Lost without a loss reason")
        else:
            v.require(not row["loss_reason"].strip(), f"{opportunity_id} is not Closed Lost but has a loss reason")

    history_by_opportunity: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in history:
        opportunity_id = row["opportunity_id"]
        v.require(opportunity_id in opportunity_by_id, f"{row['history_id']} references unknown {opportunity_id}")
        parse_time(row["changed_at"], row["history_id"], v)
        history_by_opportunity[opportunity_id].append(row)
    for opportunity_id, rows in history_by_opportunity.items():
        opportunity = opportunity_by_id.get(opportunity_id)
        if not opportunity:
            continue
        stage_rows = sorted(
            (row for row in rows if row["field"] == "stage"),
            key=lambda row: row["changed_at"],
        )
        ranks = [STAGE_ORDER.get(row["new_value"], -1) for row in stage_rows]
        v.require(all(current >= previous for previous, current in zip(ranks, ranks[1:])), f"{opportunity_id} stage history moves backward")
        if stage_rows:
            v.require(stage_rows[-1]["new_value"] == opportunity["stage"], f"{opportunity_id} latest history stage disagrees with CRM")
            if opportunity["stage"].startswith("Closed"):
                close_event = parse_time(stage_rows[-1]["changed_at"], opportunity_id, v)
                close_date = parse_time(opportunity["close_date"], opportunity_id, v)
                if close_event and close_date:
                    v.require(close_event.date() <= close_date.date(), f"{opportunity_id} close event occurs after close_date")
        amount_rows = [row for row in rows if row["field"] == "amount"]
        if amount_rows:
            v.require(float(amount_rows[-1]["new_value"]) == float(opportunity["amount"]), f"{opportunity_id} latest history amount disagrees with CRM")

    wildcard_users = [row["user_id"] for row in users if "*" in row["allowed_account_ids"]]
    v.require(wildcard_users == ["carol"], f"Unexpected wildcard users: {wildcard_users}")
    for row in users:
        v.require(set(row["allowed_account_ids"]) <= set(account_by_id) or row["allowed_account_ids"] == ["*"], f"{row['user_id']} has unknown account scope")
        v.require(row["role"] in {"rep", "manager"}, f"{row['user_id']} has unsupported role {row['role']}")
        v.require(row["email"].endswith("@yourco.example"), f"{row['user_id']} has unexpected internal email")

    known_external = {
        "naomi.pierce@figma.example",
        "raj.patel@alliedcorp.example",
    }
    seen_email_content: set[tuple[str, str, str]] = set()
    for record in emails:
        email_id = record["email_id"]
        v.require(bool(re.fullmatch(r"EM-\d{4}", email_id)), f"Invalid email ID: {email_id}")
        parse_time(record["sent_at"], email_id, v)
        fingerprint = (record.get("subject") or "", record.get("sent_at") or "", record.get("body") or "")
        v.require(fingerprint not in seen_email_content, f"{email_id} duplicates another email's content and timestamp")
        seen_email_content.add(fingerprint)
        for participant in participants(record):
            address = str(participant.get("email") or "").lower()
            name = str(participant.get("name") or "")
            v.require(address.endswith(".example"), f"{email_id} participant uses non-synthetic address {address}")
            if address.endswith("@yourco.example"):
                user = user_by_email.get(address)
                v.require(user is not None, f"{email_id} has unknown internal participant {address}")
                if user:
                    v.require(user["name"] == name, f"{email_id} internal participant name/email mismatch: {name} / {address}")
            elif address not in known_external:
                contact = contact_by_email.get(address)
                v.require(contact is not None, f"{email_id} has unknown external participant {address}")
                if contact:
                    v.require(contact["full_name"] == name, f"{email_id} contact name/email mismatch: {name} / {address}")

    for record in meetings:
        meeting_id = record["meeting_id"]
        v.require(bool(re.fullmatch(r"MT-\d{4}", meeting_id)), f"Invalid meeting ID: {meeting_id}")
        start = parse_time(record["start_time"], meeting_id, v)
        end = parse_time(record["end_time"], meeting_id, v)
        if start and end:
            v.require(end > start, f"{meeting_id} ends before it starts")
        v.require(bool(record.get("summary", "").strip()), f"{meeting_id} has no summary")
        v.require(bool(record.get("transcript") or record.get("transcript_turns") or record.get("turns")), f"{meeting_id} has no transcript")
        for participant in participants(record, meeting=True):
            address = str(participant.get("email") or "").lower()
            name = str(participant.get("name") or "")
            v.require(address.endswith(".example"), f"{meeting_id} participant uses non-synthetic address {address}")
            if address.endswith("@yourco.example"):
                user = user_by_email.get(address)
                v.require(user is not None, f"{meeting_id} has unknown internal participant {address}")
                if user:
                    v.require(user["name"] == name, f"{meeting_id} internal participant name/email mismatch")
            elif address not in known_external:
                contact = contact_by_email.get(address)
                v.require(contact is not None, f"{meeting_id} has unknown external participant {address}")
                if contact:
                    v.require(contact["full_name"] == name, f"{meeting_id} contact name/email mismatch")

    return {
        "account_by_id": account_by_id,
        "contact_by_id": contact_by_id,
        "opportunity_by_id": opportunity_by_id,
    }


def validate_processed(data: dict[str, Any], refs: dict[str, Any], v: Validation) -> None:
    # Verify the processed stores only when their manifest exactly matches raw input.
    manifest = change_detector.load_manifest()
    if not manifest.get("files") or not Path(settings.SQLITE_PATH).exists():
        v.require(False, "Processed stores are not initialized; run `python main.py refresh` first")
        return
    current_files = set(change_detector.list_raw_files(RAW))
    v.require(set(manifest.get("files", {})) == current_files, "Manifest file set differs from raw files")
    for relative in current_files:
        expected = change_detector.compute_file_hash(RAW / relative)
        actual = (manifest.get("files", {}).get(relative) or {}).get("hash")
        v.require(actual == expected, f"Manifest hash is stale for {relative}")

    for table, key in (
        ("accounts", "accounts"),
        ("contacts", "contacts"),
        ("opportunities", "opportunities"),
        ("opportunity_history", "history"),
        ("emails_meta", "emails"),
        ("meetings", "meetings"),
    ):
        rows = sql_store.run_query(f"SELECT COUNT(*) AS n FROM {table}")
        v.require(rows[0]["n"] == len(data[key]), f"Processed {table} count differs from raw {key}")

    for row in sql_store.run_query("SELECT * FROM accounts"):
        raw = refs["account_by_id"].get(row["account_id"])
        v.require(raw is not None, f"Processed account {row['account_id']} is absent from raw")
        if raw:
            for field in ("name", "domain", "industry", "owner_user_id", "created_date"):
                v.require(row[field] == raw[field], f"Processed account {row['account_id']} differs in {field}")

    for row in sql_store.run_query("SELECT * FROM opportunities"):
        raw = refs["opportunity_by_id"].get(row["opportunity_id"])
        v.require(raw is not None, f"Processed opportunity {row['opportunity_id']} is absent from raw")
        if raw:
            for field in ("account_id", "primary_contact_id", "name", "currency", "stage", "created_date", "close_date", "owner_user_id"):
                v.require(row[field] == raw[field], f"Processed opportunity {row['opportunity_id']} differs in {field}")
            v.require(float(row["amount"]) == float(raw["amount"]), f"Processed opportunity {row['opportunity_id']} amount differs")

    graph = knowledge_graph._graph()
    v.require(graph is not None, "Knowledge graph is unavailable")
    if graph is not None:
        for account_id in refs["account_by_id"]:
            v.require(account_id in graph, f"Graph is missing {account_id}")
        for contact_id in refs["contact_by_id"]:
            v.require(contact_id in graph, f"Graph is missing {contact_id}")
        for opportunity_id, raw in refs["opportunity_by_id"].items():
            v.require(opportunity_id in graph, f"Graph is missing {opportunity_id}")
            if opportunity_id in graph:
                node = graph.nodes[opportunity_id]
                v.require(node.get("name") == raw["name"], f"Graph opportunity name differs for {opportunity_id}")
                v.require((node.get("attributes") or {}).get("account_id") == raw["account_id"], f"Graph opportunity account differs for {opportunity_id}")

    known_records = {row["email_id"] for row in data["emails"]} | {row["meeting_id"] for row in data["meetings"]}
    collection = vector_store.init_collection()
    stored = collection.get(include=["metadatas"])
    for metadata in stored.get("metadatas") or []:
        metadata = metadata or {}
        record_id = metadata.get("source_record_id")
        account_id = metadata.get("account_id")
        opportunity_id = metadata.get("opportunity_id")
        v.require(record_id in known_records, f"Vector chunk references unknown record {record_id}")
        if account_id:
            v.require(account_id in refs["account_by_id"], f"Vector chunk {record_id} references unknown {account_id}")
        if opportunity_id:
            v.require(opportunity_id in refs["opportunity_by_id"], f"Vector chunk {record_id} references unknown {opportunity_id}")


def main() -> int:
    validation = Validation()
    data = load_raw()
    refs = validate_raw(data, validation)
    validate_processed(data, refs, validation)
    if validation.errors:
        print(f"FAILED: {len(validation.errors)} consistency error(s) across {validation.checks} checks:")
        for error in validation.errors:
            print(f"  - {error}")
        return 1
    print(f"OK: {validation.checks} raw and processed consistency checks passed.")
    print("Counts: " + ", ".join(f"{key}={len(data[key])}" for key in EXPECTED_COUNTS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
