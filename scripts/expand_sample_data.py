"""Append a larger, internally consistent synthetic sales dataset.

The operation is additive and idempotent. Existing records are never edited or
removed. Run from the project root with `python scripts/expand_sample_data.py`.
"""
from __future__ import annotations

import csv
import json
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

TARGETS = {
    "accounts": 100,
    "contacts": 200,
    "opportunities": 50,
    "emails": 200,
    "meetings": 70,
    "users": 100,
}
START_COUNTS = {
    "accounts": 15,
    "contacts": 30,
    "opportunities": 30,
    "emails": 75,
    "meetings": 25,
    "users": 15,
}

ACCOUNT_NAMES = [
    "BrightPath Logistics", "Cedarline Foods", "Apex Cloudworks", "Silverpine Insurance",
    "Riverstone Retail", "Summit Bio Labs", "BlueRock Construction", "NovaWave Telecom",
    "GreenField Agri", "HarborPoint Bank", "ClearSky Airlines", "UrbanGrid Mobility",
    "IronPeak Manufacturing", "Lakeview Clinics", "Sunbeam Solar", "Quantum Education",
    "BlueOrbit Media", "MapleBridge Hotels", "Vertex Packaging", "CivicCore Software",
    "Atlas Cold Chain", "GoldenGrain Bakery", "NexaPath Systems", "Beacon Mutual",
    "UrbanNest Stores", "Helix Genomics", "Stonebridge Builders", "PulseRing Networks",
    "TerraHarvest Farms", "SafeHarbor Capital", "AeroNautical Services", "MetroWheel Transit",
    "PrecisionWorks Industrial", "WellSpring Hospitals", "HelioPower Resources", "LearnForward Institute",
    "SignalHouse Studios", "CoastalStay Resorts", "EcoPack Solutions", "PublicSquare Technologies",
    "Velocity Freightways", "FreshTable Provisions", "DataCanvas Labs", "TrustLine Assurance",
    "MarketSquare Retail", "Geneva Research Works", "BuildRight Infrastructure", "WavePoint Communications",
    "FarmFresh Analytics", "Anchor Savings Bank", "Runway Aviation Group", "CityLink Transport",
    "ForgeLine Industries", "CarePoint Health Network", "RadiantWind Energy", "BrightMind Academy",
    "StoryArc Entertainment", "TravelLight Hospitality", "PackSmart Industries", "GovConnect Services",
    "TransGlobal Shipping", "NutriBlend Foods", "CloudNine Software", "SecureSure Group",
    "ShopLocal Commerce", "BioNova Therapeutics", "Landmark Civil Works", "ConnectFiber Telecom",
    "AgriNova Cooperative", "FinTrust Services", "SkyBridge Airways", "MoveSmart Logistics",
    "SteelValley Manufacturing", "MediCare Alliance", "PowerUp Renewables", "EduSphere Learning",
    "Visionary Media Group", "GrandView Hotels", "GreenWrap Packaging", "CityWorks Platforms",
    "PacificCargo Lines", "FarmersMarket Foods", "AppLayer Technologies", "CoverageOne Insurance",
    "CinemaWave Productions",
]

SCENARIOS = [
    ("Logistics", "Route Intelligence", "reduce late deliveries and improve carrier ETAs", "TMS and telematics", "carrier onboarding and data latency"),
    ("Food and Beverage", "Demand Planning", "reduce spoilage and improve weekly forecast accuracy", "ERP and inventory", "seasonal demand and inconsistent SKU histories"),
    ("Software", "Customer Health Analytics", "reduce churn through earlier intervention", "product telemetry and billing", "identity stitching and incomplete usage events"),
    ("Insurance", "Claims Workflow Automation", "shorten claims cycle time without weakening controls", "claims platform and document store", "audit evidence and adjuster adoption"),
    ("Retail", "Store Performance Analytics", "improve replenishment and store labor planning", "POS and workforce management", "store-level data freshness and promotional spikes"),
    ("Biotechnology", "Research Operations Portal", "shorten experiment review and approval cycles", "LIMS and document management", "validation evidence and controlled vocabularies"),
    ("Construction", "Project Risk Intelligence", "reduce rework and protect project margins", "project management and ERP", "field adoption and role-based drawing access"),
    ("Telecommunications", "Network Service Assurance", "reduce repeat incidents and enterprise churn", "OSS, BSS, and service desk", "event volume and root-cause confidence"),
    ("Agriculture", "Crop Planning Analytics", "improve yield planning and input purchasing", "farm management and weather feeds", "seasonal timing and sparse field histories"),
    ("Banking", "Client Onboarding Automation", "reduce onboarding time while preserving KYC review", "core banking and KYC registry", "auditability and exception handling"),
    ("Aviation", "Maintenance Planning Portal", "reduce avoidable aircraft downtime", "MRO and parts inventory", "safety sign-off and maintenance-window constraints"),
    ("Transportation", "Fleet Utilization Analytics", "improve vehicle utilization and reduce empty miles", "telematics and dispatch", "driver privacy and uneven device coverage"),
    ("Manufacturing", "Plant Performance Intelligence", "improve OEE and reduce unplanned downtime", "MES, ERP, and machine historians", "OT security and production-change windows"),
    ("Healthcare", "Care Coordination Analytics", "reduce patient wait times and missed handoffs", "EHR and scheduling", "patient privacy and clinical validation"),
    ("Energy", "Asset Forecasting", "improve outage planning and generation forecasts", "SCADA and asset management", "data residency and critical-infrastructure access"),
    ("Education", "Student Success Workflow", "improve retention through earlier advisor outreach", "SIS and LMS", "student privacy and advisor workload"),
    ("Media and Entertainment", "Audience Revenue Insights", "improve subscriber retention and campaign yield", "CMS, subscriptions, and ad server", "content rights and fragmented audience identities"),
]

FIRST_CONTACT = [
    "Aisha", "Benjamin", "Chloe", "David", "Emma", "Felix", "Grace", "Henry", "Isla",
    "Jacob", "Karen", "Liam", "Mia", "Nathan", "Olivia", "Patrick", "Quinn", "Rachel",
    "Samuel", "Tara", "Umar", "Victoria", "William", "Xavier", "Yasmine", "Zachary",
    "Amelia", "Brian", "Clara", "Dominic", "Eva", "Francis", "Georgia", "Hugo",
]
LAST_CONTACT = ["Brooks", "Carter", "Diaz", "Evans", "Foster"]
FIRST_USER = [
    "Adrian", "Beatrice", "Caleb", "Daniel", "Elena", "Farah", "Gabriel", "Hannah",
    "Isaac", "Jasmine", "Kevin", "Lena", "Marcus", "Nora", "Owen", "Paula", "Quentin",
]
LAST_USER = ["Anderson", "Bennett", "Castillo", "Dawson", "Ellis"]
PRIMARY_TITLES = [
    "Chief Operating Officer", "VP Operations", "Chief Information Officer", "VP Engineering",
    "Chief Digital Officer", "VP Transformation", "Director of Operations",
]
SECONDARY_TITLES = [
    "Procurement Manager", "Security Lead", "Finance Director", "IT Director",
    "Legal Counsel", "Data Protection Officer", "Enterprise Architect",
]
OPEN_STAGES = [
    "Prospecting", "Qualification", "Proposal", "Negotiation", "Closed Won",
    "Prospecting", "Qualification", "Proposal", "Negotiation", "Closed Lost",
    "Qualification", "Proposal", "Negotiation", "Closed Won", "Prospecting",
    "Qualification", "Proposal", "Negotiation", "Closed Lost", "Proposal",
]
STAGE_PATH = ["Prospecting", "Qualification", "Proposal", "Negotiation"]


def read_csv(name: str) -> list[dict[str, str]]:
    with (RAW / "crm" / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def append_csv(name: str, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    path = RAW / "crm" / name
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writerows(rows)


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def person(name: str, domain: str) -> dict[str, str]:
    local = name.lower().replace(" ", ".")
    return {"name": name, "email": f"{local}@{domain}"}


def iso_day(value: date) -> str:
    return value.isoformat()


def iso_time(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def build_records():
    accounts = []
    contacts = []
    users = []
    opportunities = []
    histories = []
    emails = []
    meetings = []

    contact_names = [f"{first} {last}" for last in LAST_CONTACT for first in FIRST_CONTACT]
    user_names = [f"{first} {last}" for last in LAST_USER for first in FIRST_USER]
    history_number = 71

    for offset, company in enumerate(ACCOUNT_NAMES):
        index = offset + 16
        account_id = f"ACC-{index:03d}"
        domain = f"{slug(company)}.example"
        industry, solution, outcome, system, concern = SCENARIOS[offset % len(SCENARIOS)]
        full_user_name = user_names[offset]
        first_name, last_name = full_user_name.split(" ", 1)
        user_id = f"{first_name.lower()}{last_name[0].lower()}"
        created = date(2026, 1, 5) + timedelta(days=(offset * 7) % 180)

        if offset % 17 == 0:
            scope_size, role = 6, "manager"
        elif offset % 11 == 0:
            scope_size, role = 3, "manager"
        elif offset % 7 == 0:
            scope_size, role = 2, "rep"
        else:
            scope_size, role = 1, "rep"
        allowed = [f"ACC-{16 + ((offset + step) % len(ACCOUNT_NAMES)):03d}" for step in range(scope_size)]
        users.append({
            "user_id": user_id,
            "name": full_user_name,
            "email": person(full_user_name, "yourco.example")["email"],
            "role": role,
            "allowed_account_ids": allowed,
        })
        accounts.append({
            "account_id": account_id,
            "name": company,
            "domain": domain,
            "industry": industry,
            "owner_user_id": user_id,
            "created_date": iso_day(created),
        })

        primary_name = contact_names[offset * 2]
        secondary_name = contact_names[offset * 2 + 1]
        primary = person(primary_name, domain)
        secondary = person(secondary_name, domain)
        primary_id = f"CON-{31 + offset * 2:03d}"
        secondary_id = f"CON-{32 + offset * 2:03d}"
        contacts.extend([
            {
                "contact_id": primary_id,
                "account_id": account_id,
                "full_name": primary_name,
                "email": primary["email"],
                "title": PRIMARY_TITLES[offset % len(PRIMARY_TITLES)],
                "phone": f"+1-202-555-{200 + offset * 2:04d}",
                "is_primary": "true",
            },
            {
                "contact_id": secondary_id,
                "account_id": account_id,
                "full_name": secondary_name,
                "email": secondary["email"],
                "title": SECONDARY_TITLES[offset % len(SECONDARY_TITLES)],
                "phone": f"+1-202-555-{201 + offset * 2:04d}",
                "is_primary": "false",
            },
        ])

        owner = person(full_user_name, "yourco.example")
        thread_id = f"TH-N{index:03d}"
        opportunity_name = f"{company} {solution}"
        base_sent = datetime(2026, 2, 1, 14, 0, tzinfo=timezone.utc) + timedelta(days=(offset * 9) % 250)
        discovery_body = (
            f"Hi {primary_name},\n\n"
            f"Thanks for walking us through how {company} wants to {outcome}. "
            f"Your current process depends on {system}, and the team described {concern} as the main delivery risk.\n\n"
            f"We suggest a bounded evaluation of {solution} with one business owner, one measurable baseline, and no production changes during the proof of value. "
            f"Would you be available next week to confirm the success measure and evaluation group?\n\n"
            f"Best,\n{full_user_name}"
        )
        emails.append({
            "email_id": f"EM-{76 + offset:04d}",
            "thread_id": thread_id,
            "subject": f"{company} {solution} - discovery notes",
            "from": owner,
            "to": [primary],
            "cc": [secondary],
            "sent_at": iso_time(base_sent),
            "body": discovery_body,
        })

        if offset >= 20:
            continue

        opp_index = offset + 31
        opportunity_id = f"OPP-{opp_index:03d}"
        stage = OPEN_STAGES[offset]
        amount = (45 + ((offset * 47) % 650)) * 1000
        currency = "EUR" if offset % 9 == 4 else "GBP" if offset % 11 == 7 else "USD"
        close = created + timedelta(days=65 if stage.startswith("Closed") else 210)
        last_modified = close if stage.startswith("Closed") else created + timedelta(days=42)
        loss_reason = concern if stage == "Closed Lost" else ""
        opportunities.append({
            "opportunity_id": opportunity_id,
            "account_id": account_id,
            "primary_contact_id": primary_id,
            "name": opportunity_name,
            "amount": amount,
            "currency": currency,
            "stage": stage,
            "created_date": iso_day(created),
            "close_date": iso_day(close),
            "last_modified": iso_time(datetime.combine(last_modified, datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=16)),
            "owner_user_id": user_id,
            "loss_reason": loss_reason,
        })

        transitions = STAGE_PATH[:] if stage.startswith("Closed") else STAGE_PATH[: STAGE_PATH.index(stage) + 1]
        previous = ""
        for step, new_stage in enumerate([*transitions, stage] if stage.startswith("Closed") else transitions):
            changed = created + timedelta(days=step * 12)
            if stage.startswith("Closed") and step == len(transitions):
                changed = close
            histories.append({
                "history_id": f"H-{history_number:03d}",
                "opportunity_id": opportunity_id,
                "field": "stage",
                "old_value": previous,
                "new_value": new_stage,
                "changed_at": iso_time(datetime.combine(changed, datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=15)),
            })
            history_number += 1
            previous = new_stage
        histories.append({
            "history_id": f"H-{history_number:03d}",
            "opportunity_id": opportunity_id,
            "field": "amount",
            "old_value": int(amount * 0.9),
            "new_value": amount,
            "changed_at": iso_time(datetime.combine(created + timedelta(days=18), datetime.min.time(), tzinfo=timezone.utc) + timedelta(hours=11)),
        })
        history_number += 1

        reply_body = (
            f"Hi {full_user_name},\n\n"
            f"The proposed outcome matters to us: we need to {outcome}, not simply add another dashboard. "
            f"Our current baseline is reviewed monthly, and we want the pilot to show a measurable improvement within eight weeks.\n\n"
            f"Two constraints need to be addressed before procurement: {concern}, and a clear owner on our side for {system} access. "
            f"Please include the responsibilities, timeline, and a price close to {amount:,} {currency} in the next revision.\n\n"
            f"Regards,\n{primary_name}"
        )
        emails.append({
            "email_id": f"EM-{161 + offset * 2:04d}",
            "thread_id": thread_id,
            "subject": f"Re: {company} {solution} - evaluation criteria",
            "from": primary,
            "to": [owner],
            "cc": [secondary],
            "sent_at": iso_time(base_sent + timedelta(days=4)),
            "body": reply_body,
        })

        if stage == "Closed Won":
            final_subject = f"{opportunity_name} - approval and onboarding"
            final_body = (
                f"Hi {full_user_name},\n\n"
                f"Procurement has approved {opportunity_name} at {amount:,} {currency}. "
                f"The sponsor group accepted the phased rollout because it addresses {outcome} while limiting the initial change to one team.\n\n"
                f"Please send the onboarding plan with named owners for {system}, a weekly adoption checkpoint, and the agreed success baseline. "
                f"We are ready to begin on {iso_day(close)}.\n\n"
                f"Best,\n{primary_name}"
            )
            sender = primary
        elif stage == "Closed Lost":
            final_subject = f"{opportunity_name} - decision not to proceed"
            final_body = (
                f"Hi {full_user_name},\n\n"
                f"We have decided not to proceed with {opportunity_name} in this cycle. "
                f"The team sees potential in the outcome, but {concern} prevented us from approving a dependable rollout within the available window.\n\n"
                f"Please keep the evaluation notes. If we can revisit with a smaller scope and clearer ownership next quarter, we would be open to another discussion.\n\n"
                f"Regards,\n{primary_name}"
            )
            sender = primary
        else:
            final_subject = f"{opportunity_name} - revised rollout and commercials"
            final_body = (
                f"Hi {primary_name},\n\n"
                f"Attached is the revised plan for {opportunity_name} at {amount:,} {currency}. "
                f"Phase one focuses on {outcome} with a limited user group and read-only access to {system}.\n\n"
                f"To address {concern}, we have included named delivery owners, a rollback point, and a weekly evidence review. "
                f"If the group meets the success threshold, phase two can expand coverage without renegotiating the core scope.\n\n"
                f"Best,\n{full_user_name}"
            )
            sender = owner
        emails.append({
            "email_id": f"EM-{162 + offset * 2:04d}",
            "thread_id": thread_id,
            "subject": final_subject,
            "from": sender,
            "to": [owner if sender == primary else primary],
            "cc": [secondary],
            "sent_at": iso_time(base_sent + timedelta(days=9)),
            "body": final_body,
        })

    # One discovery email for every account (85), plus two additional emails for
    # each of the 20 opportunity accounts: 85 + 40 = 125 new emails.
    # Meetings cover all 20 opportunity accounts and the next 25 discovery accounts.
    for offset in range(45):
        account = accounts[offset]
        company = account["name"]
        domain = account["domain"]
        industry, solution, outcome, system, concern = SCENARIOS[offset % len(SCENARIOS)]
        user = users[offset]
        owner = person(user["name"], "yourco.example")
        primary_name = contact_names[offset * 2]
        secondary_name = contact_names[offset * 2 + 1]
        primary = person(primary_name, domain)
        secondary = person(secondary_name, domain)
        opportunity_name = f"{company} {solution}"
        start = datetime(2026, 3, 3, 15, 0, tzinfo=timezone.utc) + timedelta(days=(offset * 8) % 230)
        amount = (45 + ((offset * 47) % 650)) * 1000 if offset < 20 else None
        currency = "EUR" if offset % 9 == 4 else "GBP" if offset % 11 == 7 else "USD"
        stage = OPEN_STAGES[offset] if offset < 20 else "Discovery"
        commercial = f"The proposed investment is {amount:,} {currency}, subject to the agreed scope." if amount else "Commercials will wait until the evaluation scope is clear."
        closing = (
            f"The group agreed to proceed with a bounded onboarding plan for {opportunity_name}."
            if stage == "Closed Won"
            else f"The group paused {opportunity_name} because {concern} could not be resolved in this buying window."
            if stage == "Closed Lost"
            else f"The group agreed to document a bounded evaluation for {opportunity_name} with owners and a measurable checkpoint."
        )
        summary = (
            f"The meeting examined how {company} could {outcome} using {solution}. "
            f"{primary_name} required a measurable business result, while {secondary_name} raised {concern} and the implications for {system}. "
            f"{commercial} {closing}"
        )
        turns = [
            (owner["name"], 5, f"Let's confirm the operational problem, the evidence needed for a decision, and the smallest useful scope for {opportunity_name}."),
            (primary_name, 32, f"Our goal is to {outcome}. A pilot only makes sense if frontline teams can see that result without duplicating their work in {system}."),
            (secondary_name, 78, f"The main review issue is {concern}. We need clear access boundaries, named approvers, and a rollback path before procurement can support this."),
            (owner["name"], 126, "We can start read-only with one team, baseline the current process, and hold a weekly checkpoint with both business and technical owners."),
            (primary_name, 181, f"That is workable. Keep the first phase narrow and make the success measure visible to the sponsor group. {commercial}"),
            (secondary_name, 238, f"Document who supplies each {system} field and how exceptions are handled. We do not want unresolved data issues presented as reliable recommendations."),
            (owner["name"], 294, closing + " We will circulate the owners, dates, and decision criteria before the next checkpoint."),
        ]
        meetings.append({
            "meeting_id": f"MT-{26 + offset:04d}",
            "title": f"{company} - {solution} evaluation",
            "start_time": iso_time(start),
            "end_time": iso_time(start + timedelta(minutes=45)),
            "source_tool": "teams" if offset % 2 == 0 else "zoom",
            "attendees": [owner, primary, secondary],
            "summary": summary,
            "transcript": [
                {"speaker": speaker, "start_sec": seconds, "text": text}
                for speaker, seconds, text in turns
            ],
        })

    return accounts, contacts, opportunities, histories, emails, meetings, users


def current_counts() -> dict[str, int]:
    return {
        "accounts": len(read_csv("accounts.csv")),
        "contacts": len(read_csv("contacts.csv")),
        "opportunities": len(read_csv("opportunities.csv")),
        "emails": sum(1 for line in (RAW / "emails" / "emails.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()),
        "meetings": len(list((RAW / "meetings").glob("*.json"))),
        "users": len(json.loads((RAW / "users.json").read_text(encoding="utf-8"))["users"]),
    }


def main() -> None:
    counts = current_counts()
    if counts == TARGETS:
        print("Expanded dataset already present; no files changed.")
        return
    if counts != START_COUNTS:
        raise RuntimeError(f"Expected original counts {START_COUNTS}, found {counts}; refusing to modify data.")

    accounts, contacts, opportunities, histories, emails, meetings, users = build_records()
    assert len(accounts) == 85
    assert len(contacts) == 170
    assert len(opportunities) == 20
    assert len(emails) == 125
    assert len(meetings) == 45
    assert len(users) == 85

    append_csv("accounts.csv", accounts)
    append_csv("contacts.csv", contacts)
    append_csv("opportunities.csv", opportunities)
    append_csv("opportunity_history.csv", histories)

    with (RAW / "emails" / "emails.jsonl").open("a", encoding="utf-8") as stream:
        for record in emails:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    for record in meetings:
        path = RAW / "meetings" / f"{record['meeting_id']}.json"
        with path.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2)
            stream.write("\n")

    users_path = RAW / "users.json"
    document = json.loads(users_path.read_text(encoding="utf-8"))
    document["users"].extend(users)
    users_path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    final = current_counts()
    if final != TARGETS:
        raise RuntimeError(f"Expansion validation failed: expected {TARGETS}, found {final}")
    print(f"Dataset expanded successfully: {final}")


if __name__ == "__main__":
    main()
