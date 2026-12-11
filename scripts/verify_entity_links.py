"""Check that every email and meeting links to the right account and opportunity.

Run from the project root:
    python scripts/verify_entity_links.py            # rule-based only, no LLM calls
    python scripts/verify_entity_links.py --verbose  # also print every entity

Reads records with ingestion.loaders.load_all + cleaner.clean_all (the production
path), then runs extract_all -> resolve_entities -> build_entity_index -> link_all and asserts:
  1. every email and meeting gets an account;
  2. the account agrees with an independent check: the outside participants' email domains
     looked up in accounts.csv (skipped where participants span several accounts);
  3. EXPECTED below: the hand-checked cases from the seed story;
  4. every record with a figma.example participant links to OPP-001;
  5. the two unknown people resolve to their account by domain.
Exits 1 on any failure.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import settings  # noqa: E402
from src.ingestion.entity_extractor import _is_internal, extract_all  # noqa: E402
from schemas import RawRecord  # noqa: E402
from src.storage.entity_resolver import (  # noqa: E402
    build_entity_index, link_all, normalize_name, resolve_entities, resolve_relations,
)

RAW_DIR = Path(getattr(settings, "RAW_DIR", None) or ROOT / "data" / "raw")

# Hand-checked expectations: record_id -> (account_id, opportunity_id). Use "*" for "any opportunity".
EXPECTED = {
    "EM-0005": ("ACC-001", "OPP-001"),  # Naomi Pierce is linked by the Figma account domain
    "MT-0003": ("ACC-002", "*"),       # Raj Patel is linked by the Allied account domain
    "MT-0001": ("ACC-001", "OPP-001"),  # Figma Enterprise Q4 review
}
FIGMA_DOMAIN, FIGMA_OPPORTUNITY = "figma.example", "OPP-001"
EXPECTED_EXTERNAL = {
    "EXT:naomi.pierce@figma.example": "ACC-001",
    "EXT:raj.patel@alliedcorp.example": "ACC-002",
}


def load_records() -> list[RawRecord]:
    from src.ingestion.cleaner import clean_all
    from src.ingestion.loaders import load_all

    records = clean_all(load_all(RAW_DIR))
    print(f"Loaded and cleaned {len(records)} records with the production ingestion path")
    return records


def participants(rec: RawRecord) -> list[str]:
    m = rec.metadata or {}
    raw = [m.get("from")] + list(m.get("to") or []) + list(m.get("cc") or []) + list(m.get("attendees") or [])
    out = []
    for p in raw:
        e = p.get("email") if isinstance(p, dict) else p
        if e:
            out.append(str(e).strip().lower())
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    records = load_records()
    entities, relations = extract_all(records, use_llm=False)
    resolved = resolve_entities(entities)
    relations = resolve_relations(relations, resolved)
    index = build_entity_index(resolved)
    links = link_all(records, index)

    accounts_by_domain = {}
    for rec in records:
        if rec.source_type in ("crm_account", "accounts", "account") and rec.metadata.get("domain"):
            accounts_by_domain[rec.metadata["domain"].strip().lower()] = rec.metadata["account_id"]

    failures: list[str] = []
    seen: set[str] = set()
    print(f"\n{'record':<10} {'account':<9} {'opportunity':<8} outside participants")
    for rec in records:
        if rec.record_id not in links or rec.record_id in seen:
            continue
        seen.add(rec.record_id)
        acc, opportunity = links[rec.record_id]
        outside = [e for e in participants(rec) if not _is_internal(e)]
        print(f"{rec.record_id:<10} {acc or '-':<9} {opportunity or '-':<8} {', '.join(outside) or '(internal only)'}")

        if acc is None:
            failures.append(f"{rec.record_id}: no account")
        oracle = {accounts_by_domain.get(e.split('@')[-1]) for e in outside} - {None}
        if len(oracle) == 1 and acc not in oracle:
            failures.append(f"{rec.record_id}: account {acc}, domains say {oracle.pop()}")
        if any(e.endswith("@" + FIGMA_DOMAIN) for e in outside) and opportunity != FIGMA_OPPORTUNITY:
            failures.append(f"{rec.record_id}: Figma record linked to opportunity {opportunity}, expected {FIGMA_OPPORTUNITY}")

    for rid, (exp_acc, exp_opportunity) in EXPECTED.items():
        if rid not in links:
            failures.append(f"{rid}: expected record not found")
            continue
        acc, opportunity = links[rid]
        if acc != exp_acc or (exp_opportunity != "*" and opportunity != exp_opportunity):
            failures.append(f"{rid}: got ({acc}, {opportunity}), expected ({exp_acc}, {exp_opportunity})")

    by_id = {e.entity_id: e for e in resolved}
    print()
    for eid, exp_acc in EXPECTED_EXTERNAL.items():
        e = by_id.get(eid)
        got = e.attributes.get("account_id") if e else None
        how = e.attributes.get("matched_by") if e else None
        print(f"{eid:<32} -> {got} (by {how})")
        if got != exp_acc or how != "domain":
            failures.append(f"{eid}: resolved to {got} by {how}, expected {exp_acc} by domain")

    if normalize_name("Figma Inc.") != "figma" or normalize_name("Figma") != "figma":
        failures.append("normalize_name: 'Figma Inc.' and 'Figma' must both give 'figma'")

    if args.verbose:
        print("\nResolved entities:")
        for e in resolved:
            a = e.attributes
            extra = {k: a[k] for k in ("account_id", "matched_by", "merged_ids", "aliases") if a.get(k)}
            print(f"  {e.type:<8} {e.entity_id:<34} {e.name!s:<28} {extra}")
        print(f"\n{len(relations)} relations")

    print()
    if failures:
        print(f"FAILED ({len(failures)}):")
        for f in failures:
            print("  -", f)
        return 1
    print(f"OK: {len(links)} emails/meetings linked; all checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())