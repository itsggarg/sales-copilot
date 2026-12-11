"""
main.py - command line entry point.

    python main.py refresh [--full]
    python main.py query "<question>" --user alice [--debug]
    python main.py chat --user alice [--debug]
    python main.py wipe-chat-history [--yes]
    python main.py status
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Ensure the console can emit Unicode. Windows terminals default to cp1252,
# which cannot encode characters such as narrow no-break space (\u202f) that
# model-generated answers may contain.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import settings
from config import assert_config_valid
from src.ingestion import change_detector
from src.inference.conversation_summarizer import summarize_recent_conversation
from src.pipelines import query_pipeline, refresh_pipeline
from src.query import input_guardrails
from src.query.intent_router import query_references_conversation
from schemas import AnswerResult
from src.storage import sql_store
from src.web.chat_store import ChatStore
from src.utils.logger import get_logger

log = get_logger("main")


# ----------------------------------------------------------------- printing
def print_answer(result: AnswerResult, debug: bool = False) -> None:
    print("\n" + "=" * 70)
    print(result.answer)
    print("=" * 70)
    if debug and result.sources:
        print("\nSources:")
        for s in result.sources:
            print(f"  [{s.get('id')}] {s.get('label')}  ({s.get('source_file')})")
    if debug and result.guardrail_flags:
        print("\nGuardrail flags:")
        for f in result.guardrail_flags:
            print(f"  - {f}")
    if debug and result.debug:
        print("\n--- DEBUG ---")
        for key, value in result.debug.items():
            print(f"\n[{key}]\n{value}")
    print()


def print_refresh_summary(summary) -> None:
    print("\nRefresh complete")
    print(f"  files added:    {len(summary.files_added)}")
    print(f"  files modified: {len(summary.files_modified)}")
    print(f"  files deleted:  {len(summary.files_deleted)}")
    print(f"  records:        {summary.n_records}")
    print(f"  chunks:         {summary.n_chunks}")
    print(f"  entities:       {summary.n_entities}")
    print(f"  duration:       {summary.duration_sec:.1f}s\n")
    if summary.warnings:
        print("Warnings:")
        for warning in summary.warnings:
            print(f"  - {warning}")
        print()


# ----------------------------------------------------------------- commands
def cmd_refresh(args: argparse.Namespace) -> int:
    summary = refresh_pipeline.refresh(full=args.full)
    print_refresh_summary(summary)
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    if not query_pipeline.ensure_store_ready():
        print("The store is empty. Run:  python main.py refresh")
        return 1
    result = query_pipeline.answer_query(args.question, args.user, debug=args.debug)
    print_answer(result, debug=args.debug)
    return 0


def _select_chat_user() -> str | None:
    user_ids = input_guardrails.list_users()
    if not user_ids:
        print("No users are configured in data/raw/users.json.")
        return None

    print("\nSelect a user to start chatting:")
    for index, user_id in enumerate(user_ids, start=1):
        user = input_guardrails.load_user(user_id)
        print(f"  {index}. {user.name} ({user.user_id})")
    print("  q. Exit")

    while True:
        try:
            choice = input("Select user (number or user ID): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if choice.lower() in {"q", "quit", "exit"}:
            return None
        if choice.isdigit() and 1 <= int(choice) <= len(user_ids):
            return user_ids[int(choice) - 1]
        selected = next((user_id for user_id in user_ids if user_id.lower() == choice.lower()), None)
        if selected:
            return selected
        print("Choose a listed number or user ID, or enter q to exit.")


def _chat_as_user(user_id: str, debug: bool) -> str:
    user = input_guardrails.load_user(user_id)
    print(
        f"\nChatting as {user.name} ({user.user_id}). "
        "Type :exit to end this chat and select a user, :quit to exit, or :debug to toggle diagnostics."
    )
    chat_store = ChatStore(Path(settings.CHAT_DB_PATH))
    conversations = chat_store.list_conversations(user_id)
    conversation = conversations[0] if conversations else chat_store.create_conversation(user_id)
    conversation_id = conversation["conversation_id"]
    current_debug = debug

    while True:
        try:
            question = input(f"\n{user.user_id} (:exit to switch users)> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return "quit"
        if not question:
            continue
        command = question.lower()
        if command in {":exit", "/exit", "exit"}:
            print(f"Chat ended for {user.user_id}.")
            return "select"
        if command in {":quit", "/quit", "quit"}:
            return "quit"
        if command == ":debug":
            current_debug = not current_debug
            print(f"debug = {current_debug}")
            continue
        if command in {":switch", ":user"} or command.startswith(":switch ") or command.startswith(":user "):
            print("End this chat with :exit before selecting another user.")
            continue
        if command == ":help":
            print(":exit selects a user after ending this chat; :quit exits; :debug toggles diagnostics.")
            continue
        turns = chat_store.recent_turns(
            user_id,
            conversation_id,
            int(getattr(settings, "CHAT_SUMMARY_TURNS", 5)),
        )
        summary = ""
        if turns and query_references_conversation(question):
            try:
                summary = summarize_recent_conversation(turns)
            except Exception as exc:
                log.warning("Conversation summary skipped (%s): %s", type(exc).__name__, exc)
        result = query_pipeline.answer_query(
            question,
            user_id,
            debug=current_debug,
            conversation_summary=summary,
        )
        print_answer(result, debug=current_debug)
        stored_question = input_guardrails.check_pii(question).sanitized_text
        chat_store.append_message(user_id, conversation_id, "user", stored_question)
        chat_store.append_message(user_id, conversation_id, "assistant", result.answer)


def cmd_chat(args: argparse.Namespace) -> int:
    if not query_pipeline.ensure_store_ready():
        print("The store is empty. Run:  python main.py refresh")
        return 1

    user_id = args.user
    if user_id:
        try:
            input_guardrails.load_user(user_id)
        except (KeyError, ValueError, FileNotFoundError) as exc:
            print(str(exc))
            return 1

    while True:
        if not user_id:
            user_id = _select_chat_user()
            if not user_id:
                return 0
        action = _chat_as_user(user_id, args.debug)
        if action == "quit":
            return 0
        user_id = None


def cmd_status(args: argparse.Namespace) -> int:
    manifest = change_detector.load_manifest()
    changes = change_detector.detect_changes(settings.RAW_DIR)
    print(f"\nRaw data dir:   {settings.RAW_DIR}")
    print(f"Last refresh:   {manifest.get('last_refresh', 'never')}")
    print(f"Tracked files:  {len(manifest.get('files', {}))}")
    print(f"Store ready:    {query_pipeline.ensure_store_ready()}")
    print("Pending changes:")
    print(f"  new:      {changes.new}")
    print(f"  modified: {changes.modified}")
    print(f"  deleted:  {changes.deleted}")
    if not (changes.new or changes.modified or changes.deleted):
        print("  (none - store is up to date)")
    print("Known users:    " + ", ".join(input_guardrails.list_users()) + "\n")
    return 0


def cmd_wipe_chat_history(args: argparse.Namespace) -> int:
    if not args.yes:
        try:
            answer = input(
                "Delete all saved CLI and web conversations and messages for every user? "
                "Sales data, indexes, and credentials will be preserved. [y/N]: "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nNo confirmation received; chat history was not deleted.")
            return 1
        if answer not in {"y", "yes"}:
            print("Cancelled; chat history was not deleted.")
            return 0

    counts = ChatStore(Path(settings.CHAT_DB_PATH)).clear_all_conversations()
    print(
        "Chat history cleared: "
        f"{counts['conversations']} conversations and {counts['messages']} messages deleted. "
        "Sales data, indexes, and credentials were preserved."
    )
    return 0


def _memory_user_scope(user_id: str) -> tuple[str, list[str]]:
    user = input_guardrails.load_user(user_id)
    return user.user_id, list(user.allowed_account_ids or [])


def cmd_memory_conflicts(args: argparse.Namespace) -> int:
    user_id, account_ids = _memory_user_scope(args.user)
    conflicts = sql_store.get_memory_conflicts(account_ids)
    if not conflicts:
        print("No unresolved memory conflicts in this user's account scope.")
        return 0

    for conflict in conflicts:
        print(
            f"\n{conflict['memory_key']} | {conflict['insight_type']} | "
            f"{conflict['subject']} — {conflict['predicate']}"
        )
        for candidate in conflict["candidates"]:
            print(
                f"  entry={candidate['entry_id']} value={candidate['value']!r} "
                f"source={candidate['source_file']} record={candidate['source_record_id']} "
                f"evidence={candidate['evidence']!r}"
            )
    print("\nResolve a choice with: python main.py memory resolve --user "
          f"{user_id} --key <memory_key> --entry <entry_id>")
    return 0


def cmd_memory_history(args: argparse.Namespace) -> int:
    _user_id, account_ids = _memory_user_scope(args.user)
    history = sql_store.get_memory_history(args.key, account_ids)
    if not history:
        print("No memory history found in this user's account scope.")
        return 0
    for row in history:
        print(
            f"version={row['version']} status={row['status']} "
            f"value={row['value']!r} source={row['source_file']} "
            f"record={row['source_record_id']} extracted={row['extracted_at']}"
        )
    return 0


def cmd_memory_list(args: argparse.Namespace) -> int:
    user_id, account_ids = _memory_user_scope(args.user)
    entries = sql_store.list_memory_entries(account_ids, limit=args.limit)
    if not entries:
        print("No current memory entries in this user's account scope.")
        return 0
    for row in entries:
        print(
            f"key={row['memory_key']} type={row['insight_type']} "
            f"claim={row['subject']} — {row['predicate']}: {row['value']} "
            f"source={row['source_file']} record={row['source_record_id']}"
        )
    print(f"\nListed {len(entries)} current memory entries for {user_id}.")
    return 0


def cmd_memory_resolve(args: argparse.Namespace) -> int:
    user_id, account_ids = _memory_user_scope(args.user)
    sql_store.resolve_memory_conflict(
        memory_key=args.key,
        selected_entry_id=args.entry,
        allowed_account_ids=account_ids,
        resolved_by=user_id,
        note=args.note or "",
    )
    refresh_pipeline.rebuild_graph()
    print("Memory conflict resolved and the knowledge graph has been updated.")
    return 0


# ----------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sales_copilot", description="Sales context retrieval prototype")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("refresh", help="Ingest new/changed/deleted raw data files")
    r.add_argument("--full", action="store_true", help="Wipe all stores and rebuild from scratch")
    r.set_defaults(func=cmd_refresh)

    q = sub.add_parser("query", help="Ask a single question")
    q.add_argument("question")
    q.add_argument("--user", default="alice", help="user_id from data/raw/users.json")
    q.add_argument("--debug", action="store_true", help="Show plan, context and prompt")
    q.set_defaults(func=cmd_query)

    c = sub.add_parser("chat", help="Start a user-selected conversation")
    c.add_argument("--user", help="Start directly as a user_id from data/raw/users.json")
    c.add_argument("--debug", action="store_true")
    c.set_defaults(func=cmd_chat)

    s = sub.add_parser("status", help="Show pending data changes and store state")
    s.set_defaults(func=cmd_status)

    w = sub.add_parser(
        "wipe-chat-history",
        help="Delete saved CLI and web chat conversations and messages for all users",
    )
    w.add_argument("--yes", action="store_true", help="Skip the confirmation prompt")
    w.set_defaults(func=cmd_wipe_chat_history)

    m = sub.add_parser("memory", help="Review versioned memory and resolve conflicts")
    memory_commands = m.add_subparsers(dest="memory_command", required=True)
    conflicts = memory_commands.add_parser("conflicts", help="List unresolved claims in a user's scope")
    conflicts.add_argument("--user", required=True, help="User whose account scope applies")
    conflicts.set_defaults(func=cmd_memory_conflicts)
    memory_list = memory_commands.add_parser("list", help="List current memory claims and keys")
    memory_list.add_argument("--user", required=True, help="User whose account scope applies")
    memory_list.add_argument("--limit", type=int, default=100, help="Maximum entries to show")
    memory_list.set_defaults(func=cmd_memory_list)
    history = memory_commands.add_parser("history", help="Show version history for a memory key")
    history.add_argument("--user", required=True, help="User whose account scope applies")
    history.add_argument("--key", required=True, help="Memory key printed by conflicts")
    history.set_defaults(func=cmd_memory_history)
    resolve = memory_commands.add_parser("resolve", help="Select the supported claim for a conflict")
    resolve.add_argument("--user", required=True, help="User whose account scope applies")
    resolve.add_argument("--key", required=True, help="Memory key printed by conflicts")
    resolve.add_argument("--entry", required=True, help="Candidate entry ID printed by conflicts")
    resolve.add_argument("--note", default="", help="Optional explanation for the decision")
    resolve.set_defaults(func=cmd_memory_resolve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    start = time.time()
    try:
        assert_config_valid()
    except RuntimeError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1
    try:
        code = args.func(args)
    except KeyboardInterrupt:
        return 130
    log.debug("command '%s' finished in %.1fs", args.command, time.time() - start)
    return code


if __name__ == "__main__":
    sys.exit(main())
