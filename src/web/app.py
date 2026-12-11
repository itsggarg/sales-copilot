"""Flask routes for authenticated, persistent, user-isolated chat sessions."""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
from pathlib import Path
import secrets

from flask import Flask, abort, flash, g, jsonify, redirect, render_template, request, session, url_for
from markdown_it import MarkdownIt
from markupsafe import Markup

import settings
from src.inference.conversation_summarizer import summarize_recent_conversation
from src.pipelines import query_pipeline
from src.query.input_guardrails import check_pii, load_user
from src.query.intent_router import query_references_conversation
from src.storage import knowledge_graph
from src.web.auth import ensure_credentials, verify_credentials
from src.web.chat_store import ChatStore

logger = logging.getLogger(__name__)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_MARKDOWN = MarkdownIt(
    "default",
    {"breaks": True, "html": False, "linkify": False},
).disable("image")


def _render_markdown(content: str) -> Markup:
    return Markup(_MARKDOWN.render(content))


def _secret_key(store_dir: Path) -> str:
    configured = settings.FLASK_SECRET_KEY
    if configured:
        return configured
    key_path = store_dir / "web_session_secret"
    store_dir.mkdir(parents=True, exist_ok=True)
    if key_path.exists():
        key = key_path.read_text(encoding="utf-8").strip()
        if key:
            return key
        raise RuntimeError(f"Web session secret is empty: {key_path}")
    key = secrets.token_urlsafe(48)
    try:
        with key_path.open("x", encoding="utf-8") as stream:
            stream.write(key + "\n")
    except FileExistsError:
        key = key_path.read_text(encoding="utf-8").strip()
        if not key:
            raise RuntimeError(f"Web session secret is empty: {key_path}")
    return key


def create_app(test_config: dict | None = None) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(_PROJECT_ROOT / "templates"),
        static_folder=str(_PROJECT_ROOT / "static"),
    )
    store_dir = Path(settings.STORE_DIR)
    test_secret = (test_config or {}).get("SECRET_KEY")
    app.config.from_mapping(
        SECRET_KEY=test_secret or settings.FLASK_SECRET_KEY or _secret_key(store_dir),
        CHAT_DB_PATH=str(settings.CHAT_DB_PATH),
        CREDENTIALS_PATH=str(store_dir / "web_credentials.json"),
        USERS_PATH=str(settings.USERS_PATH),
        MAX_CONTENT_LENGTH=settings.MAX_HTTP_CONTENT_BYTES,
        MAX_CHAT_MESSAGE_CHARS=settings.MAX_CHAT_MESSAGE_CHARS,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=settings.FLASK_COOKIE_SECURE,
        WEB_BOOTSTRAP_PASSWORD=settings.WEB_BOOTSTRAP_PASSWORD,
    )
    if test_config:
        app.config.update(test_config)

    app.jinja_env.filters["markdown"] = _render_markdown

    chat_store = ChatStore(Path(app.config["CHAT_DB_PATH"]))
    generated_passwords = ensure_credentials(
        Path(app.config["USERS_PATH"]),
        Path(app.config["CREDENTIALS_PATH"]),
        bootstrap_password=app.config.get("WEB_BOOTSTRAP_PASSWORD"),
    )
    for user_id, password in generated_passwords.items():
        logger.warning("Generated local web password for %s: %s", user_id, password)
    app.extensions["chat_store"] = chat_store

    @app.before_request
    def enforce_csrf_and_authentication():
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            expected = session.get("_csrf_token", "")
            supplied = request.form.get("csrf_token", "") or request.headers.get("X-CSRF-Token", "")
            if not expected or not supplied or not hmac.compare_digest(expected, supplied):
                abort(400, description="Invalid or missing CSRF token.")

        if request.endpoint in {"login", "static"}:
            return None

        user_id = session.get("user_id")
        if not user_id:
            if request.endpoint == "knowledge_graph_data":
                return jsonify(error="Authentication required.", login_url=url_for("login")), 401
            return redirect(url_for("login"))
        try:
            g.current_user = load_user(user_id)
        except (KeyError, ValueError, FileNotFoundError):
            session.clear()
            if request.endpoint == "knowledge_graph_data":
                return jsonify(error="Authentication required.", login_url=url_for("login")), 401
            return redirect(url_for("login"))
        return None

    def csrf_token() -> str:
        token = session.get("_csrf_token")
        if not token:
            token = secrets.token_urlsafe(32)
            session["_csrf_token"] = token
        return token

    app.jinja_env.globals["csrf_token"] = csrf_token

    def current_conversation():
        conversation_id = session.get("conversation_id")
        conversation = None
        if conversation_id:
            conversation = chat_store.get_conversation(g.current_user.user_id, conversation_id)
        if conversation is None:
            conversation = chat_store.create_conversation(g.current_user.user_id)
            session["conversation_id"] = conversation["conversation_id"]
        return conversation

    def render_chat():
        conversation = current_conversation()
        conversations = chat_store.list_conversations(g.current_user.user_id)
        messages = chat_store.list_messages(
            g.current_user.user_id,
            conversation["conversation_id"],
            limit=int(getattr(settings, "CHAT_PAGE_MESSAGE_LIMIT", 200)),
        )
        return render_template(
            "chat.html",
            user=g.current_user,
            conversation=conversation,
            conversations=conversations,
            messages=messages,
        )

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if session.get("user_id"):
            return redirect(url_for("index"))
        error = ""
        if request.method == "POST":
            user_id = request.form.get("user_id", "").strip().lower()
            password = request.form.get("password", "")
            if user_id and verify_credentials(user_id, password, Path(app.config["CREDENTIALS_PATH"])):
                try:
                    user = load_user(user_id)
                except (KeyError, ValueError, FileNotFoundError):
                    user = None
                if user is not None:
                    session.clear()
                    session["user_id"] = user.user_id
                    session["_csrf_token"] = secrets.token_urlsafe(32)
                    conversation = chat_store.create_conversation(user.user_id)
                    session["conversation_id"] = conversation["conversation_id"]
                    return redirect(url_for("index"))
            error = "Invalid user ID or password."
        return render_template("login.html", error=error)

    @app.get("/")
    def index():
        return render_chat()

    @app.get("/chats/<conversation_id>")
    def open_chat(conversation_id: str):
        conversation = chat_store.get_conversation(g.current_user.user_id, conversation_id)
        if conversation is None:
            abort(404)
        session["conversation_id"] = conversation_id
        return redirect(url_for("index"))

    @app.post("/chats/new")
    def new_chat():
        conversation = chat_store.create_conversation(g.current_user.user_id)
        session["conversation_id"] = conversation["conversation_id"]
        return redirect(url_for("index"))

    @app.get("/api/knowledge-graph")
    def knowledge_graph_data():
        account_scope = list(g.current_user.allowed_account_ids or [])
        payload = knowledge_graph.get_visualization(account_scope)
        payload["account_count"] = sum(node["type"] == "account" for node in payload["nodes"])
        payload["version"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        ).hexdigest()
        response = jsonify(payload)
        response.set_etag(f"{g.current_user.user_id}:{payload['version']}")
        response.cache_control.private = True
        response.cache_control.no_cache = True
        response.vary.add("Cookie")
        return response.make_conditional(request)

    @app.post("/chat")
    def send_message():
        message = request.form.get("message", "").strip()
        if not message:
            if request.accept_mimetypes.best == "application/json":
                return jsonify(error="Enter a message before sending."), 400
            flash("Enter a message before sending.", "error")
            return redirect(url_for("index"))
        if len(message) > settings.MAX_CHAT_MESSAGE_CHARS:
            if request.accept_mimetypes.best == "application/json":
                return jsonify(
                    error=f"Messages must be {settings.MAX_CHAT_MESSAGE_CHARS:,} characters or fewer."
                ), 400
            flash(
                f"Messages must be {settings.MAX_CHAT_MESSAGE_CHARS:,} characters or fewer.",
                "error",
            )
            return redirect(url_for("index"))

        # Store and process only the masked form; older history is masked again
        # by the summarizer before any provider call.
        message = check_pii(message).sanitized_text
        conversation = current_conversation()
        conversation_id = conversation["conversation_id"]
        user_id = g.current_user.user_id
        recent_turns = chat_store.recent_turns(
            user_id,
            conversation_id,
            int(getattr(settings, "CHAT_SUMMARY_TURNS", 5)),
        )
        chat_store.append_message(user_id, conversation_id, "user", message)

        summary = ""
        if query_references_conversation(message):
            try:
                summary = summarize_recent_conversation(recent_turns)
            except Exception:
                logger.exception("Conversation summary failed; continuing without it")
        try:
            result = query_pipeline.answer_query(
                message,
                user_id,
                conversation_summary=summary,
            )
            response_text = result.answer
            structured_response = result.structured_response
        except Exception:
            logger.exception("Web chat request failed for user %s", user_id)
            response_text = "Sorry, I couldn't process that message. Please try again."
            structured_response = {
                "status": "error",
                "answer": response_text,
                "follow_up_question": None,
            }

        chat_store.append_message(user_id, conversation_id, "assistant", response_text)
        if request.accept_mimetypes.best == "application/json":
            updated_conversation = chat_store.get_conversation(user_id, conversation_id)
            return jsonify(
                answer=response_text,
                answer_html=str(_render_markdown(response_text)),
                response=structured_response,
                title=updated_conversation["title"] if updated_conversation else conversation["title"],
            )
        return redirect(url_for("index"))

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    return app
