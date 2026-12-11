"""System 1 decision model client.

Wraps OpenRouter's Decisions API (``POST /api/alpha/decisions``) using the
``perplexity/pplx-decider-v1.3:free`` fast decision model. System 1 decisions
return *typed, calibrated judgments* (``noul`` / ``choice`` / ``score``) with
probabilities instead of conversational text, making them ideal for fast
branching logic: prompt-injection screening, intent routing, claim
verification, and access-policy pre-checks.

A refusal, a missing answer key, or an unexpected answer type is returned as
``None`` (unknown), never as a safe negative. Each caller explicitly chooses
whether an unavailable decision fails open or closed; deterministic access and
retrieval scope remain enforced independently of this optional model.

The Decisions API is distinct from the chat-completions endpoint used by
``src.llm.client``: it posts to ``https://openrouter.ai/api/alpha/decisions``
and authenticates with ``OPENROUTER_API_KEY``. It is not routed through
``llm_config.get_model_config`` because decision models are not interchangeable
with chat models.

See: https://openrouter.ai/docs/guides/features/decisions
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

import requests

import settings

logger = logging.getLogger(__name__)

DECISIONS_API_URL = getattr(settings, "DECISIONS_API_URL", "https://openrouter.ai/api/alpha/decisions")
DECISIONS_MODEL = getattr(settings, "DECISIONS_MODEL", "perplexity/pplx-decider-v1.3:free")
DECISIONS_API_KEY_ENV = getattr(settings, "DECISIONS_API_KEY_ENV", "OPENROUTER_API_KEY")


# ---------------------------------------------------------------------------
# Typed answer shapes (mirrors OpenRouter's DecisionAnswer union)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NoulAnswer:
    """Binary evaluation. ``noul`` is P(true) in [0, 1]; ``confidence`` in [0, 1]."""
    type: str = "noul"
    noul: float = 0.0
    confidence: Optional[float] = None


@dataclass(frozen=True)
class ChoiceAnswer:
    """Multi-class classification. ``choice`` is the winning key."""
    type: str = "choice"
    choice: str = ""
    probabilities: Optional[dict[str, float]] = None
    confidence: Optional[float] = None


@dataclass(frozen=True)
class ScoreAnswer:
    """Ordered-scale evaluation. ``score`` is a continuous value on a 0..(N-1) scale."""
    type: str = "score"
    score: float = 0.0
    probabilities: Optional[dict[str, float]] = None
    confidence: Optional[float] = None


DecisionAnswer = NoulAnswer | ChoiceAnswer | ScoreAnswer


@dataclass(frozen=True)
class DecisionsResponse:
    id: str
    model: str
    provider: str
    answers: dict[str, DecisionAnswer]
    usage: dict[str, Any]


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class DecisionsClient:
    """Thin client for OpenRouter's Decisions API.

    Raises :class:`RuntimeError` when the API key is missing or the request
    fails. Individual unanswered questions are represented as ``None`` answers
    (callers decide fail-closed vs. fail-open per question).
    """

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None) -> None:
        self.api_key = api_key or _resolve_api_key()
        self.model = model or DECISIONS_MODEL
        if not self.api_key:
            raise RuntimeError(
                f"Decisions API key not found. Set the {DECISIONS_API_KEY_ENV} "
                f"environment variable (or add it to .env)."
            )
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
        )

    # -- public API -------------------------------------------------------

    def noul(
        self,
        state: str,
        question_id: str,
        instructions: str,
        *,
        criteria: Optional[dict[str, str]] = None,
    ) -> Optional[float]:
        """Return P(true) in [0, 1], or ``None`` if the question was not answered."""
        answers = self._decide(
            state,
            {
                question_id: {
                    "type": "noul",
                    "instructions": instructions,
                    **( {"criteria": criteria} if criteria else {} ),
                }
            },
        )
        ans = answers.get(question_id)
        if not isinstance(ans, NoulAnswer):
            return None
        return ans.noul

    def choice(
        self,
        state: str,
        question_id: str,
        instructions: str,
        criteria: dict[str, str],
    ) -> Optional[str]:
        """Return the winning category key, or ``None`` if not answered."""
        answers = self._decide(
            state,
            {
                question_id: {
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": criteria,
                }
            },
        )
        ans = answers.get(question_id)
        if not isinstance(ans, ChoiceAnswer):
            return None
        return ans.choice or None

    def score(
        self,
        state: str,
        question_id: str,
        instructions: str,
        criteria: list[str],
    ) -> Optional[float]:
        """Return a continuous score on a 0..(N-1) scale, or ``None`` if not answered."""
        answers = self._decide(
            state,
            {
                question_id: {
                    "type": "score",
                    "instructions": instructions,
                    "criteria": criteria,
                }
            },
        )
        ans = answers.get(question_id)
        if not isinstance(ans, ScoreAnswer):
            return None
        return ans.score

    def decide(
        self,
        state: str,
        questions: dict[str, dict[str, Any]],
    ) -> dict[str, Optional[DecisionAnswer]]:
        """Evaluate many typed questions against one state in a single request.

        Returns a mapping of question_id -> answer (or ``None`` for unanswered
        / refused / unexpected-typed questions).
        """
        return self._decide(state, questions)

    # -- internals --------------------------------------------------------

    def _decide(
        self,
        state: str,
        questions: dict[str, dict[str, Any]],
    ) -> dict[str, Optional[DecisionAnswer]]:
        payload = {
            "model": self.model,
            "state": state,
            "questions": questions,
        }
        try:
            response = self._session.post(DECISIONS_API_URL, json=payload, timeout=30.0)
        except (requests.ConnectionError, requests.Timeout) as exc:
            logger.warning("Decisions API request failed (network): %s", exc)
            return {qid: None for qid in questions}

        if response.status_code >= 400:
            logger.warning(
                "Decisions API returned %s: %s",
                response.status_code,
                response.text[:500],
            )
            return {qid: None for qid in questions}

        try:
            data = response.json()
        except ValueError as exc:
            logger.warning("Decisions API returned invalid JSON: %s", exc)
            return {qid: None for qid in questions}

        raw_answers = data.get("answers") if isinstance(data, dict) else None
        if not isinstance(raw_answers, dict):
            logger.warning("Decisions API response missing 'answers' object")
            return {qid: None for qid in questions}

        answers: dict[str, Optional[DecisionAnswer]] = {}
        for qid, raw in raw_answers.items():
            answers[qid] = _parse_answer(raw)
        return answers

    def close(self) -> None:
        self._session.close()


# ---------------------------------------------------------------------------
# Answer parsing (fail-closed by construction)
# ---------------------------------------------------------------------------

def _parse_answer(raw: Any) -> Optional[DecisionAnswer]:
    """Parse one decision answer. Returns ``None`` for refusals/unexpected types."""
    if not isinstance(raw, dict):
        return None
    atype = raw.get("type")
    if atype == "noul":
        noul = raw.get("noul")
        confidence = raw.get("confidence")
        if not isinstance(noul, (int, float)):
            return None
        return NoulAnswer(noul=float(noul), confidence=float(confidence) if confidence is not None else None)
    if atype == "choice":
        choice = raw.get("choice")
        probabilities = raw.get("probabilities")
        confidence = raw.get("confidence")
        if not isinstance(choice, str):
            return None
        return ChoiceAnswer(
            choice=choice,
            probabilities=probabilities if isinstance(probabilities, dict) else None,
            confidence=float(confidence) if confidence is not None else None,
        )
    if atype == "score":
        score = raw.get("score")
        probabilities = raw.get("probabilities")
        confidence = raw.get("confidence")
        if not isinstance(score, (int, float)):
            return None
        return ScoreAnswer(
            score=float(score),
            probabilities=probabilities if isinstance(probabilities, dict) else None,
            confidence=float(confidence) if confidence is not None else None,
        )
    # "refusal" or any unexpected type -> not answered (fail closed)
    return None


def _resolve_api_key() -> Optional[str]:
    import os

    return os.environ.get(DECISIONS_API_KEY_ENV)


# ---------------------------------------------------------------------------
# Module-level convenience client (lazily constructed)
# ---------------------------------------------------------------------------

_client: Optional[DecisionsClient] = None


def get_client() -> Optional[DecisionsClient]:
    """Return a shared :class:`DecisionsClient`, or ``None`` if unconfigured."""
    global _client
    if _client is None:
        try:
            _client = DecisionsClient()
        except RuntimeError:
            logger.warning(
                "Decisions client not configured (%s missing); System 1 decisions unavailable.",
                DECISIONS_API_KEY_ENV,
            )
            return None
    return _client
