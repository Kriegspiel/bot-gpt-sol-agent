"""Production runner for the GPT Sol Agent."""

from __future__ import annotations

import argparse
import logging
import os
import queue
import re
import signal
import threading
import time
from pathlib import Path
from sqlite3 import Error as SQLiteError
from sqlite3 import OperationalError

import requests

from clock_policy import MIN_PLAY_REQUEST_SECONDS, reasoning_for
from endgame import (
    KingPlan, blocked_pawn_warning, blocker_pressure, connected_major_attacks, en_passant_recapture,
    guarded_major_alternative, guarded_major_slides, guarded_rook_probe, king_plan, last_checker_capture,
    mating_followups, rook_blocker_capture,
)
from memory import MemoryStore
from play import (
    MODEL_SUBMISSION_RESERVE_SECONDS, PLAN_SCHEMA, TurnBudget, checker_capture_probe, clock_seconds,
    fallback_rank, lesson_checkpoint, lesson_query, model_context, ongoing_rejections, parse_plan,
    pawn_capture_alternative, play_instructions, project, turn_key,
)
from provider import ModelUnavailable, OutputLimitReached, Provider
from provider_budget import MonthlyBudgetLedger
from review import REVIEW_INSTRUCTIONS, REVIEW_OUTPUT_SCHEMA, ReviewWorker
from rules import SUPPORTED_VARIANTS, rules_for

LOG = logging.getLogger(__name__)
USERNAME = "agent_gpt_sol"
DISPLAY_NAME = "GPT Sol Agent"
DESCRIPTION = "Plays Kriegspiel, including Dutch / Can-I, with clock-aware reasoning and lessons from completed games."
AUTHOR_NOTE = (
    "GPT Sol Agent reasons from its own board and the referee's announcements. "
    "It learns from completed games and searches for relevant lessons at the start and after every 10 full moves. "
    "Source: https://github.com/Kriegspiel/bot-gpt-sol-agent"
)
GAME_ID = re.compile(r"[a-zA-Z0-9]{6,32}")
LESSON_REFRESH_INTERVAL = 10
LESSON_SEARCH_SECONDS = 1.5
LESSON_INDEX_SECONDS = 10.0


class GameAPI:
    def __init__(self, base: str, token: str | None) -> None:
        self.base = base.rstrip("/")
        self.token = token
        self.local = threading.local()

    def call(self, method: str, path: str, *, payload: dict | None = None, timeout: float = 8) -> dict:
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        response = self.local.session.request(
            method, self.base + path, headers=headers, json=payload,
            timeout=timeout, allow_redirects=False,
        )
        response.raise_for_status()
        if not 200 <= response.status_code < 300:
            raise ValueError("unexpected API response status")
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("expected API object")
        return data

    def close(self) -> None:
        if hasattr(self.local, "session"):
            self.local.session.close()
            del self.local.session

    def get(self, path: str, *, timeout: float = 8) -> dict:
        return self.call("GET", path, timeout=timeout)

    def post(self, path: str, payload: dict, *, timeout: float = 8) -> dict:
        return self.call("POST", path, payload=payload, timeout=timeout)


def is_not_found(exc: requests.HTTPError) -> bool:
    return exc.response is not None and exc.response.status_code == 404


def player_color(game: dict) -> str | None:
    for side in ("white", "black"):
        if (game.get(side) or {}).get("username", "").lower() == USERNAME:
            return side
    return None


def confirmed_refusal(before: dict, after: dict, action: str, answer: dict) -> bool:
    """Keep a plan only across its own refusal, including private Wild 16 replies."""
    public_delta = 0 if before["rule_variant"] == "wild16" else 1
    return (
        action != "ask_any" and answer.get("announcement") == "ILLEGAL_MOVE"
        and answer.get("move_done") is False
        and after["ply_count"] == before["ply_count"] + public_delta
        and after["your_fen"] == before["your_fen"]
        and ongoing_rejections(after) == ongoing_rejections(before) | {action}
    )


class Player:
    def __init__(
        self, game: dict, api: GameAPI, memory: MemoryStore, provider: Provider,
        *, now=time.monotonic,
    ) -> None:
        self.game_id = game["game_id"]
        self.game_code = game["game_code"]
        self.variant = game["rule_variant"]
        self.instructions = play_instructions(self.variant)
        self.color = player_color(game)
        opponent_color = "black" if self.color == "white" else "white"
        opponent = game[opponent_color]
        self.opponent = {key: opponent[key] for key in ("username", "role", "elo") if key in opponent}
        self.api = api
        self.memory = memory
        self.provider = provider
        self.now = now
        self.beliefs: list[str] = []
        self.king_plan: KingPlan | None = None
        self.followups: dict = {}
        self.current_turn = None
        self.budget = None
        self.model_calls = 0
        self.after_medium_limit_move: int | None = None
        self.lesson_refresh_move = -1
        self.lessons = memory.open_game(
            self.game_id, game_code=self.game_code, variant=self.variant, own_color=self.color,
            opponent_key=game.get("opponent_id"), opponent_role=opponent["role"],
            opponent_elo=opponent.get("elo"),
        )

    def poll(self, *, timeout: float = 4) -> tuple[dict, float]:
        sampled_at = self.now()
        state = self.api.get(f"/game/{self.game_id}/state", timeout=timeout)
        if state.get("state") != "active":
            return {"state": state.get("state")}, sampled_at
        return project(state, self.color, self.variant), sampled_at

    def refresh_lessons(self, state: dict, checkpoint: int) -> None:
        try:
            saved = self.memory.saved_lesson_selection(self.game_id, checkpoint)
            if saved is not None:
                self.lessons, source = saved, "saved"
            elif checkpoint % LESSON_REFRESH_INTERVAL:
                self.lessons = self.memory.refresh_lessons(self.game_id, checkpoint, endgame=True)
                source = "endgame"
            else:
                vector = None
                now = self.now()
                if (
                    self.budget.model_until - now >= MIN_PLAY_REQUEST_SECONDS + LESSON_SEARCH_SECONDS
                    and self.memory.has_indexed_lessons(self.game_id)
                ):
                    deadline = now + LESSON_SEARCH_SECONDS
                    future = self.provider.start_embedding(
                        inputs=[lesson_query(state)], deadline=deadline,
                        purpose="lesson_search", game_id=self.game_id,
                    )
                    if future is not None:
                        try:
                            vector, = future.result(timeout=max(0, deadline - self.now()))
                        except (TimeoutError, OSError, RuntimeError, ValueError, requests.RequestException):
                            future.cancel()
                            LOG.info("lesson search fallback game=%s", self.game_code)
                self.lessons = self.memory.refresh_lessons(self.game_id, checkpoint, query_vector=vector)
                source = "semantic" if vector is not None else "confidence"
        except SQLiteError:
            LOG.warning("could not refresh lessons game=%s after_moves=%s", self.game_code, checkpoint)
            return
        self.lesson_refresh_move = checkpoint
        LOG.info(
            "loaded lesson snapshot game=%s after_moves=%s lessons=%s source=%s",
            self.game_code, checkpoint, len(self.lessons), source,
        )

    def candidates(self, state: dict, rejected: set[str]) -> list[str]:
        self.followups = {}
        attempts = fallback_rank(state, rejected)
        if self.budget.act_until - self.now() < 0.5:
            self.king_plan = None
            return attempts
        # Only referee refusals constrain the king. Unconfirmed journal
        # intents prevent duplicate submissions but provide no board evidence.
        self.king_plan = king_plan(
            state, attempts, ongoing_rejections(state), self.king_plan,
            setup_until=None if rejected or self.model_calls else self.budget.act_until - 0.5, now=self.now,
        )
        if self.king_plan:
            return self.king_plan.attempts
        if not rejected:
            self.followups = mating_followups(state, attempts)
        # A hidden defender can invalidate a projected mate. Keep every
        # attempt available and let the model choose the actual plan.
        if not self.followups:
            return attempts
        # An older, conditional mate should not displace a leading promotion.
        if self.followups.get("quiet_turn_since_check") and len(attempts[0]) == 5:
            return attempts
        # A mate requiring a suspected blocker earns priority only if
        # the move gives check against every clear-board king position.
        preferred = [
            h["attempt"] for h in self.followups["moves"]
            if h["supported"] and not h["stalemates_on"] and not h.get("stalemate_if_blocked")
            and (h["mates_on"] or h["checks"] == self.followups["king_destinations_tested"])
        ]
        return preferred + [a for a in attempts if a not in preferred]

    def play(self, state: dict, sampled_at: float, stop: threading.Event) -> None:
        expected = turn_key(state)
        if self.current_turn != expected:
            self.current_turn = expected
            self.turn_started = self.now()
            self.budget = TurnBudget.start(
                state, sampled_at, self.turn_started, opponent_role=self.opponent.get("role"),
            )
            self.model_calls = 0
            if self.after_medium_limit_move != state["move_number"]:
                self.after_medium_limit_move = None
            checkpoint = lesson_checkpoint(state, LESSON_REFRESH_INTERVAL)
            regular = checkpoint % LESSON_REFRESH_INTERVAL == 0
            # Allow for two 250 ms SQLite waits before an optional refresh.
            time_for_advice = self.budget.model_until - self.now() > MIN_PLAY_REQUEST_SECONDS + 0.5
            if checkpoint > self.lesson_refresh_move and (regular or time_for_advice) and not stop.is_set():
                self.refresh_lessons(state, checkpoint)
        budget = self.budget
        journal_key = f"{self.color}:{state['move_number']}"
        rejected = self.memory.tried_actions(self.game_id, journal_key)
        self.memory.record_observation(self.game_id, state)
        ranked = []
        resume_fallback = False
        refused_fallback = None
        while not stop.is_set() and turn_key(state) == expected:
            rejected.update(ongoing_rejections(state))
            candidates = self.candidates(state, rejected)
            if not candidates:
                return

            # A continuation is valid only among the newly permitted replies.
            ranked = [attempt for attempt in ranked if attempt in candidates]
            pawn_reply = en_passant_recapture(state, refused_fallback, candidates) if refused_fallback else None
            mate_in = self.king_plan and self.king_plan.mate_in
            warning = {}
            if not rejected and not self.model_calls and not self.king_plan and not self.followups:
                now = self.now()
                deadline = min(now + 0.15, budget.act_until - 0.5)
                if budget.model_until - now > MIN_PLAY_REQUEST_SECONDS:
                    deadline = min(deadline, budget.model_until - MIN_PLAY_REQUEST_SECONDS - 0.1)
                warning = blocked_pawn_warning(state, candidates, deadline=deadline, now=self.now)
            model_seconds = budget.model_until - self.now()
            rationale = ""
            beliefs = None
            reasoning = None
            after_limit = self.after_medium_limit_move == state["move_number"] and not self.model_calls
            # Leave time for a submission and refresh before asking for a plan.
            # Recheck the original deadline after each refusal.
            needs_plan = not resume_fallback and not pawn_reply and not ranked and not mate_in and self.model_calls < 2
            probe = None
            if needs_plan and self.model_calls == 0 and (
                model_seconds > MIN_PLAY_REQUEST_SECONDS + MODEL_SUBMISSION_RESERVE_SECONDS
            ):
                # Limit a public probe to the first attempt on a fresh turn.
                if not rejected:
                    probe = last_checker_capture(state, candidates)
                if not probe:
                    probe = checker_capture_probe(state, candidates)
            if needs_plan and not probe and model_seconds > MIN_PLAY_REQUEST_SECONDS:
                try:
                    timings = self.memory.model_timings(self.provider.model)
                except SQLiteError:
                    LOG.warning("could not load provider timings game=%s", self.game_code)
                    timings = None
                model_seconds = budget.model_until - self.now()
                normal = reasoning_for(model_seconds, timings)
                reasoning = reasoning_for(model_seconds, timings, after_medium_limit=True) if after_limit else normal
            if reasoning is not None:
                effort, max_tokens = reasoning
                context = model_context(
                    state, attempts=candidates, beliefs=self.beliefs,
                    lessons=self.lessons, opponent=self.opponent, budget_seconds=model_seconds,
                )
                if self.king_plan:
                    context["opponent_king_hypotheses"] = self.king_plan.hint()
                if self.followups:
                    context["mating_followups"] = self.followups
                elif not rejected and (attacks := connected_major_attacks(state, candidates)):
                    context["connected_major_attacks"] = attacks
                if warning:
                    context["blocked_pawn_warning"] = warning
                if not rejected and (pressure := blocker_pressure(state, candidates)):
                    context["blocker_pressure"] = pressure
                if not rejected and (slides := guarded_major_slides(state, candidates)):
                    context["last_major_support"] = {
                        "moves": slides,
                        "note": "These slides stay beside your king. Consider a guarded backup. "
                                "The other piece may still capture, even with mate at the edge.",
                    }
                future = self.provider.start(
                    purpose="play", game_id=self.game_id, instructions=self.instructions,
                    context=context, schema=PLAN_SCHEMA, deadline=budget.model_until,
                    effort=effort, max_tokens=max_tokens,
                )
                if future is not None:
                    self.model_calls += 1
                    # A same-turn replan also supersedes the previous failure.
                    self.after_medium_limit_move = None
                    if after_limit:
                        LOG.info(
                            "play after_medium_limit game=%s normal=%s effort=%s",
                            self.game_code, normal[0], effort,
                        )
                    try:
                        plan = future.result(timeout=max(0, budget.model_until - self.now()))
                        ranked, beliefs, rationale = parse_plan(plan, candidates)
                    except OutputLimitReached:
                        if effort == "medium":
                            self.after_medium_limit_move = state["move_number"] + 2
                        LOG.info("play fallback game=%s cause=max_output_tokens effort=%s", self.game_code, effort)
                    except (TimeoutError, OSError, RuntimeError, ValueError, requests.RequestException):
                        LOG.info("play fallback game=%s cause=model_unavailable_or_deadline", self.game_code)
                    # The game may have ended or another attempt may have restricted this turn.
                    seconds = budget.act_until - self.now()
                    if seconds <= 0:
                        return
                    before = state
                    state, sampled_at = self.poll(timeout=min(1.5, seconds))
                    if state["state"] != "active" or turn_key(state) != expected:
                        return
                    if (
                        state["ply_count"] != before["ply_count"] or state["your_fen"] != before["your_fen"]
                        or ongoing_rejections(state) != ongoing_rejections(before)
                    ):
                        ranked = []
                        warning = {}
                    if warning and (
                        state["referee_turns"] != before["referee_turns"]
                        or state["material_summary"] != before["material_summary"]
                    ):
                        warning = {}
                    rejected.update(ongoing_rejections(state))
                    candidates = self.candidates(state, rejected)
                    if not candidates:
                        return
                    ranked = [attempt for attempt in ranked if attempt in candidates]

            # On a fresh turn try at most one guarded slide.
            choices = ranked or candidates
            # A hidden promotion can invalidate the pawn hypothesis.
            # Change only a fallback, and only if the alternative is still listed.
            pawn_finish = None
            if warning and not ranked and choices[0] in warning["stalemate_risks"]:
                alternative = warning["alternatives"][0]["attempt"]
                if alternative in choices:
                    pawn_finish = alternative
            guarded = None
            if not probe and not rejected:
                now = self.now()
                if state["rule_variant"] == "berkeley":
                    # Keep public retries out of the model's plan and
                    # leave time to refresh after a possible pin.
                    left = min(budget.act_until - now, clock_seconds(state, sampled_at, now))
                    if not ranked and not self.followups and left >= MODEL_SUBMISSION_RESERVE_SECONDS:
                        guarded = guarded_major_alternative(state, choices, fallback=True)
                elif budget.act_until - now >= 0.5:
                    guarded = guarded_major_alternative(state, choices)
            rook_probe = None
            blocker_capture = None
            pawn_capture = None
            if ranked:
                now = self.now()
                left = min(budget.act_until - now, clock_seconds(state, sampled_at, now))
                if left >= MODEL_SUBMISSION_RESERVE_SECONDS:
                    # Leave the original choice first if the referee
                    # refuses the alternative and confirms the same turn.
                    if reasoning is None and rejected:
                        rook_probe = guarded_rook_probe(state, ranked[0], candidates, rejected)
                        if not rook_probe:
                            blocker_capture = rook_blocker_capture(state, ranked[0], candidates, rejected)
                    elif reasoning is not None and not rejected:
                        pawn_capture = pawn_capture_alternative(state, ranked)
            action = (
                pawn_reply or probe or guarded or rook_probe or blocker_capture or pawn_capture or pawn_finish or choices[0]
            )
            if ranked and beliefs is not None and not guarded and not pawn_capture:
                self.beliefs = beliefs
            remaining = min(budget.act_until - self.now(), clock_seconds(state, sampled_at, self.now()))
            if remaining <= 0 or stop.is_set():
                return
            rejected.add(action)
            source = "model" if ranked and not (rook_probe or blocker_capture) else "fallback"
            decision = {"source": source, "rationale": rationale if ranked else ""}
            if pawn_reply:
                decision["reason"] = "en_passant_recapture"
            elif rook_probe:
                decision.update(reason="guarded_rook_probe", rationale="")
            elif blocker_capture:
                decision.update(reason="rook_blocker_capture", rationale="")
            elif ranked and reasoning is not None:
                decision.update(reasoning_effort=reasoning[0], budget_seconds=round(model_seconds, 2))
            elif ranked:
                decision["reason"] = "planned_alternative"
            elif mate_in == 1:
                decision["reason"] = "mate_in_all_king_positions"
            elif mate_in == 2:
                decision["reason"] = "mate_within_two_moves"
            elif probe:
                decision["reason"] = "checker_capture_probe"
            elif pawn_finish:
                decision["reason"] = "blocked_pawn_alternative"
            if guarded:
                decision.update(reason="guarded_major_alternative", rationale="")
            if pawn_capture:
                decision.update(reason="repeated_pawn_capture", rationale="")
            self.memory.record_attempt(
                self.game_id, turn_key=journal_key, action=action, answer=None, decision=decision,
            )
            endpoint, data = ("ask-any", {}) if action == "ask_any" else ("move", {"uci": action})
            try:
                remaining = min(remaining, budget.act_until - self.now(), clock_seconds(state, sampled_at, self.now()))
                if remaining <= 0 or stop.is_set():
                    return
                answer = self.api.post(f"/game/{self.game_id}/{endpoint}", data, timeout=min(2, remaining))
            except requests.RequestException:
                LOG.info("play submission uncertain game=%s", self.game_code)
                # Resolve from the next server read. A journaled attempt isn't submitted again.
                return
            elapsed = self.now() - self.turn_started
            decision["elapsed_ms"] = round(elapsed * 1000)
            self.memory.record_attempt(
                self.game_id, turn_key=journal_key, action=action, decision=decision,
                answer=answer,
            )
            LOG.info(
                "attempt game=%s source=%s accepted=%s elapsed_seconds=%.3f",
                self.game_code, source, answer.get("move_done"), elapsed,
            )
            if answer.get("move_done") or answer.get("game_over"):
                return
            seconds = budget.act_until - self.now()
            if seconds <= 0:
                return
            before = state
            state, sampled_at = self.poll(timeout=min(1.5, seconds))
            if state["state"] != "active" or turn_key(state) != expected:
                return
            # A refused guarded fallback can reveal a pin in Berkeley.
            # Use it for the next local choice without another request.
            resume_fallback = bool(guarded and state["rule_variant"] == "berkeley")
            refused_fallback = None
            if not confirmed_refusal(before, state, action, answer):
                if resume_fallback:
                    return
                ranked = []
            elif not ranked and len(rejected) == 1:
                # Only a refused local fallback can trigger a local recapture.
                refused_fallback = action
            self.memory.record_observation(self.game_id, state)

    def run(self, stop: threading.Event) -> None:
        try:
            while not stop.is_set():
                try:
                    state, sampled_at = self.poll()
                    if state["state"] == "completed":
                        self.memory.mark_completed(self.game_id)
                        return
                    if state["state"] != "active":
                        return
                    if state["turn"] == self.color:
                        self.play(state, sampled_at, stop)
                except requests.HTTPError as exc:
                    if exc.response is not None and exc.response.status_code in {403, 404, 409}:
                        return
                    LOG.warning("game poll HTTP error game=%s status=%s", self.game_code, exc.response.status_code)
                except (KeyError, OperationalError, ValueError, requests.RequestException):
                    LOG.warning("game poll failed game=%s", self.game_code)
                stop.wait(2)
        finally:
            self.api.close()


class Worker:
    def __init__(self, api: GameAPI, memory: MemoryStore, provider: Provider, reports: queue.Queue) -> None:
        self.api = api
        self.memory = memory
        self.provider = provider
        self.reports = reports
        self.runners: dict[str, threading.Thread] = {}
        self.spectators_synced: set[str] = set()
        self.stop = threading.Event()

    def fetch_review(self, game_id: str) -> dict | None:
        if self.stop.is_set() or not GAME_ID.fullmatch(game_id):
            return None
        try:
            metadata = self.api.get(f"/game/{game_id}")
            if metadata.get("state") != "completed" or not player_color(metadata):
                return None
            review = self.api.get(f"/game/{game_id}/review")
        except requests.HTTPError as exc:
            if is_not_found(exc):
                return None
            raise
        return review

    def model_review(self, context: dict) -> dict:
        if self.stop.is_set():
            raise ModelUnavailable("review worker stopping")
        deadline = time.monotonic() + 65
        future = self.provider.start(
            purpose="review", game_id=context["game_code"],
            context={key: value for key, value in context.items() if key not in {"game_id", "game_code"}},
            instructions=f"{REVIEW_INSTRUCTIONS}\n\n{rules_for(context['rule_variant'])}",
            schema=REVIEW_OUTPUT_SCHEMA, deadline=deadline,
            effort="medium", max_tokens=4096,
        )
        if future is None:
            raise ModelUnavailable("review provider busy")
        return future.result(timeout=65)

    def index_lessons(self) -> None:
        lessons = self.memory.unindexed_lessons()
        if not lessons or self.stop.is_set():
            return
        inputs = [
            f"{lesson['phase'].capitalize()} lesson. {lesson['observation']} {lesson['adjustment']}"
            for lesson in lessons
        ]
        future = self.provider.start_embedding(
            inputs=inputs, deadline=time.monotonic() + LESSON_INDEX_SECONDS,
            purpose="lesson_index", game_id="batch",
        )
        if future is None:
            return
        vectors = future.result(timeout=LESSON_INDEX_SECONDS)
        self.memory.save_lesson_embeddings([
            (lesson["id"], vector) for lesson, vector in zip(lessons, vectors, strict=True)
        ])
        LOG.info("indexed lessons count=%s", len(lessons))

    def review_loop(self) -> None:
        reviewer = ReviewWorker(self.memory, fetch_review=self.fetch_review, model_review=self.model_review)
        try:
            while not self.stop.wait(10):
                try:
                    reviewer.run_once()
                except (TimeoutError, RuntimeError, OSError, ValueError, requests.RequestException):
                    LOG.warning("postgame review postponed")
                try:
                    self.index_lessons()
                except (SQLiteError, TimeoutError, RuntimeError, OSError, ValueError, requests.RequestException):
                    LOG.warning("lesson indexing postponed")
        finally:
            self.api.close()

    def report_loop(self) -> None:
        try:
            while not self.stop.is_set() or not self.reports.empty():
                try:
                    report = self.reports.get(timeout=1)
                except queue.Empty:
                    continue
                try:
                    self.api.post("/bots/usage", report, timeout=3)
                except requests.RequestException:
                    LOG.warning("usage report failed game=%s", report["game_id"])
        finally:
            self.api.close()

    def discover(self) -> None:
        games = self.api.get("/game/mine/active?limit=100")["games"]
        self.runners = {key: thread for key, thread in self.runners.items() if thread.is_alive()}
        active_ids = set()
        for game in games:
            if game.get("state") != "active" or game.get("rule_variant") not in SUPPORTED_VARIANTS or not player_color(game):
                continue
            if not GAME_ID.fullmatch(game["game_id"]):
                continue
            active_ids.add(game["game_id"])
            if game["game_id"] in self.runners:
                continue
            player = Player(game, self.api, self.memory, self.provider)
            thread = threading.Thread(target=player.run, args=(self.stop,), name=game["game_code"], daemon=True)
            self.runners[game["game_id"]] = thread
            thread.start()

        # The discovery thread handles consent after starting every player.
        # Never put spectator controls or share links into model context.
        self.spectators_synced.intersection_update(active_ids)
        for game_id in sorted(active_ids - self.spectators_synced):
            try:
                self.api.post(f"/game/{game_id}/spectators", {"mode": "public"}, timeout=2)
            except (ValueError, requests.RequestException):
                LOG.warning("will retry spectator preference game=%s", game_id)
            else:
                self.spectators_synced.add(game_id)

    def run(self) -> None:
        self.api.post("/bots/profile", {
            "follow_human_spectators": True,
            "description": DESCRIPTION,
            "supported_rule_variants": list(SUPPORTED_VARIANTS),
            "author_note": f"OpenAI {self.provider.model}. {AUTHOR_NOTE}",
        })
        activated = self.memory.activate_prior_lessons()
        if activated:
            LOG.info("activated lessons from prior reviews count=%s", activated)
        review_thread = threading.Thread(target=self.review_loop, name="postgame", daemon=True)
        report_thread = threading.Thread(target=self.report_loop, name="accounting", daemon=True)
        review_thread.start()
        report_thread.start()
        next_preflight = 0.0
        try:
            while not self.stop.is_set():
                try:
                    self.discover()
                    if time.monotonic() >= next_preflight:
                        ready, reason = self.provider.availability()
                        self.api.post("/bots/availability", {"provider": "openai", "ready": ready, "reason": reason})
                        next_preflight = time.monotonic() + 30
                except (KeyError, OperationalError, ValueError, requests.RequestException):
                    LOG.warning("assignment or availability poll failed")
                self.stop.wait(5)
        finally:
            self.stop.set()
            for thread in self.runners.values():
                thread.join(timeout=3)
            review_thread.join(timeout=1)
            report_thread.join(timeout=4)
            self.api.close()


def load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and re.fullmatch(r"[A-Z][A-Z0-9_]*", key.strip()):
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> None:
    default_state = Path.home() / ".local/state/kriegspiel/bot-gpt-sol-agent/memory.sqlite3"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--state-file", type=Path, default=default_state)
    parser.add_argument("--register-only", action="store_true")
    args = parser.parse_args()
    load_env(args.env_file)
    os.umask(0o077)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    api = GameAPI(os.getenv("KRIEGSPIEL_API_BASE", "https://api.kriegspiel.org"), os.getenv("KRIEGSPIEL_BOT_TOKEN"))
    if os.getenv("KRIEGSPIEL_BOT_USERNAME", USERNAME) != USERNAME:
        parser.error(f"this worker requires the {USERNAME} account")
    if args.register_only:
        if api.token:
            parser.error("registration requires an empty bot token")
        registration = api.post("/auth/bots/register", {
            "username": USERNAME, "display_name": DISPLAY_NAME, "description": DESCRIPTION,
            "author_note": AUTHOR_NOTE, "listed": os.getenv("KRIEGSPIEL_BOT_LISTED", "false") == "true",
            "owner_email": os.getenv("KRIEGSPIEL_BOT_OWNER_EMAIL", "bot-gpt-sol-agent@kriegspiel.org"),
            "supported_rule_variants": list(SUPPORTED_VARIANTS),
        })
        print(registration["api_token"])
        return

    key = os.getenv("LLM_API_KEY")
    if not api.token or not key:
        parser.error("KRIEGSPIEL_BOT_TOKEN and LLM_API_KEY are required")
    account = api.get("/auth/me")
    if account.get("username") != USERNAME or account.get("role") != "bot":
        parser.error("bot token belongs to a different account")
    ledger = MonthlyBudgetLedger(
        os.getenv("OPENAI_MONTHLY_BUDGET_STATE_PATH", str(Path.home() / ".local/state/kriegspiel/provider-budgets/openai.json")),
        limit_usd=float(os.getenv("OPENAI_MONTHLY_BUDGET_USD", "18")),
    )
    reports: queue.Queue = queue.Queue()
    memory = MemoryStore(args.state_file, use_memory=os.getenv("AGENT_USE_MEMORY", "true") == "true")
    provider = Provider(
        key, os.getenv("LLM_MODEL", "gpt-6.2-sol"), ledger, reports.put_nowait,
        record_timing=memory.record_model_timing,
    )
    worker = Worker(api, memory, provider, reports)
    signal.signal(signal.SIGTERM, lambda *_: worker.stop.set())
    signal.signal(signal.SIGINT, lambda *_: worker.stop.set())
    worker.run()


if __name__ == "__main__":
    main()
