import threading
import unittest
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import requests

from bot import Player
from clock_policy import reasoning_for
from memory import MemoryStore
from play import project
from provider import OutputLimitReached, Provider, response_text
from provider_budget import MonthlyBudgetLedger
from test_player import FakeAPI, FakeProvider, GAME, refused, state
from test_provider import response

PLAN = {"attempts": ["e2e4"], "hypotheses": [], "rationale": "Center."}
ACCEPTED = {"move_done": True}
REFUSAL = {"move_done": False, "announcement": "ILLEGAL_MOVE"}


def limited():
    payload = response({**PLAN, "rationale": "private partial plan"})
    payload.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
    payload["usage"]["output_tokens"] = 2048
    return payload


def failure(exc=None):
    future = Future()
    future.set_exception(exc or OutputLimitReached("private partial plan"))
    return future


def turn(number, seconds=500):
    return {**state(remaining=seconds, ask=False), "move_number": number, "ply_count": number + 1}


class ResponseLimitTests(unittest.TestCase):
    def test_discard_incomplete_output_even_if_it_contains_an_entire_plan(self):
        for text in ('{"attempts":["e2e4"', 'not JSON', None):
            payload = limited()
            if text:
                payload["output"][1]["content"][0]["text"] = text
            with self.assertRaises(OutputLimitReached):
                response_text(payload)

    def test_require_explicit_status_and_reason(self):
        for details in (None, [], {}, {"reason": "content_filter"}, "max_output_tokens"):
            with self.assertRaises(ValueError) as exc:
                response_text({**limited(), "incomplete_details": details})
            self.assertNotIsInstance(exc.exception, OutputLimitReached)
        with self.assertRaises(ValueError) as exc:
            response_text({**limited(), "status": "failed"})
        self.assertNotIsInstance(exc.exception, OutputLimitReached)

    def test_incomplete_usage_settles_once_without_a_timing_sample(self):
        for reported in (True, False):
            with self.subTest(reported=reported), TemporaryDirectory() as path:
                ledger = MonthlyBudgetLedger(Path(path) / "ledger.json", limit_usd=1)
                reports, timing = [], Mock()
                service = Provider("mock", "test-model", ledger, reports.append, record_timing=timing)
                payload = limited()
                if not reported:
                    del payload["usage"]
                reply = Mock(status_code=200)
                reply.json.return_value = payload
                with patch("provider.time.monotonic", return_value=100), patch(
                    "provider.requests.post", return_value=reply,
                ) as post, self.assertLogs("provider", "INFO") as logs, self.assertRaises(OutputLimitReached):
                    service._request(
                        purpose="play", game_id="abc", instructions="", context={}, schema={},
                        deadline=130, effort="medium", max_tokens=2048,
                    )
                post.assert_called_once()
                timing.assert_not_called()
                self.assertNotIn("private", str(logs.output))
                self.assertEqual(len(reports), int(reported))
                if reported:
                    self.assertEqual(reports[0]["output_tokens"], 2048)
                    self.assertAlmostEqual(ledger.status().spent_usd, reports[0]["cost_usd"])
                else:
                    self.assertIn("accounting=reservation", str(logs.output))
                    self.assertGreater(ledger.status().spent_usd, 0)

    def test_lower_effort_must_fit_its_own_measurements(self):
        self.assertEqual(reasoning_for(20, after_medium_limit=True), ("low", 1024))
        for timed_out in (True, False):
            timings = {"low": [(25, timed_out)]}
            self.assertEqual(reasoning_for(20, timings, after_medium_limit=True), ("medium", 2048))

    def test_other_efforts_and_clock_floor_do_not_change(self):
        for seconds in (0, 5, 5.1, 17, 30, 45, 60, 90):
            self.assertEqual(reasoning_for(seconds, after_medium_limit=True), reasoning_for(seconds))


class NextPlanTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.memory = MemoryStore(Path(folder.name) / "memory.sqlite3")

    def player(self, *responses, game=GAME):
        return Player(game, FakeAPI([], []), self.memory, FakeProvider(*responses), now=lambda: 100)

    def play(self, player, live, *, refresh=None, answers=None):
        player.api.states = [live] if refresh is None else refresh
        player.api.answers = [ACCEPTED] if answers is None else answers
        player.play(project(live, player.color, player.variant), 100, threading.Event())
        self.assertFalse(player.api.answers)

    def efforts(self, player):
        return [r["effort"] for r in player.provider.requests]

    def test_only_first_next_plan_changes_with_no_content_logged(self):
        p = self.player(failure(), PLAN, PLAN)
        with self.assertLogs("bot", "INFO") as logs:
            for n in (3, 5, 7):
                self.play(p, turn(n))
        self.assertEqual(self.efforts(p), ["medium", "low", "medium"])
        self.assertEqual([r["max_tokens"] for r in p.provider.requests], [2048, 1024, 2048])
        self.assertEqual(len({r["deadline"] for r in p.provider.requests}), 1)
        self.assertEqual([r[2]["uci"] for r in p.api.calls if r[0] == "POST"], ["d2d4", "e2e4", "e2e4"])
        self.assertIn("cause=max_output_tokens effort=medium", str(logs.output))
        self.assertIn("normal=medium effort=low", str(logs.output))
        self.assertNotIn("private partial plan", str(logs.output))
        self.assertNotIn("private partial plan", str(self.memory.review_context(p.game_id)))

    def test_successful_response_at_limit_remains_usable(self):
        payload = limited()
        payload["status"] = "completed"
        p = self.player(response_text(payload), PLAN)
        self.play(p, turn(3))
        self.assertEqual(p.api.calls[-1][2], {"uci": "e2e4"})
        self.play(p, turn(5))
        self.assertEqual(self.efforts(p), ["medium", "medium"])

    def test_timeouts_other_failures_and_invalid_actions_never_arm_a_change(self):
        for n, item in enumerate((
            failure(TimeoutError()), failure(requests.ReadTimeout()), failure(ValueError()),
            {**PLAN, "attempts": ["e2e", "a1a8"]}, {"attempts": ["e2e4"]},
        )):
            p = self.player(item, PLAN, game={**GAME, "game_id": str(n)})
            self.play(p, turn(3))
            self.assertEqual(p.api.calls[-1][2], {"uci": "d2d4"})
            self.play(p, turn(5))
            self.assertEqual(self.efforts(p), ["medium", "medium"])

    def test_other_efforts_do_not_arm_a_change(self):
        for seconds, normal in ((250, "low"), (750, "high"), (1500, "max")):
            p = self.player(failure(), PLAN, game={**GAME, "game_id": normal})
            self.play(p, turn(3, seconds))
            self.play(p, turn(5))
            self.assertEqual(self.efforts(p), [normal, "medium"])

    def test_failed_low_plan_does_not_extend_the_change(self):
        p = self.player(failure(), failure(), PLAN)
        for n in (3, 5, 7):
            self.play(p, turn(n))
        self.assertEqual(self.efforts(p), ["medium", "low", "medium"])
        self.assertEqual([r[2]["uci"] for r in p.api.calls if r[0] == "POST"], ["d2d4", "d2d4", "e2e4"])

    def test_slow_low_timing_preserves_medium_and_logs_both_efforts(self):
        p = self.player(failure(), PLAN)
        self.play(p, turn(3))
        self.memory.record_model_timing(p.provider.model, "low", 40, timed_out=True)
        with self.assertLogs("bot", "INFO") as logs:
            self.play(p, turn(5))
        self.assertEqual(self.efforts(p), ["medium", "medium"])
        self.assertIn("normal=medium effort=medium", str(logs.output))

    def test_medium_failure_and_same_turn_replan_use_original_deadline(self):
        p = self.player(failure(), PLAN, PLAN)
        live = turn(3)
        changed = refused(live, "d2d4")
        self.play(p, live, refresh=[live, changed, changed], answers=[REFUSAL, ACCEPTED])
        self.assertEqual(p.provider.requests[0]["deadline"], p.provider.requests[1]["deadline"])
        self.play(p, turn(5))
        self.assertEqual(self.efforts(p), ["medium", "medium", "medium"])

    def test_replan_on_the_following_turn_uses_ordinary_policy(self):
        p = self.player(failure(), PLAN, {**PLAN, "attempts": ["d2d4"]})
        self.play(p, turn(3))
        live = turn(5)
        changed = refused(live, "e2e4")
        self.play(p, live, refresh=[live, changed, changed], answers=[REFUSAL, ACCEPTED])
        self.assertEqual(self.efforts(p), ["medium", "low", "medium"])
        self.assertEqual(p.provider.requests[1]["deadline"], p.provider.requests[2]["deadline"])

    def test_skipped_no_plan_and_higher_effort_turns_expire_the_signal(self):
        for seconds, expected in ((None, []), (4, []), (750, ["high"])):
            p = self.player(failure(), PLAN, PLAN, game={**GAME, "game_id": str(seconds)})
            self.play(p, turn(3))
            if seconds:
                self.play(p, turn(5, seconds))
            self.play(p, turn(7))
            self.assertEqual(self.efforts(p), ["medium", *expected, "medium"])

    def test_restart_and_other_game_do_not_inherit_the_signal(self):
        original = self.player(failure())
        self.play(original, turn(3))
        for game in (GAME, {**GAME, "game_id": "another"}):
            p = self.player(PLAN, game=game)
            self.play(p, turn(5))
            self.assertEqual(self.efforts(p), ["medium"])

    def test_ambiguous_fallback_submission_is_journaled_without_retry(self):
        p = self.player(failure())
        self.play(p, turn(3), answers=[requests.Timeout()])
        self.assertEqual(self.efforts(p), ["medium"])
        self.assertEqual([c[0] for c in p.api.calls], ["GET", "POST"])
        self.assertEqual(self.memory.tried_actions(p.game_id, "white:3"), {"d2d4"})
