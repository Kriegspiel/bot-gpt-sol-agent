import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from bot import Player
from memory import MemoryStore
from play import checker_capture_probe, project
from rules import SUPPORTED_VARIANTS
from test_pawn_probes import refuse
from test_player import GAME, FakeAPI, FakeProvider, state


REFUSAL = {"move_done": False, "announcement": "ILLEGAL_MOVE"}
PLAN = {"attempts": ["d4d5"], "hypotheses": [], "rationale": "Step away."}


def checked(*, remaining=1500):
    live = state(remaining=remaining, actions=("d4d5", "d4e4", "d4c4", "e2e4"), ask=False)
    live.update(
        your_fen="8/8/8/8/3K4/8/4Q3/8",
        material_summary={"white": {"pieces_remaining": 2}, "black": {"pieces_remaining": 3}},
        referee_turns=[{"turn": 1, "white": [], "black": [{
            "actor": "opponent", "kind": "move", "message": "Opponent move — Move complete · Check on rank",
            "move_uci": "h5h4",
        }]}, {"turn": 2, "white": [], "black": []}],
    )
    return project(live, "white", "wild16")


class CheckerProbeTests(unittest.TestCase):
    def test_only_adjacent_available_king_steps_in_the_checked_line(self):
        view = checked()
        self.assertEqual(checker_capture_probe(view, ["d4d5", "e2e4", "d4b4", "d4c4"]), "d4c4")
        self.assertIsNone(checker_capture_probe(view, ["d4d5", "e2e4", "d4b4"]))
        view.update(turn="black", your_color="black", your_fen="8/8/8/3k4/8/8/8/8 b - - 0 1", move_number=4)
        view["referee_turns"][-1]["white"] = [{
            "kind": "move", "actor": "opponent", "message": "Opponent move — Move complete · Check on file",
        }]
        self.assertEqual(checker_capture_probe(view, ["d5c5", "d5d4"]), "d5d4")

    def test_keep_public_variants_and_other_phases_on_the_regular_plan(self):
        for variant in SUPPORTED_VARIANTS:
            if variant != "wild16":
                view = {**checked(), "rule_variant": variant}
                self.assertIsNone(checker_capture_probe(view, ["d4e4"]))
        view = checked()
        for remaining in (11, None, 0):
            view["material_summary"]["black"]["pieces_remaining"] = remaining
            self.assertIsNone(checker_capture_probe(view, ["d4e4"]))
        view["material_summary"]["black"]["pieces_remaining"] = 10
        self.assertEqual(checker_capture_probe(view, ["d4e4"]), "d4e4")
        view["move_number"] += 2
        self.assertIsNone(checker_capture_probe(view, ["d4e4"]))

    def test_skip_captures_diagonals_knights_and_double_checks(self):
        view = checked()
        for message in ("Piece captured at E4 · Check on rank", "Move complete · Check on long diagonal",
                        "Move complete · Check on short diagonal", "Move complete · Check by knight",
                        "Move complete · Double check · Check on rank · Check on file", "Move complete"):
            view["referee_turns"][0]["black"][0]["message"] = "Opponent move — " + message
            self.assertIsNone(checker_capture_probe(view, ["d4e5", "d4d5", "d4e4"]))


class PrivateProbeLoopTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.memory = MemoryStore(Path(directory.name) / "test.sqlite3")
        self.provider = FakeProvider(PLAN)
        self.api = FakeAPI([], [])
        self.now = 100
        self.player = Player({**GAME, "rule_variant": "wild16"}, self.api, self.memory, self.provider,
                             now=lambda: self.now)

    def play(self, live, *refreshes):
        self.api.states.extend(refreshes)
        self.player.play(live, self.now, threading.Event())
        return [call[2]["uci"] for call in self.api.calls if call[0] == "POST"]

    def test_second_private_probe_captures_without_a_play_request(self):
        view = checked()
        self.api.answers.extend([REFUSAL, {"move_done": True}])
        self.assertEqual(self.play(view, refuse(view, "d4e4")), ["d4e4", "d4c4"])
        self.assertEqual(self.provider.requests, [])
        receipt = self.memory.review_context(GAME["game_id"])[-1]
        self.assertEqual(receipt["decision"]["reason"], "checker_capture_probe")

    def test_both_refusals_reach_the_first_model_request_under_the_original_deadline(self):
        view = checked()
        first = refuse(view, "d4e4")
        second = refuse(first, "d4c4")
        self.api.answers.extend([REFUSAL, REFUSAL, {"move_done": True}])
        self.assertEqual(self.play(view, first, second, second), ["d4e4", "d4c4", "d4d5"])
        request, = self.provider.requests
        self.assertEqual(request["deadline"], self.player.budget.model_until)
        self.assertCountEqual(request["context"]["available_attempts"], ["d4d5", "e2e4"])
        self.assertNotIn("h5h4", str(request["context"]))
        self.assertEqual([e["move_uci"] for e in request["context"]["referee_turns"][-1]["white"]],
                         ["d4e4", "d4c4"])

    def test_tight_budget_uses_the_model_plan_without_speculation(self):
        view = checked(remaining=90)
        self.api.answers.append({"move_done": True})
        self.assertEqual(self.play(view, view), ["d4d5"])
        self.assertEqual(len(self.provider.requests), 1)

    def test_uncertain_probe_is_journaled_and_waits_for_a_fresh_poll(self):
        view = checked()
        self.api.answers.append(requests.Timeout())
        self.assertEqual(self.play(view), ["d4e4"])
        self.assertEqual(self.memory.tried_actions(GAME["game_id"], "white:3"), {"d4e4"})
        self.assertEqual(self.provider.requests, [])
        self.assertEqual(len(self.api.calls), 1)

    def test_game_ending_during_probe_refresh_stops_all_attempts(self):
        self.api.answers.append(REFUSAL)
        self.assertEqual(self.play(checked(), {"state": "completed"}), ["d4e4"])
        self.assertEqual(self.provider.requests, [])

    def test_refresh_with_little_model_time_skips_the_second_probe(self):
        view = checked()
        first = refuse(view, "d4e4")
        original = self.api.get

        def slow_refresh(*args, **kwargs):
            self.now = self.player.budget.model_until - 8
            return original(*args, **kwargs)

        self.api.get = slow_refresh
        self.api.answers.extend([REFUSAL, {"move_done": True}])
        self.assertEqual(self.play(view, first, first), ["d4e4", "d4d5"])
        request, = self.provider.requests
        self.assertEqual(request["context"]["decision_budget_seconds"], 8)
        self.assertIn("d4c4", request["context"]["available_attempts"])
