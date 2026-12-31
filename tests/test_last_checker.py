import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import chess
import requests

from bot import Player
from endgame import last_checker_capture
from memory import MemoryStore
from play import project
from rules import SUPPORTED_VARIANTS
from test_pawn_probes import refuse
from test_player import GAME, FakeAPI, FakeProvider, state


def checked(fen="8/8/8/8/3K4/8/8/4Q3", check="Check on rank", remaining=1500):
    live = state(remaining=remaining, actions=("d4d5", "d4e4", "d4c4"), ask=False)
    live.update(
        your_fen=fen,
        material_summary={"white": {"pieces_remaining": 2}, "black": {"pieces_remaining": 2}},
        referee_turns=[{"turn": 1, "white": [], "black": [{
            "actor": "opponent", "kind": "move", "message": f"Opponent move — Move complete · {check}",
            "move_uci": "e7e4",
        }]}, {"turn": 2, "white": [], "black": []}],
    )
    return project(live, "white", "cincinnati")


class LastCheckerTests(unittest.TestCase):
    def test_same_target_can_stalemate_with_one_capturer_and_leave_play_with_another(self):
        view = checked("1K4N1/6R1/8/8/8/8/Q7/8")
        self.assertIsNone(last_checker_capture(view, ["b8a8"]))
        self.assertEqual(last_checker_capture(view, ["b8a8", "a2a8"]), "a2a8")
        for action, drawn in [("b8a8", True), ("a2a8", False)]:
            board = chess.Board("rK4N1/6R1/8/8/8/8/Q7/7k w - - 0 1")
            board.push_uci(action)
            self.assertEqual(board.is_stalemate(), drawn)

    def test_diagonal_check_can_come_from_a_pawn_and_allow_a_quiet_retreat(self):
        view = checked(check="Check on long diagonal")
        self.assertIsNone(last_checker_capture(view, ["d4c3", "d4d5"]))
        self.assertEqual(last_checker_capture(view, ["d4c3", "d4e5"]), "d4e5")
        view = checked("4R3/5B2/8/6B1/8/4K1Q1/8/8", "Check on short diagonal")
        self.assertEqual(last_checker_capture(view, ["g5f4", "g3f4"]), "g3f4")

    def test_skip_an_interposition_and_keep_the_last_queen_defended(self):
        view = checked("8/8/8/8/1K6/8/8/3Q4", "Check on file")
        self.assertIsNone(last_checker_capture(view, ["d1b3", "d1b1"]))
        view = checked("8/8/8/8/1K6/N7/8/3Q4", "Check on file")
        self.assertEqual(last_checker_capture(view, ["ask_any", "d1b3", "d1b1"]), "d1b1")

    def test_both_knight_announcements_and_black_to_move(self):
        for check in ("Check by knight", "Knight check"):
            view = checked("8/2Q5/3K4/8/8/8/8/8", check)
            self.assertEqual(last_checker_capture(view, ["c7c8"]), "c7c8")
            view.update(turn="black", your_color="black", move_number=4,
                        your_fen="8/8/8/8/8/3k4/2q5/8 b - - 0 1")
            view["referee_turns"][-1]["white"] = view["referee_turns"][0]["black"]
            self.assertEqual(last_checker_capture(view, ["c2c1"]), "c2c1")

    def test_require_a_single_fresh_check_and_sufficient_material(self):
        for check in ("No pawn captures", "Double check · Check on rank", "Check from behind"):
            self.assertIsNone(last_checker_capture(checked(check=check), ["d4e4"]))
        self.assertIsNone(last_checker_capture(checked("8/8/8/8/3K4/8/8/4B3"), ["d4e4"]))
        view = checked()
        view["move_number"] += 2
        self.assertIsNone(last_checker_capture(view, ["d4e4"]))
        for count in (1, 3, None):
            view = checked()
            view["material_summary"]["black"]["pieces_remaining"] = count
            self.assertIsNone(last_checker_capture(view, ["d4e4"]))

    def test_skip_drops_and_stalemate_wins(self):
        for variant in SUPPORTED_VARIANTS:
            view = {**checked(), "rule_variant": variant}
            expected = None if variant in {"crazykrieg", "rand"} else "d4e4"
            self.assertEqual(last_checker_capture(view, ["d4e4"]), expected)


class LastCheckerLoopTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.memory = MemoryStore(Path(directory.name) / "test.sqlite3")
        self.provider = FakeProvider({"attempts": ["d4d5"], "hypotheses": [], "rationale": "Step away."})
        self.api = FakeAPI([], [])
        self.player = Player({**GAME, "rule_variant": "cincinnati"}, self.api, self.memory, self.provider,
                             now=lambda: 100)

    def play(self, view):
        self.player.play(view, 100, threading.Event())
        return [call[2]["uci"] for call in self.api.calls if call[0] == "POST"]

    def test_capture_before_requesting_a_plan(self):
        self.api.answers.append({"move_done": True})
        self.assertEqual(self.play(checked()), ["d4e4"])
        self.assertEqual(self.provider.requests, [])
        decision = self.memory.review_context(GAME["game_id"])[-1]["decision"]
        self.assertEqual(decision["reason"], "checker_capture_probe")

    def test_one_public_refusal_then_plan_under_the_same_deadline(self):
        view = checked()
        refreshed = refuse(view, "d4e4")
        self.api.states.extend([refreshed, refreshed])
        self.api.answers.extend([{"move_done": False, "announcement": "ILLEGAL_MOVE"}, {"move_done": True}])
        self.assertEqual(self.play(view), ["d4e4", "d4d5"])
        request, = self.provider.requests
        self.assertEqual(request["deadline"], self.player.budget.model_until)
        self.assertCountEqual(request["context"]["available_attempts"], ["d4c4", "d4d5"])
        self.assertNotIn("e7e4", str(request["context"]))

    def test_skip_probe_with_tight_budget(self):
        view = checked(remaining=90)
        self.api.states.append(view)
        self.api.answers.append({"move_done": True})
        self.assertEqual(self.play(view), ["d4d5"])
        self.assertEqual(len(self.provider.requests), 1)

    def test_uncertain_submission_stops_and_suppresses_another_probe_on_repoll(self):
        view = checked()
        self.api.answers.append(requests.Timeout())
        self.assertEqual(self.play(view), ["d4e4"])
        self.assertEqual(len(self.api.calls), 1)
        self.assertEqual(self.provider.requests, [])
        self.api.states.append(view)
        self.api.answers.append({"move_done": True})
        self.assertEqual(self.play(view), ["d4e4", "d4d5"])
        request, = self.provider.requests
        self.assertNotIn("d4e4", request["context"]["available_attempts"])
