import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import chess
import requests

from bot import Player
from endgame import connected_major_attacks
from memory import MemoryStore
from play import fallback_rank
from rules import SUPPORTED_VARIANTS
from test_mating_followups import followup
from test_pawn_probes import refuse
from test_player import GAME, FakeAPI, FakeProvider


def position(
    board="8/8/8/8/3Q4/2B5/3Q4/5K2", slide="g2d2", actions=("d4b4", "d4g7", "d2g2", "c3b4"),
    *, side="white", count=3, **kwargs,
):
    view = followup(board, slide, "", actions, side=side, **kwargs)
    view["referee_turns"][0][side][0]["message"] = "Move attempt — Move complete"
    opponent = "black" if side == "white" else "white"
    view["material_summary"][opponent]["pieces_remaining"] = count
    return view


def advice(view):
    return connected_major_attacks(view, fallback_rank(view, set()))


class ConnectedMajorTests(unittest.TestCase):
    def test_compare_the_guarding_queen_and_show_possible_stalemate(self):
        result = advice(position())
        self.assertEqual(result["last_slide"], "g2d2")
        self.assertIn("Hidden defenders", result["assumption"])
        self.assertEqual(result["king_destinations_tested"], 21)
        first, other = result["moves"]
        self.assertEqual(first["attempt"], "d4b4")
        self.assertEqual(first["mates_on"], ["b1", "a3", "b3"])
        self.assertTrue(first["supported"])
        self.assertEqual(other["stalemates_on"], ["b1", "e8"])
        self.assertFalse(connected_major_attacks(position(), ["ask_any", "d2g2", "c3b4"]))

    def test_the_partner_can_be_a_rook(self):
        view = position("8/8/8/8/8/4q2k/4r2q/8", "g5e3", ("e2e1", "e3g5", "e2d2"), side="black", count=4)
        move, = advice(view)["moves"]
        self.assertEqual(move["attempt"], "e2e1")
        self.assertIn("d1", move["mates_on"])
        board = chess.Board("8/4PP2/8/8/8/3Qq2k/4r2q/3K4 b - - 2 2")
        board.push_uci(move["attempt"])
        self.assertTrue(board.is_checkmate())

    def test_one_step_needs_no_intervening_square(self):
        view = position("8/8/8/8/6r1/k7/6q1/2n5", "g7g4", ("g2h3", "g4g7", "c1d3"), side="black", count=2)
        move, = advice(view)["moves"]
        self.assertFalse(move["supported"])
        self.assertEqual(move["mates_on"], ["h5", "h6", "h7", "h8"])
        board = chess.Board("8/8/7K/8/4P1r1/k7/6q1/2n5 b - - 2 2")
        board.push_uci(move["attempt"])
        self.assertTrue(board.is_checkmate())
        long_slide = position("8/1r1r4/8/8/8/8/2q4q/3k4", "d2h2", ("c2c8",), side="black")
        self.assertFalse(advice(long_slide))

    def test_leave_a_partner_covering_the_edge_king_alone(self):
        view = position("8/3r4/8/8/3q3k/8/8/8", "e7d7", ("d4g7",), side="black")
        self.assertFalse(advice(view))

    def test_require_multiple_king_squares_and_distinct_coverage(self):
        self.assertFalse(advice(position(actions=("d4d3", "d4d7"))))
        view = position("8/8/5q2/7k/8/2q5/8/8", "a5c3", ("f6f3", "f6g7", "f6e5", "c3a5"), side="black")
        moves = advice(view)["moves"]
        self.assertEqual(len(moves), 3)
        seen = set()
        for move in moves:
            self.assertGreaterEqual(len(move["mates_on"]), 2)
            self.assertTrue(set(move["mates_on"]) - seen)
            seen.update(move["mates_on"])

    def test_require_a_quiet_major_slide_and_a_quiet_reply(self):
        for edit in ({"kind": "capture"}, {"move_uci": ""}, {"message": "Move complete · Check on file"}):
            view = position()
            view["referee_turns"][0]["white"][0].update(edit)
            self.assertFalse(advice(view))
        for msg in ("Opponent move — Move complete · Check on file", "Opponent move — Capture done at B3"):
            view = position()
            view["referee_turns"][0]["black"][0]["message"] = msg
            self.assertFalse(advice(view))
        self.assertFalse(advice(position(slide="a1c3")))
        self.assertFalse(advice(position(board="8/8/8/8/3Q4/2BP4/3Q4/5K2")))

    def test_material_and_rules(self):
        for variant in SUPPORTED_VARIANTS:
            self.assertEqual(bool(advice(position(variant=variant))), variant not in {"rand", "crazykrieg"})
        for count in (None, 1, 2, 3, 4, 5):
            self.assertEqual(bool(advice(position(count=count))), count in (2, 3, 4))


class ConnectedMajorLoopTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.api = FakeAPI([], [{"move_done": True}])
        self.provider = FakeProvider()
        self.player = Player(
            {**GAME, "rule_variant": "berkeley"}, self.api, MemoryStore(Path(folder.name) / "db.sqlite3"),
            self.provider, now=lambda: 100,
        )

    def run_turn(self, view):
        self.player.play(view, 100, threading.Event())
        return [call[2]["uci"] for call in self.api.calls if call[0] == "POST"]

    def test_reversing_the_slide_is_still_a_valid_model_choice(self):
        view = position()
        self.provider.responses.append({"attempts": ["d2g2"], "hypotheses": [], "rationale": "Return."})
        self.api.states.append(view)
        self.assertEqual(self.run_turn(view), ["d2g2"])
        request, = self.provider.requests
        context = request["context"]
        self.assertEqual(context["connected_major_attacks"], advice(view))
        self.assertEqual(context["available_attempts"], fallback_rank(view, set()))
        self.assertNotIn("b2b1", str(context))
        self.assertEqual(request["deadline"], self.player.budget.model_until)

    def test_refusal_clears_advice_and_preserves_fallback_and_deadline(self):
        view = position("8/8/8/8/4K3/8/Q6R/8", "h4h2", ("a2g2", "a2f2", "h2h4", "e4d4"))
        self.provider.responses.append({"attempts": ["a2g2"], "hypotheses": [], "rationale": "Try the attack."})
        self.api.states.extend([view, refuse(view, "a2g2")])
        self.api.answers.insert(0, {"move_done": False, "announcement": "ILLEGAL_MOVE"})
        self.assertEqual(self.run_turn(view), ["a2g2", "e4d4"])
        first, second = self.provider.requests
        self.assertIn("connected_major_attacks", first["context"])
        self.assertNotIn("connected_major_attacks", second["context"])
        self.assertNotIn("a2g2", second["context"]["available_attempts"])
        self.assertEqual(first["deadline"], second["deadline"])

    def test_existing_mating_followups_take_priority(self):
        with patch("bot.connected_major_attacks") as comparison:
            self.assertEqual(self.run_turn(followup()), ["c3g7"])
        comparison.assert_not_called()
        self.assertIn("mating_followups", self.provider.requests[0]["context"])

    def test_uncertain_submission_does_not_try_the_partner(self):
        self.api.answers = [requests.Timeout()]
        self.assertEqual(self.run_turn(position()), ["c3b4"])
        self.assertEqual(len(self.provider.requests), 1)

    def test_short_clock_skips_the_comparison_and_the_model(self):
        with patch("bot.connected_major_attacks") as comparison:
            self.assertEqual(self.run_turn(position(remaining=0.8)), ["c3b4"])
        comparison.assert_not_called()
        self.assertEqual(self.provider.requests, [])
