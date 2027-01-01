import threading
import unittest
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import chess
import requests

from bot import Player
from endgame import KingPlan, king_plan
from memory import MemoryStore
from play import fallback_rank
from rules import SUPPORTED_VARIANTS
from test_endgame import ending
from test_endgame_setup import search
from test_player import GAME, FakeAPI, FakeProvider


SQUARES = "a7 a8 c8"


def position(actions=("b3c4", "d6c6"), **kwargs):
    view = ending(actions=actions, **kwargs)
    view.update(your_fen="8/8/3Q4/8/8/1K6/8/8 w - - 0 1", referee_turns=[])
    return view


class ReplyComparisonTests(unittest.TestCase):
    def test_count_distinct_destinations_per_announcement(self):
        plan = search(position(), SQUARES)
        self.assertIsNone(plan.mate_in)
        self.assertEqual(plan.attempts, ["d6c6", "b3c4"])
        hint = plan.hint()["reply_comparison"]
        # A quiet king step permits five replies across three origins.
        # Several land on the same square. A queen slide instead reveals
        # which of the three origins the king occupied before its reply.
        self.assertEqual(hint["total_king_replies"], {"d6c6": 5, "b3c4": 5})
        self.assertEqual(hint["possible_after_reply"], {
            "b3c4": {"quiet": 3},
            "d6c6": {"quiet": 1, "Check on long diagonal": 2, "Check on file": 2},
        })

    def test_forecast_matches_next_player_view(self):
        plan = search(position(), SQUARES)
        for suffix, destinations in (
            ("", "b8"), (" · Check on long diagonal", "a7 b8"), (" · Check on file", "b8 d8"),
        ):
            view = position(["c6f6", "b3c4"])
            view.update(move_number=33, your_fen="8/8/2Q5/8/8/1K6/8/8 w - - 0 1", referee_turns=[{
                "turn": 16,
                "white": [{"kind": "move", "actor": "self", "move_uci": "d6c6",
                           "message": "Move attempt — Move complete" + suffix}],
                "black": [{"kind": "move", "actor": "opponent", "message": "Opponent move — Move complete"}],
            }])
            later = king_plan(view, view["allowed_moves"], set(), plan)
            self.assertEqual(later.squares, set(map(chess.parse_square, destinations.split())))

    def test_preserve_order_of_all_other_moves(self):
        view = position(["b3c4", "d6b4", "d6c6", "d6f8"])
        result = search(view, SQUARES)
        self.assertEqual(result.attempts, ["d6c6", "b3c4", "d6b4", "d6f8"])
        self.assertEqual(set(result.reply_comparison["possible_after_reply"]), {"d6c6", "b3c4"})

    def test_black_comparison_can_allow_more_legal_replies(self):
        view = position(["f5h7", "f5g6"])
        view.update(your_fen="8/8/8/5q1k/8/8/8/8 b - - 0 1", move_number=32, your_color="black", turn="black",
                    material_summary={"white": {"pieces_remaining": 1}, "black": {"pieces_remaining": 2}})
        result = search(view, "a6 a7 a8 b6 b7 b8 c6 c7 d6 d8 e7 e8")
        self.assertEqual(result.attempts, ["f5g6", "f5h7"])
        self.assertEqual(result.reply_comparison["total_king_replies"], {"f5g6": 54, "f5h7": 47})
        self.assertEqual(result.reply_comparison["possible_after_reply"]["f5g6"],
                         {"quiet": 10, "Check on rank": 10, "Check on short diagonal": 4})

    def test_rook_compares_quiet_reply_and_rank_check(self):
        view = position(["e2f2", "e2e1"], variant="cincinnati")
        view["your_fen"] = "8/8/8/8/8/5K2/4R3/8 w - - 0 1"
        result = search(view, "h3 h1 g1")
        self.assertEqual(result.attempts, ["e2e1", "e2f2"])
        self.assertEqual(result.reply_comparison["possible_after_reply"],
                         {"e2e1": {"quiet": 2, "Check on rank": 1}, "e2f2": {"quiet": 3}})

    def test_require_strict_reduction_for_every_notice(self):
        result = search(position(["b3c4", "d6d5"]), SQUARES)
        self.assertEqual(result.attempts[0], "b3c4")
        self.assertNotIn("reply_comparison", result.hint())
        self.assertIsNone(search(position(["b3c4"]), SQUARES).reply_comparison)
        self.assertIsNone(search(position(), "a7").reply_comparison)

    def test_reject_unsafe_or_unavailable_alternatives(self):
        for move in ("d6b6", "d6c7", "d6d8", "d6a6"):
            result = search(position(["b3c4", move]), SQUARES)
            self.assertIsNone(result.reply_comparison)
            self.assertEqual(result.attempts[0], "b3c4")

    def test_keep_mating_choices_and_skip_after_refusals(self):
        winner = search(ending(), "h8")
        self.assertEqual(winner.mate_in, 1)
        self.assertIsNone(winner.reply_comparison)
        narrowed = search(position(["b3c4", "d6c6", "d6d1"]), "a5 b5 c8", refused={"b3a4"})
        self.assertEqual(narrowed.squares, {chess.A5, chess.B5})
        self.assertIsNone(narrowed.reply_comparison)
        view = position()
        view["your_fen"] = "8/8/3Q4/8/8/1K6/7P/8 w - - 0 1"
        self.assertIsNone(search(view, SQUARES).reply_comparison)

    def test_respect_stalemate_and_drop_variants(self):
        for rule in SUPPORTED_VARIANTS:
            view = position(variant=rule)
            result = search(view, SQUARES)
            if rule in ("rand", "crazykrieg"):
                self.assertIsNone(result)
            else:
                self.assertEqual(result.attempts[0], "d6c6")
                self.assertIsNotNone(result.reply_comparison)


class ReplyComparisonLoopTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.memory = MemoryStore(Path(folder.name) / "db.sqlite3")
        self.provider = FakeProvider()
        self.api = FakeAPI([], [{"move_done": True}])
        self.player = Player({**GAME, "rule_variant": "wild16"}, self.api, self.memory, self.provider,
                             now=lambda: 100)
        self.player.king_plan = KingPlan(31, frozenset(map(chess.parse_square, SQUARES.split())), [], None)

    def play(self, view):
        self.player.play(view, 100, threading.Event())
        return [r[2]["uci"] for r in self.api.calls if r[0] == "POST"]

    def test_comparison_does_not_override_model(self):
        view = position()
        self.api.states.append(view)
        self.provider.responses.append({"attempts": ["b3c4"], "hypotheses": [], "rationale": "Approach."})
        self.assertEqual(self.play(view), ["b3c4"])
        request, = self.provider.requests
        context = request["context"]
        self.assertEqual(request["deadline"], self.player.budget.model_until)
        self.assertCountEqual(context["available_attempts"], view["allowed_moves"])
        self.assertIn("reply_comparison", context["opponent_king_hypotheses"])

    def test_timeout_fallback_after_refresh_uses_new_order(self):
        view = position()
        self.api.states.append(view)
        failed = Future()
        failed.set_exception(TimeoutError())
        self.provider.responses = [failed]
        self.assertEqual(self.play(view), ["d6c6"])
        self.assertEqual(len(self.provider.requests), 1)
        self.assertEqual(self.memory.review_context(GAME["game_id"])[-1]["decision"]["source"], "fallback")

    def test_short_clock_skips_search_and_inference(self):
        view = position(remaining=0.8)
        with patch("bot.king_plan") as search_plan:
            self.assertEqual(self.play(view), [fallback_rank(view, set())[0]])
        search_plan.assert_not_called()
        self.assertEqual(self.provider.requests, [])

    def test_uncertain_submission_stops_and_cannot_repeat(self):
        view = position(remaining=3)
        self.api.answers.insert(0, requests.Timeout())
        self.assertEqual(self.play(view), ["d6c6"])
        self.assertEqual(self.play(view), ["d6c6", "b3c4"])
        self.assertEqual(self.provider.requests, [])
