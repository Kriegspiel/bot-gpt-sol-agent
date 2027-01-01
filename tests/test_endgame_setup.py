import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import chess
import requests

from bot import Player
from endgame import KingPlan, king_plan
from memory import MemoryStore
from rules import SUPPORTED_VARIANTS
from test_endgame import ending
from test_player import GAME, FakeAPI, FakeProvider


def position(actions=("e8e7",), **kwargs):
    view = ending(actions=actions, **kwargs)
    view.update(your_fen="4R3/8/8/8/8/6Q1/2K5/8 w - - 0 1", referee_turns=[])
    view["material_summary"]["white"]["pieces_remaining"] = 3
    return view


def search(view, squares, *, refused=None, now=lambda: 0, until=1.0):
    known = frozenset(map(chess.parse_square, squares.split()))
    previous = KingPlan(view["move_number"], known, [], None)
    return king_plan(view, view["allowed_moves"], refused or set(), previous, setup_until=until, now=now)


def mating_replies(view, square, action):
    board = chess.Board(view["your_fen"])
    board.set_piece_at(chess.parse_square(square), chess.Piece(chess.KING, not board.turn))
    board.push_uci(action)
    replies = []
    for reply in list(board.legal_moves):
        board.push(reply)
        mates = set()
        for finish in list(board.legal_moves):
            board.push(finish)
            if board.is_checkmate():
                mates.add(finish.uci())
            board.pop()
        replies.append(mates)
        board.pop()
    return replies


class MateSetupTests(unittest.TestCase):
    def test_same_finish_after_all_replies_for_both_colors(self):
        white = position()
        black = position(("c4e2",))
        black.update(your_color="black", turn="black", move_number=32,
                     your_fen="4k3/5r2/8/8/2q5/8/8/8 b - - 0 1")
        black["material_summary"] = {"black": {"pieces_remaining": 3}, "white": {"pieces_remaining": 1}}
        for view, squares, finish in ((white, "a1 a2", "e7a7"), (black, "a1 b1", "f7f1")):
            result = search(view, squares)
            self.assertEqual(result.mate_in, 2)
            self.assertEqual(result.attempts, view["allowed_moves"])
            for square in squares.split():
                replies = mating_replies(view, square, result.attempts[0])
                self.assertTrue(replies)
                self.assertTrue(all(finish in mates for mates in replies))

    def test_a_setup_may_mate_immediately_in_one_position(self):
        view = position(("g5h6",))
        view["your_fen"] = "K7/8/8/6Q1/8/8/6R1/8 w - - 0 1"
        self.assertEqual(search(view, "a1 h8").mate_in, 2)
        self.assertEqual(search(view, "h8").mate_in, 1)
        self.assertEqual(search(view, "a1").mate_in, 2)

    def test_separate_wins_do_not_prove_a_common_finish(self):
        for squares, action in (("a1 h6", "e8e7"), ("b4", "e8e5")):
            view = position((action,))
            replies = [mates for square in squares.split() for mates in mating_replies(view, square, action)]
            self.assertTrue(all(replies))
            self.assertFalse(set.intersection(*replies))
            self.assertIsNone(search(view, squares).mate_in)

    def test_skip_stalemate_capture_and_unavailable_rights(self):
        stale = ending(actions=("g6f7",))
        self.assertIsNone(search(stale, "h8").mate_in)
        exposed = position(("e8a8",))
        self.assertIsNone(search(exposed, "b7").mate_in)
        castle = position(("e1g1",))
        castle["your_fen"] = "8/8/8/8/8/6Q1/8/4K2R w - - 0 1"
        self.assertIsNone(search(castle, "a1").mate_in)

    def test_limit_locations_and_never_expand_after_a_refusal(self):
        with patch("endgame._common_finish") as verify:
            self.assertIsNone(search(position(), "a1 a2 h6 f7 d4").mate_in)
            self.assertIsNone(search(position(), "a1", refused={"c2b1"}).mate_in)
        verify.assert_not_called()

    def test_only_standard_lone_king_endings(self):
        for variant in SUPPORTED_VARIANTS:
            view = position(variant=variant)
            result = search(view, "a1")
            if variant in ("rand", "crazykrieg"):
                self.assertIsNone(result)
            else:
                self.assertEqual(result.mate_in, 2)
            view["material_summary"]["black"]["pieces_remaining"] = 2
            self.assertIsNone(search(view, "a1"))

    def test_timeout_keeps_the_entire_original_order(self):
        view = position(("e8e7", "e8e6", "e8e5"))
        expected = search(view, "a1 a2", until=None)
        self.assertIsNone(expected.mate_in)
        self.assertEqual(search(view, "a1 a2", until=0), expected)
        for limit, elapsed in ((1.0, 0.051), (0.01, 0.011)):
            # Expire partway through checking possible finishing moves.
            now = Mock(side_effect=[0.0] * 6 + [elapsed] * 20)
            self.assertEqual(search(view, "a1 a2", until=limit, now=now), expected)
            self.assertGreater(now.call_count, 6)


class MateSetupLoopTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.memory = MemoryStore(Path(folder.name) / "db")
        self.provider = FakeProvider()
        self.api = FakeAPI([], [{"move_done": True}])
        self.player = Player({**GAME, "rule_variant": "wild16"}, self.api, self.memory, self.provider, now=lambda: 100)
        self.player.king_plan = KingPlan(31, frozenset([chess.A1]), [], None)

    def play(self, view):
        self.player.play(view, 100, threading.Event())
        return [c[2]["uci"] for c in self.api.calls if c[0] == "POST"]

    def test_multiple_immediate_mates_take_precedence_without_inference(self):
        view = position(("e8e7", "g3a3", "e8a8"))
        with patch("endgame._common_finish") as verify:
            moves = self.play(view)
        verify.assert_not_called()
        self.assertIn(moves[0], {"g3a3", "e8a8"})
        self.assertEqual(self.player.king_plan.mate_in, 1)
        self.assertEqual(self.provider.requests, [])

    def test_log_first_move_only_and_recheck_the_next_projection(self):
        self.player.king_plan = KingPlan(31, frozenset([chess.A2]), [], None)
        self.assertEqual(self.play(position()), ["e8e7"])
        receipt = self.memory.review_context(GAME["game_id"])[-1]
        self.assertEqual(receipt["decision"]["reason"], "mate_within_two_moves")
        self.assertEqual(self.provider.requests, [])
        self.assertEqual(self.player.king_plan.attempts, ["e8e7"])
        # A newly offered, different mate must be selected from the next projection.
        next_view = position(("g3a3",))
        next_view.update(
            move_number=33, your_fen="8/4R3/8/8/8/6Q1/2K5/8 w - - 0 1",
            referee_turns=[{"turn": 16, "white": [
                {"kind": "move", "actor": "self", "message": "Move attempt — Move complete", "move_uci": "e8e7"},
            ], "black": [{"kind": "move", "actor": "opponent", "message": "Opponent move — Move complete"}]}],
        )
        self.api.answers.append({"move_done": True})
        self.assertEqual(self.play(next_view), ["e8e7", "g3a3"])
        self.assertEqual(self.player.king_plan.squares, {chess.A1})
        self.assertEqual(self.player.king_plan.mate_in, 1)
        self.assertEqual(self.provider.requests, [])

    def test_pending_submission_excludes_setup_and_is_not_retried(self):
        self.api.answers = [requests.Timeout(), {"move_done": True}]
        view = position(("e8e7", "e8e6"))
        first, = self.play(view)
        self.assertEqual(self.provider.requests, [])
        with patch("endgame._common_finish") as verify:
            actions = self.play(view)
        self.assertEqual(len(actions), 2)
        self.assertNotEqual(actions[-1], first)
        verify.assert_not_called()
        self.assertEqual(len(self.provider.requests), 1)

    def test_short_clock_reserves_submission_time(self):
        with patch("endgame._common_finish") as verify:
            self.assertEqual(self.play(position(remaining=1)), ["e8e7"])
        verify.assert_not_called()
        self.assertIsNone(self.player.king_plan.mate_in)
        self.assertEqual(self.provider.requests, [])
