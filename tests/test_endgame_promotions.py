import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import chess

from bot import Player
from endgame import KingPlan
from memory import MemoryStore
from rules import SUPPORTED_VARIANTS
from test_endgame import ending, plan
from test_player import GAME, FakeAPI, FakeProvider


def promotion(
    layout="8/P7/8/7K/8/6P1/8/4Q3", push="a7a8", *, side="white", other=(), variant="wild16", remaining=1000,
):
    view = ending(actions=[push + piece for piece in "qrbn"] + list(other), variant=variant, remaining=remaining)
    view.update(your_fen=f"{layout} {side[0]} - - 0 1", turn=side, your_color=side, referee_turns=[])
    view["move_number"] += int(side == "black")
    view["material_summary"] = {
        side: {"pieces_remaining": len(chess.Board(layout).piece_map())},
        "black" if side == "white" else "white": {"pieces_remaining": 1},
    }
    return view


class PromotionTests(unittest.TestCase):
    def test_fallback_compares_the_same_pawn_on_both_sides(self):
        black = promotion("2k5/8/p7/8/8/p7/4p3/8", "e2e1", side="black")
        for view, push in ((promotion(), "a7a8"), (black, "e2e1")):
            result = plan(view)
            self.assertEqual(result.attempts[0], push + "q")
            self.assertCountEqual(result.attempts, view["allowed_moves"])
            self.assertIsNone(result.mate_in)
            comparison = result.hint()["promotion_comparison"]
            board = chess.Board(view["your_fen"])
            totals = {push + "q": 0, push + "b": 0}
            legal = capturable = 0
            for square in result.squares:
                board.set_piece_at(square, chess.Piece(chess.KING, not board.turn))
                replies = []
                for action in totals:
                    move = chess.Move.from_uci(action)
                    if board.is_legal(move):
                        board.push(move)
                        self.assertFalse(board.is_stalemate())
                        replies.append(set(board.legal_moves))
                        totals[action] += len(replies[-1])
                        board.pop()
                board.remove_piece_at(square)
                if replies:
                    queen, bishop = replies
                    self.assertLessEqual(queen, bishop)
                    takes = chess.Move(square, move.to_square)
                    self.assertEqual(takes in queen, takes in bishop)
                    legal += 1
                    capturable += takes in queen
            self.assertEqual(comparison["total_king_replies"], totals)
            self.assertLess(totals[push + "q"], totals[push + "b"])
            self.assertEqual(comparison["legal_locations"], legal)
            self.assertGreater(capturable, 0)
            self.assertEqual(comparison["king_can_take_either"], capturable)

    def test_filter_both_dead_promotions_even_if_they_give_check(self):
        view = promotion("K7/4P3/8/8/8/8/8/8", "e7e8", other=("a8a7",))
        result = plan(view)
        self.assertCountEqual(result.attempts, ["a8a7", "e7e8q", "e7e8r"])
        self.assertNotIn("promotion_comparison", result.hint())
        for action, king in (("e7e8b", chess.A4), ("e7e8n", chess.F6)):
            board = chess.Board(view["your_fen"])
            board.set_piece_at(king, chess.Piece(chess.KING, chess.BLACK))
            board.push_uci(action)
            self.assertTrue(board.is_check())
            self.assertTrue(board.is_insufficient_material())

    def test_keep_an_available_draw_when_no_safe_move_covers_the_king(self):
        view = promotion("K7/4P3/8/8/8/8/8/8", "e7e8")
        view["allowed_moves"] = ["e7e8b", "e7e8n"]
        self.assertCountEqual(plan(view).attempts, view["allowed_moves"])

    def test_a_second_bishop_needs_the_opposite_square_color(self):
        for back_rank, viable in (("B7", False), ("1B6", True)):
            view = promotion(f"5K2/7P/8/8/8/8/8/{back_rank}", "h7h8", other=("f8e7",))
            known = KingPlan(view["move_number"], frozenset([chess.E3]), [], None)
            result = plan(view, previous=known)
            self.assertEqual(result.squares, {chess.E3})
            self.assertEqual("h7h8b" in result.attempts, viable)
            self.assertIn("h7h8n", result.attempts)

    def test_keep_rook_underpromotion_when_a_queen_can_stalemate(self):
        view = promotion("8/5p2/8/8/8/7k/2p5/8", "c2c1", side="black", other=("h3h4",))
        result = plan(view)
        self.assertEqual(result.attempts[0], "c2c1r")
        self.assertNotIn("c2c1q", result.attempts)
        self.assertIn("c2c1n", result.attempts)
        self.assertNotIn("promotion_comparison", result.hint())

    def test_never_add_a_missing_queen_or_promote_into_certain_capture(self):
        view = promotion()
        known = KingPlan(view["move_number"], frozenset([chess.B7]), [], None)
        self.assertNotIn("promotion_comparison", plan(view, previous=known).hint())
        view["allowed_moves"].remove("a7a8q")
        result = plan(view)
        self.assertNotIn("a7a8q", result.attempts)
        self.assertNotIn("promotion_comparison", result.hint())

    def test_confirmed_refusal_excludes_the_whole_blocked_square(self):
        view = promotion(other=("h5h4",))
        result = plan(view, refused={"a7a8q"})
        self.assertEqual(result.squares, {chess.A8})
        self.assertEqual(result.attempts, ["h5h4"])
        self.assertNotIn("promotion_comparison", result.hint())

    def test_skip_reserves_rand_and_a_second_opposing_unit(self):
        for variant in SUPPORTED_VARIANTS:
            view = promotion(variant=variant)
            result = plan(view)
            if variant in {"rand", "crazykrieg"}:
                self.assertIsNone(result)
            else:
                self.assertIn("promotion_comparison", result.hint())
            view["material_summary"]["black"]["pieces_remaining"] = 2
            self.assertIsNone(plan(view))


class PromotionLoopTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.provider = FakeProvider()
        self.api = FakeAPI([], [{"move_done": True}])
        memory = MemoryStore(Path(folder.name) / "db.sqlite3")
        self.player = Player({**GAME, "rule_variant": "wild16"}, self.api, memory, self.provider, now=lambda: 100)

    def play(self, view, choice=None):
        if choice:
            self.provider.responses.append({"attempts": [choice], "hypotheses": [], "rationale": ""})
            self.api.states.append(view)
        self.player.play(view, 100, threading.Event())
        action, = [call[2]["uci"] for call in self.api.calls if call[0] == "POST"]
        return action

    def test_unavailable_model_falls_back_to_the_queen(self):
        self.assertEqual(self.play(promotion()), "a7a8q")
        request, = self.provider.requests
        evidence = request["context"]["opponent_king_hypotheses"]
        self.assertIn("promotion_comparison", evidence)
        self.assertNotIn("possible_squares", evidence)
        self.assertEqual(request["deadline"], self.player.budget.model_until)

    def test_model_can_still_choose_a_viable_bishop(self):
        self.assertEqual(self.play(promotion(), "a7a8b"), "a7a8b")
        self.assertEqual(len(self.provider.requests), 1)

    def test_model_cannot_restore_an_immediate_material_draw(self):
        view = promotion("K7/4P3/8/8/8/8/8/8", "e7e8", other=("a8a7",))
        self.assertNotIn(self.play(view, "e7e8b"), ("e7e8b", "e7e8n"))
        request, = self.provider.requests
        self.assertNotIn("e7e8b", request["context"]["available_attempts"])

    def test_short_clock_skips_both_inference_and_analysis(self):
        with patch("bot.king_plan") as search:
            self.assertEqual(self.play(promotion(remaining=0.8)), "a7a8q")
        search.assert_not_called()
        self.assertFalse(self.provider.requests)
