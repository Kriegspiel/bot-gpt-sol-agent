import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import chess

from bot import Player
from memory import MemoryStore
from play import TurnBudget, fallback_rank
from rules import SUPPORTED_VARIANTS
from test_mating_followups import earlier_push, followup, hint
from test_pawn_probes import refuse
from test_player import GAME, FakeAPI, FakeProvider


def quiet(view, action):
    """Append our quiet move and the opposing reply to the projected scoresheet."""
    side = view["your_color"]
    opponent = "black" if side == "white" else "white"
    turns = view["referee_turns"]
    turns[-1][side].append({
        "kind": "move", "message": "Move attempt — Move complete", "actor": "self", "move_uci": action,
    })
    turns.append({"turn": len(turns) + 1, "white": [], "black": []})
    turns[-2 if side == "white" else -1][opponent].append({
        "kind": "move", "message": "Opponent move — Move complete", "actor": "opponent",
    })
    view["move_number"] += 2
    return view


def bishop_net(*, promotion=False, variant="berkeley", remaining=900):
    board = "8/" + ("P7" if promotion else "8") + "/8/2Q5/2Q1B3/8/5K1P/5N2"
    actions = ["e4d3", "e4g2", "f1e3"]
    if promotion:
        actions.append("a7a8q")
    view = followup(board, "b7e4", "Check on long diagonal", actions, variant=variant, remaining=remaining)
    return quiet(earlier_push(view, "h2h4"), "b4c5")


def knight_net():
    view = followup(
        "8/p7/4p3/8/6q1/3k4/2n5/8", "d4c2", "Check on long diagonal", ("e6e5", "g4b4", "c2d4"), side="black",
    )
    return quiet(earlier_push(view, "a7a5"), "g1g4")


class MatingHistoryTests(unittest.TestCase):
    def test_two_steps_by_the_same_checker_and_king(self):
        view = quiet(followup(
            "8/1pk5/2r5/3q4/8/8/8/8", "c4g8", "Check on rank", ("c6a6", "c6c5", "b7b5"), side="black",
        ), "g8d5")
        result = hint(view)
        self.assertTrue(result["quiet_turn_since_check"])
        self.assertEqual(result["king_destinations_tested"], 5)
        move, = result["moves"]
        self.assertEqual(move["mates_on"], ["a7", "a8"])
        board = chess.Board("K7/1pk3P1/2r5/3q4/8/8/8/8 b - - 4 3")
        board.push_uci(move["attempt"])
        self.assertTrue(board.is_checkmate())

    def test_king_can_stay_if_another_piece_could_have_moved(self):
        view = quiet(followup(
            "n3q3/p7/4k3/q7/8/8/8/8", "f7e8", "Check on rank", ("a5b6", "e6d5", "a8c7"), side="black",
        ), "f5a5")
        move, = hint(view)["moves"]
        self.assertEqual(move["mates_on"], ["b7"])
        # The king escaped to b7 and a bishop moved from f8 to h6.
        board = chess.Board("n3q3/pK6/4k2B/q7/8/8/8/8 b - - 4 3")
        board.push_uci(move["attempt"])
        self.assertTrue(board.is_checkmate())

    def test_a_refused_double_push_could_be_blocked_on_either_square(self):
        view = earlier_push(followup(
            "5K2/8/2R5/8/8/8/7P/3Q4", "d2d1", "Check on rank", ("c6c2", "c6c5", "h2h4"),
        ), "h2h4")
        result = hint(view)
        self.assertNotIn("quiet_turn_since_check", result)
        self.assertIn("either square", result["assumption"])
        move, = result["moves"]
        self.assertEqual(move["mate_if_blocked"], {"g2": "h3"})
        for pawn in (chess.H3, chess.H4):
            board = chess.Board(view["your_fen"])
            board.set_piece_at(chess.G2, chess.Piece(chess.KING, chess.BLACK))
            board.set_piece_at(pawn, chess.Piece(chess.PAWN, chess.BLACK))
            board.push_uci(move["attempt"])
            self.assertEqual(board.is_checkmate(), pawn == chess.H3)

    def test_an_earlier_refusal_and_a_quiet_turn_can_both_matter(self):
        view = knight_net()
        result = hint(view)
        move, = result["moves"]
        self.assertEqual(move["mate_if_blocked"], {"a5": "a6"})
        self.assertEqual(move["mates_on"], [])
        self.assertLess(move["checks"], result["king_destinations_tested"])
        board = chess.Board("8/p7/P3p3/K7/6q1/3k4/2n5/8 b - - 4 3")
        board.push_uci(move["attempt"])
        self.assertTrue(board.is_checkmate())
        view["referee_turns"][0]["black"].pop(0)
        self.assertFalse(hint(view))

    def test_a_capture_countercheck_or_missing_entry_breaks_the_sequence(self):
        for row, side, edit in (
            (0, "white", {"kind": "capture"}),
            (0, "black", {"message": "Opponent move — Move complete · Check on rank"}),
            (1, "white", {"kind": "capture"}),
            (1, "white", {"move_uci": ""}),
            (1, "black", {"message": "Opponent move — Capture done at E4"}),
        ):
            view = bishop_net()
            view["referee_turns"][row][side][-1].update(edit)
            self.assertFalse(hint(view))
        view = knight_net()
        view["referee_turns"][1]["white"].clear()
        self.assertFalse(hint(view))
        view = bishop_net()
        del view["referee_turns"][0]
        self.assertFalse(hint(view))

    def test_a_second_quiet_turn_expires_the_check(self):
        self.assertFalse(hint(quiet(bishop_net(), "c5c6")))

    def test_only_supported_variants_and_material_counts(self):
        for variant in SUPPORTED_VARIANTS:
            self.assertEqual(bool(hint(bishop_net(variant=variant))), variant not in {"rand", "crazykrieg"})
        for count in (1, 2, 3, 4):
            view = bishop_net()
            view["material_summary"]["black"]["pieces_remaining"] = count
            self.assertEqual(bool(hint(view)), count in (2, 3))


class MatingHistoryLoopTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.api = FakeAPI([], [{"move_done": True}])
        self.provider = FakeProvider()
        self.player = Player(
            {**GAME, "rule_variant": "berkeley"}, self.api, MemoryStore(Path(folder.name) / "db.sqlite3"),
            self.provider, now=lambda: 100,
        )
        self.player.budget = TurnBudget(model_until=105, act_until=110)

    def run_turn(self, view):
        self.player.play(view, 100, threading.Event())
        return [call[2]["uci"] for call in self.api.calls if call[0] == "POST"]

    def test_show_both_outcomes_and_preserve_the_model_choice(self):
        view = bishop_net()
        self.provider.responses.append({"attempts": ["f1e3"], "hypotheses": [], "rationale": "Reposition."})
        self.api.states.append(view)
        self.assertEqual(self.run_turn(view), ["f1e3"])
        request, = self.provider.requests
        context = request["context"]
        self.assertCountEqual(context["available_attempts"], view["allowed_moves"])
        result = context["mating_followups"]
        self.assertTrue(result["quiet_turn_since_check"])
        mate, risk = result["moves"]
        self.assertEqual(mate["attempt"], "e4g2")
        self.assertEqual(risk["stalemates_on"], ["h3"])
        self.assertEqual(risk["mate_if_blocked"], {"g4": "h3", "h4": "h3"})
        self.assertEqual(request["deadline"], self.player.budget.model_until)

    def test_supported_fallback_clears_after_refusal_without_extending_time(self):
        view = bishop_net()
        self.assertEqual(fallback_rank(view, set())[0], "f1e3")
        self.api.answers.insert(0, {"move_done": False, "announcement": "ILLEGAL_MOVE"})
        self.api.states.append(refuse(view, "e4g2"))
        self.assertEqual(self.run_turn(view), ["e4g2", "f1e3"])
        first, second = self.provider.requests
        self.assertIn("mating_followups", first["context"])
        self.assertNotIn("mating_followups", second["context"])
        self.assertNotIn("e4g2", second["context"]["available_attempts"])
        self.assertEqual(first["deadline"], second["deadline"])

    def test_partial_check_requiring_a_blocker_is_advisory(self):
        view = knight_net()
        self.assertEqual(self.player.candidates(view, set()), fallback_rank(view, set()))
        self.assertEqual(self.player.followups["moves"][0]["attempt"], "g4b4")

    def test_an_older_hint_leaves_a_leading_promotion_in_place(self):
        view = bishop_net(promotion=True)
        order = self.player.candidates(view, set())
        self.assertEqual(order, fallback_rank(view, set()))
        self.assertEqual(order[0], "a7a8q")
        self.assertEqual(self.player.followups["moves"][0]["attempt"], "e4g2")

    def test_short_clock_skips_search_and_model(self):
        with patch("bot.mating_followups") as search:
            self.assertEqual(self.run_turn(bishop_net(remaining=0.8)), ["f1e3"])
        search.assert_not_called()
        self.assertEqual(self.provider.requests, [])
