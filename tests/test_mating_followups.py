import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import chess

from bot import Player
from endgame import mating_followups
from memory import MemoryStore
from play import fallback_rank, project
from rules import SUPPORTED_VARIANTS
from test_pawn_probes import refuse
from test_player import GAME, FakeAPI, FakeProvider, state


def followup(
    board="8/8/8/5N2/8/2Q5/8/6K1", move="e3c3", check="Check on long diagonal",
    actions=("f5d4", "c3g7", "c3c4"), *, side="white", remaining=900, variant="berkeley",
):
    opponent = "black" if side == "white" else "white"
    live = state(remaining=remaining, actions=actions, ask=False, active_color=side)
    own = {"actor": "self", "kind": "move", "message": f"Move attempt — Move complete · {check}", "move_uci": move}
    reply = {"actor": "opponent", "kind": "move", "message": "Opponent move — Move complete", "move_uci": "b2b1"}
    turns = [{"turn": 1, side: [own], opponent: []}, {"turn": 2, side: [], opponent: []}]
    turns[int(side == "black")][opponent].append(reply)
    live.update(
        your_color=side, turn=side, your_fen=board, move_number=3 if side == "white" else 4, referee_turns=turns,
        material_summary={side: {"pieces_remaining": len(chess.Board(board).piece_map())},
                          opponent: {"pieces_remaining": 2}},
        reserve_summary={"white": {}, "black": {}},
    )
    return project(live, side, variant)


def hint(view):
    return mating_followups(view, fallback_rank(view, set()))


class MatingFollowupTests(unittest.TestCase):
    def test_mates_are_conditional_on_the_king_step(self):
        view = followup()
        result = hint(view)
        self.assertEqual(result["king_destinations_tested"], 12)
        move, = result["moves"]
        self.assertEqual(move["attempt"], "c3g7")
        self.assertEqual(move["mates_on"], ["h7", "g8"])
        self.assertTrue(move["supported"])
        for king, mate in [(chess.H7, True), (chess.G8, True), (chess.B1, False)]:
            board = chess.Board(view["your_fen"])
            board.set_piece_at(king, chess.Piece(chess.KING, chess.BLACK))
            board.set_piece_at(chess.B5, chess.Piece(chess.PAWN, chess.BLACK))
            self.assertTrue(board.is_valid())
            board.push_uci(move["attempt"])
            self.assertEqual(board.is_checkmate(), mate)

    def test_black_check_and_reply_span_two_scoresheet_rows(self):
        view = followup("8/8/8/8/2q5/8/7k/6n1", "a4c4", actions=("g1f3", "c4e2"), side="black")
        self.assertEqual(hint(view)["moves"][0]["mates_on"], ["e1", "f2"])
        view["move_number"] += 2
        self.assertEqual(hint(view), {})

    def test_rewind_a_promotion_and_use_only_listed_attempts(self):
        view = followup("4Q3/8/8/8/8/8/8/2QK4", "e7e8q", "Check on file", ("d1d2", "c1c6", "e8e3"))
        self.assertEqual(mating_followups(view, ["ask_any", "d1d2"]), {})
        moves = mating_followups(view, ["ask_any", "c1c6"])["moves"]
        self.assertEqual([m["attempt"] for m in moves], ["c1c6"])

    def test_no_castling_capture_countercheck_or_missing_history(self):
        view = followup("8/8/8/8/8/8/8/5RK1", "e1g1", "Check on file", ("f1f8",))
        self.assertEqual(hint(view), {})
        for edit in ({"kind": "capture"}, {"move_uci": ""}, {"message": "Move attempt — Move complete"}):
            view = followup()
            view["referee_turns"][0]["white"][0].update(edit)
            self.assertEqual(hint(view), {})
        for reply in ("Capture done at F5", "Move complete · Check on file"):
            view = followup()
            view["referee_turns"][0]["black"][0]["message"] = "Opponent move — " + reply
            self.assertEqual(hint(view), {})

    def test_skip_a_mating_move_that_also_offers_a_rook_to_the_king(self):
        view = followup("8/6R1/3P4/8/8/2K5/4R3/8", "b7g7", "Check on file", ("e2h2",))
        self.assertEqual(hint(view), {})
        for square, outcome in [(chess.H4, "mate"), (chess.H1, "loss")]:
            board = chess.Board(view["your_fen"])
            board.set_piece_at(square, chess.Piece(chess.KING, chess.BLACK))
            board.push_uci("e2h2")
            self.assertEqual(board.is_checkmate(), outcome == "mate")
            self.assertEqual(board.is_legal(chess.Move.from_uci("h1h2")), outcome == "loss")

    def test_limit_rules_and_opposing_material(self):
        for variant in SUPPORTED_VARIANTS:
            self.assertEqual(bool(hint(followup(variant=variant))), variant not in {"rand", "crazykrieg"})
        for count in (None, 1, 2, 3, 4):
            view = followup()
            view["material_summary"]["black"]["pieces_remaining"] = count
            self.assertEqual(bool(hint(view)), count in (2, 3))

    def test_at_most_three_hints_and_no_action_from_a_hidden_reply(self):
        board = "8/8/8/8/6Q1/2KPQ3/8/8"
        actions = [m.uci() for m in chess.Board(board).legal_moves]
        result = hint(followup(board, "e8e3", actions=actions))
        self.assertEqual(len(result["moves"]), 3)
        self.assertNotIn("b2b1", str(result))


class FollowupLoopTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.memory = MemoryStore(Path(folder.name) / "db.sqlite3")
        self.provider = FakeProvider()
        self.api = FakeAPI([], [{"move_done": True}])
        self.player = Player({**GAME, "rule_variant": "berkeley"}, self.api, self.memory, self.provider,
                             now=lambda: 100)

    def run_turn(self, view):
        self.player.play(view, 100, threading.Event())
        return [call[2]["uci"] for call in self.api.calls if call[0] == "POST"]

    def test_model_receives_uncertainty_and_can_choose_any_original_move(self):
        view = followup()
        self.provider.responses.append({"attempts": ["c3c4"], "hypotheses": [], "rationale": "Keep options."})
        self.api.states.append(view)
        self.assertEqual(self.run_turn(view), ["c3c4"])
        request, = self.provider.requests
        context = request["context"]
        self.assertIn("Hidden", context["mating_followups"]["assumption"])
        self.assertNotIn("opponent_king_hypotheses", context)
        self.assertNotIn("b2b1", str(context))
        self.assertCountEqual(context["available_attempts"], view["allowed_moves"])
        self.assertEqual(request["deadline"], self.player.budget.model_until)

    def test_fallback_prefers_supported_move_then_clears_hint_after_refusal(self):
        view = followup()
        self.assertEqual(fallback_rank(view, set())[0], "f5d4")
        self.api.answers.insert(0, {"move_done": False, "announcement": "ILLEGAL_MOVE"})
        self.api.states.append(refuse(view, "c3g7"))
        self.assertEqual(self.run_turn(view), ["c3g7", "f5d4"])
        first, second = self.provider.requests
        self.assertIn("mating_followups", first["context"])
        self.assertNotIn("mating_followups", second["context"])
        self.assertNotIn("c3g7", second["context"]["available_attempts"])

    def test_projected_stalemate_and_unsupported_moves_remain_advisory(self):
        draw = followup("8/8/5N2/8/1N6/5KR1/8/8", "d5f6", "Check by knight", ("f6e4", "g3g8"))
        move, = hint(draw)["moves"]
        self.assertEqual(move["stalemates_on"], ["h6"])
        self.assertEqual(self.run_turn(draw), ["f6e4"])
        view = followup("8/8/8/8/2Q5/3R4/8/6K1", "d1d3", "Check on rank", ("d3d4", "c4e4"))
        self.assertFalse(hint(view)["moves"][0]["supported"])
        self.assertEqual(self.player.candidates(view, set()), fallback_rank(view, set()))

    def test_skip_search_when_nearly_out_of_time(self):
        with patch("bot.mating_followups") as search:
            self.assertEqual(self.run_turn(followup(remaining=0.8)), ["f5d4"])
        search.assert_not_called()
        self.assertEqual(self.provider.requests, [])
