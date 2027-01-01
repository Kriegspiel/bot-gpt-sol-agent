import threading
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import chess

from bot import Player
from endgame import blocker_pressure
from memory import MemoryStore
from play import fallback_rank
from rules import SUPPORTED_VARIANTS
from test_major_guard import ending
from test_pawn_probes import refuse
from test_player import GAME, FakeAPI, FakeProvider


def position(*, variant="wild16", remaining=900, reply="Move complete", black=False):
    side = "black" if black else "white"
    view = ending(
        "8/8/2p1k3/5q2/8/8/8/8" if black else "8/8/8/8/5R2/2P1K3/8/8",
        ("f5c5", "f5e5", "f5d5", "c6c5") if black else ("f4c4", "f4e4", "f4d4", "c3c4"),
        side=side, variant=variant, remaining=remaining, reply=reply,
    )
    view["material_summary"][side]["pieces_remaining"] = 3
    view["referee_turns"][0][side].insert(0, {
        "actor": "self", "kind": "illegal_move", "message": "Illegal move",
        "move_uci": "c6c5" if black else "c3c4",
    })
    return view


def advice(view):
    return blocker_pressure(view, fallback_rank(view, set()))


class BlockerPressureTests(unittest.TestCase):
    def test_pawn_guards_the_shorter_attack_but_not_the_square_ahead(self):
        view = position()
        before = deepcopy(view)
        comparison, = advice(view)["comparisons"]
        self.assertEqual(comparison["refused_push"], "c3c4")
        self.assertEqual(comparison["unsupported"], "f4c4")
        self.assertEqual(comparison["moves_and_guards"], {"f4d4": ["c3", "e3"], "f4e4": ["e3"]})
        self.assertEqual(view, before)
        # The very same own board allows either a free pawn or a king recapture.
        for square, danger in ((chess.B5, True), (chess.B7, False)):
            board = chess.Board(view["your_fen"])
            board.set_piece_at(chess.C4, chess.Piece(chess.PAWN, chess.BLACK))
            board.set_piece_at(square, chess.Piece(chess.KING, chess.BLACK))
            self.assertTrue(board.is_valid())
            for move in ("f4c4", "f4d4"):
                board.push_uci(move)
                self.assertEqual(any(board.generate_legal_captures()), danger and move == "f4c4")
                board.pop()

    def test_black_can_use_only_listed_approaches(self):
        view = position(black=True)
        item, = blocker_pressure(view, ["ask_any", "f5c5", "f5d5"])["comparisons"]
        self.assertEqual(item, {"refused_push": "c6c5", "unsupported": "f5c5",
                                "moves_and_guards": {"f5d5": ["c6", "e6"]}})
        for moves in (["f5c5"], ["f5d5"], ["c6c5", "ask_any"]):
            self.assertFalse(blocker_pressure(view, moves))

    def test_vacating_a_square_can_uncover_support_on_the_target(self):
        view = position()
        view["your_fen"] = "8/8/8/8/5R1Q/2P1K3/8/8 w - - 0 1"
        self.assertFalse(advice(view))

    def test_skip_a_slide_the_suspected_pawn_could_take(self):
        view = position()
        view["your_fen"] = "8/8/8/8/8/2P1K3/4Q3/8 w - - 0 1"
        self.assertFalse(blocker_pressure(view, ["e2c4", "e2d3"]))

    def test_knight_guard_counts_but_a_long_slider_could_be_blocked(self):
        view = position()
        moves = ["f4c4", "f4e4"]
        view["your_fen"] = "8/8/8/8/5R2/2P5/6B1/7K w - - 0 1"
        self.assertFalse(blocker_pressure(view, moves))
        view["your_fen"] = "8/8/8/8/5R2/2P3N1/8/7K w - - 0 1"
        entry, = blocker_pressure(view, moves)["comparisons"]
        self.assertEqual(entry["moves_and_guards"], {"f4e4": ["g3"]})

    def test_only_previous_own_refusals_and_a_pawn_still_in_place(self):
        for edit in ({"actor": "opponent"}, {"kind": "move"}, {"move_uci": "c3c5"},
                     {"move_uci": "c3b4"}, {"move_uci": None}):
            view = position()
            view["referee_turns"][0]["white"][0].update(edit)
            self.assertFalse(advice(view))
        view = position()
        view["your_fen"] = "8/8/8/8/5R2/4K3/8/8 w - - 0 1"
        self.assertFalse(advice(view))
        view = position()
        rows = view["referee_turns"]
        rows[-1]["white"].append(rows[0]["white"].pop(0))
        self.assertFalse(advice(view))

    def test_crossed_or_old_evidence_expires(self):
        for move in ("c4f4", "a4f4", "f4c4"):
            view = position()
            entry = view["referee_turns"][0]["white"][-1]
            entry.update(kind="capture", move_uci=move)
            self.assertFalse(advice(view))
        view = position()
        rows = view["referee_turns"]
        rows[0]["turn"] = 6
        rows.insert(1, {"turn": 15, "white": [], "black": rows[0]["black"]})
        rows[1:1] = [{"turn": i, "white": [], "black": []} for i in range(7, 15)]
        self.assertFalse(advice(view))

    def test_only_quiet_replies_and_relevant_material_and_rules(self):
        for variant in SUPPORTED_VARIANTS:
            self.assertEqual(bool(advice(position(variant=variant))), variant not in {"rand", "crazykrieg"})
        for count in (1, 2, 3, 4, None):
            view = position()
            view["material_summary"]["black"]["pieces_remaining"] = count
            self.assertEqual(bool(advice(view)), count in (2, 3))
        for reply in ("Move complete · Check on file", "Pawn captured at C4", "Capture done at C4"):
            self.assertFalse(advice(position(reply=reply)))


class BlockerPressureLoopTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.provider = FakeProvider()
        self.api = FakeAPI([], [{"move_done": True}])
        self.player = Player({**GAME, "rule_variant": "wild16"}, self.api, MemoryStore(Path(folder.name) / "db"),
                             self.provider, now=lambda: 100)

    def play(self, view):
        self.player.play(view, 100, threading.Event())
        return [call[2]["uci"] for call in self.api.calls if call[0] == "POST"]

    def test_model_keeps_every_choice_and_receives_no_stale_hint_on_replan(self):
        view = position()
        self.provider.responses.extend([
            {"attempts": [move], "hypotheses": [], "rationale": "Test the position."}
            for move in ("f4c4", "f4d4")
        ])
        self.api.answers.insert(0, {"move_done": False, "announcement": "ILLEGAL_MOVE"})
        retry = refuse(view, "f4c4")
        self.api.states.extend([view, retry, retry])
        self.assertEqual(self.play(view), ["f4c4", "f4d4"])
        first, second = self.provider.requests
        self.assertIn("pin", first["context"]["blocker_pressure"]["note"])
        self.assertEqual(first["context"]["available_attempts"], fallback_rank(view, set()))
        self.assertNotIn("blocker_pressure", second["context"])
        self.assertNotIn("f4c4", second["context"]["available_attempts"])
        self.assertEqual(first["deadline"], second["deadline"])

    def test_no_extra_work_on_low_clock_or_change_to_fallback(self):
        view = position(remaining=0.8)
        with patch("bot.blocker_pressure") as compare:
            self.assertEqual(self.play(view), fallback_rank(view, set())[:1])
        compare.assert_not_called()
        self.assertEqual(self.provider.requests, [])
