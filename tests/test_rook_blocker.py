import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import chess
import requests

from bot import Player
from endgame import rook_blocker_capture
from memory import MemoryStore
from play import fallback_rank, ongoing_rejections
from rules import SUPPORTED_VARIANTS
from test_major_guard import ending
from test_pawn_probes import refuse
from test_player import GAME, FakeAPI, FakeProvider
from test_rook_probe import REFUSED


SLIDES = ["e1e5", "e1e3"]
BACKUP = "e1d1"
CAPTURE = "e1e2"


def position(board="8/8/8/8/8/8/8/4R1K1", **kwargs):
    return ending(board, [*SLIDES, BACKUP, CAPTURE, "e1f1", "e1c1", "g1h1"], **kwargs)


def probe(view, backup=BACKUP):
    bad = ongoing_rejections(view)
    return rook_blocker_capture(view, backup, fallback_rank(view, bad), bad)


class RookBlockerTests(unittest.TestCase):
    def test_capture_can_remove_the_intruder_that_attacks_the_backup(self):
        board = chess.Board("7k/8/8/8/8/8/4q3/4R1K1 w - - 0 1")
        for action in SLIDES:
            self.assertFalse(board.is_legal(chess.Move.from_uci(action)))
        board.push_uci(BACKUP)
        self.assertTrue(board.is_legal(chess.Move.from_uci("e2d1")))
        board.pop()
        view = refuse(refuse(position(), SLIDES[0]), SLIDES[1])
        self.assertEqual(probe(view), CAPTURE)
        self.assertTrue(board.is_legal(chess.Move.from_uci(CAPTURE)))
        self.assertTrue(board.is_capture(chess.Move.from_uci(CAPTURE)))

    def test_black_rook_moves_forward_only(self):
        view = ending("4r1k1/8/8/8/8/8/8/8", ["e8d8", "e8e7"], side="black")
        view["referee_turns"][-1]["black"] = [
            {"actor": "self", "kind": "illegal_move", "move_uci": "e8e6"},
        ]
        self.assertEqual(probe(view, "e8d8"), "e8e7")
        backward = ending("8/8/8/8/4R1K1/8/8/8", ["e4d4", "e4e3", "e4e2"])
        self.assertIsNone(probe(refuse(backward, "e4e2"), "e4d4"))

    def test_preserve_guarded_and_king_covering_backups(self):
        for board in (
            "8/8/8/8/8/8/8/2K1R3",  # The king guards d1.
            "8/8/8/8/8/7K/8/4R2R",  # Moving uncovers a defender on h1.
            "8/8/8/8/8/8/6K1/4R3",  # The sidestep covers three king neighbors, the capture one.
        ):
            with self.subTest(board=board):
                self.assertIsNone(probe(refuse(position(board), SLIDES[1])))

    def test_require_current_refusals_on_the_same_ray_and_refreshed_options(self):
        view = refuse(position(), SLIDES[1])
        self.assertEqual(probe(view), CAPTURE)
        self.assertIsNone(probe(refuse(position(), SLIDES[0])))
        self.assertIsNone(probe(refuse(view, "g1h1")))
        self.assertIsNone(probe(refuse(view, "e1c1")))
        self.assertIsNone(probe(refuse(view, CAPTURE)))
        self.assertIsNone(rook_blocker_capture(view, BACKUP, [BACKUP], {SLIDES[1]}))
        self.assertIsNone(rook_blocker_capture(view, BACKUP, [CAPTURE], {SLIDES[1]}))
        self.assertIsNone(rook_blocker_capture(view, BACKUP, view["allowed_moves"], set(SLIDES)))
        self.assertIsNone(rook_blocker_capture(position(), BACKUP, view["allowed_moves"], {SLIDES[1]}))

    def test_exclude_other_pieces_long_backups_and_blocked_geometry(self):
        view = refuse(position(), SLIDES[1])
        for action in ("g1h1", "e1c1", "e1f1", CAPTURE):
            self.assertIsNone(probe(view, action))
        for board in ("8/8/8/8/8/8/8/4Q1K1", "8/8/8/8/8/4P3/8/4R1K1"):
            self.assertIsNone(probe(refuse(position(board), SLIDES[1])))

    def test_only_wild16_and_no_checks_announced_recaptures_or_lone_kings(self):
        for variant in SUPPORTED_VARIANTS:
            self.assertEqual(bool(probe(refuse(position(variant=variant), SLIDES[1]))), variant == "wild16")
        for reply in ("Move complete · Check on file", "Pawn captured at D1", "Piece captured at D1"):
            self.assertIsNone(probe(refuse(position(reply=reply), SLIDES[1])))
        view = refuse(position(), SLIDES[1])
        view["material_summary"]["black"]["pieces_remaining"] = 1
        self.assertIsNone(probe(view))
        view = refuse(position(), SLIDES[1])
        view["referee_turns"][0]["white"][0]["message"] += " · Check on rank"
        self.assertIsNone(probe(view))


class RookBlockerLoopTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.memory = MemoryStore(Path(folder.name) / "db")
        self.initial = position()
        first = refuse(self.initial, SLIDES[0])
        self.retry = refuse(first, SLIDES[1])
        self.api = FakeAPI([self.initial, first, self.retry], [REFUSED, REFUSED, {"move_done": True}])
        self.provider = FakeProvider({"attempts": [*SLIDES, BACKUP], "hypotheses": [], "rationale": "Slide."})
        self.player = Player({**GAME, "rule_variant": "wild16"}, self.api, self.memory, self.provider,
                             now=lambda: 100)

    def play(self):
        self.player.play(self.initial, 100, threading.Event())
        return [call[2]["uci"] for call in self.api.calls if call[0] == "POST"]

    def test_local_capture_on_cached_plan_only(self):
        self.assertEqual(self.play(), [*SLIDES, CAPTURE])
        request, = self.provider.requests
        self.assertEqual(request["deadline"], self.player.budget.model_until)
        decisions = [r["decision"] for r in self.memory.review_context(GAME["game_id"]) if "action" in r]
        self.assertEqual(decisions[-1]["source"], "fallback")
        self.assertEqual(decisions[-1]["reason"], "rook_blocker_capture")
        self.assertEqual(decisions[-1]["rationale"], "")

    def test_a_pin_keeps_the_original_legal_backup_without_replanning(self):
        board = chess.Board("7k/8/8/8/8/8/8/r3R1K1 w - - 0 1")
        for action in [*SLIDES, CAPTURE]:
            self.assertFalse(board.is_legal(chess.Move.from_uci(action)))
        self.assertTrue(board.is_legal(chess.Move.from_uci(BACKUP)))
        self.api.states.append(refuse(self.retry, CAPTURE))
        self.api.answers.insert(2, REFUSED)
        self.assertEqual(self.play(), [*SLIDES, CAPTURE, BACKUP])
        self.assertEqual(len(self.provider.requests), 1)

    def test_short_clock_keeps_the_plan(self):
        self.retry["clock"] = {**self.retry["clock"], "white_remaining": 3.9}
        self.assertEqual(self.play(), [*SLIDES, BACKUP])

    def test_recheck_list_after_refusal(self):
        self.retry["allowed_moves"].remove(CAPTURE)
        self.assertEqual(self.play(), [*SLIDES, BACKUP])

    def test_respect_a_fresh_plan_after_the_refusal(self):
        self.initial = self.retry
        self.api.states = [self.retry]
        self.api.answers = [{"move_done": True}]
        self.assertEqual(self.play(), [BACKUP])

    def test_uncertain_submission_stops_with_the_local_attempt_journaled(self):
        self.api.answers[-1] = requests.Timeout()
        self.assertEqual(self.play(), [*SLIDES, CAPTURE])
        self.assertEqual(self.memory.tried_actions(GAME["game_id"], "white:31"), {*SLIDES, CAPTURE})
        self.assertEqual(len(self.provider.requests), 1)
