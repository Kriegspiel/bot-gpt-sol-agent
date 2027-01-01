import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import chess
import requests

from bot import Player
from endgame import guarded_rook_probe
from memory import MemoryStore
from play import ongoing_rejections
from rules import SUPPORTED_VARIANTS
from test_major_guard import ending
from test_pawn_probes import refuse
from test_player import GAME, FakeAPI, FakeProvider


REFUSED = {"move_done": False, "announcement": "ILLEGAL_MOVE"}
STEPS = ["e6d6", "e6e5"]


def position(**kwargs):
    return ending("8/8/4K3/3R4/8/8/8/8", [*STEPS, "d5e5", "d5f5", "e6f5"], **kwargs)


def retry(view):
    return refuse(refuse(view, STEPS[0]), STEPS[1])


def probe(view, backup="d5e5"):
    return guarded_rook_probe(view, backup, view["allowed_moves"], ongoing_rejections(view))


class RookProbeTests(unittest.TestCase):
    def test_slide_through_attacked_square(self):
        # The hidden knight makes both king steps illegal, and can
        # take the planned rook backup even though our king guards it.
        board = chess.Board("8/5nk1/4K3/3R4/8/8/8/8 w - - 1 2")
        for step in STEPS:
            self.assertFalse(board.is_legal(chess.Move.from_uci(step)))
        board.push_uci("d5e5")
        board.push_uci("f7e5")
        self.assertTrue(board.is_insufficient_material())
        board.pop()
        board.pop()
        action = probe(retry(position()))
        self.assertEqual(action, "d5f5")
        board.push_uci(action)
        self.assertFalse(list(board.generate_legal_captures()))

    def test_black_horizontal_slide(self):
        view = ending("8/8/3r4/2k5/8/8/8/8", ["d6c6", "d6b6"], side="black")
        view["referee_turns"][-1]["black"] = [
            {"actor": "self", "kind": "illegal_move", "move_uci": a} for a in ("c5d5", "c5c6")
        ]
        self.assertEqual(probe(view, "d6c6"), "d6b6")

    def test_preserve_other_variants_checks_and_recaptures(self):
        for variant in SUPPORTED_VARIANTS:
            self.assertEqual(bool(probe(retry(position(variant=variant)))), variant == "wild16")
        for reply in ("Capture done at E5", "Move complete · Check on file"):
            self.assertIsNone(probe(retry(position(reply=reply))))
        view = retry(position())
        view["referee_turns"][0]["white"][0]["message"] += " · Check on rank"
        self.assertIsNone(probe(view))

    def test_require_both_corners_and_a_fresh_landing(self):
        view = refuse(position(), "e6e5")
        self.assertIsNone(probe(view))
        self.assertIsNone(probe(refuse(view, "e6f6")))
        self.assertIsNone(probe(refuse(retry(position()), "e6f5")))
        self.assertIsNone(probe(refuse(retry(position()), "d5d7")))
        view = retry(position())
        self.assertIsNone(guarded_rook_probe(view, "d5e5", ["d5e5"], set(STEPS)))
        self.assertIsNone(guarded_rook_probe(view, "d5e5", view["allowed_moves"], {*STEPS, "e6f6"}))

    def test_skip_edge_kings_and_other_material(self):
        view = ending("8/8/8/8/8/8/3R4/4K3", ["d2e2", "d2f2"])
        self.assertIsNone(probe(refuse(refuse(view, "e1e2"), "e1d1"), "d2e2"))
        for side, n in (("black", 1), ("black", 4), ("white", 3)):
            view = retry(position())
            view["material_summary"][side]["pieces_remaining"] = n
            self.assertIsNone(probe(view))
        view = retry(position())
        view["your_fen"] = view["your_fen"].replace("R", "Q")
        self.assertIsNone(probe(view))

    def test_preserve_potential_mate_with_two_blockers(self):
        view = ending("8/8/8/6R1/5K2/8/8/8", ["g5g4", "g5g3"])
        view = refuse(refuse(view, "f4f5"), "f4g4")
        self.assertEqual(probe(view, "g5g4"), "g5g3")
        view["material_summary"]["black"]["pieces_remaining"] = 3
        self.assertIsNone(probe(view, "g5g4"))


class RookProbeLoopTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.memory = MemoryStore(Path(folder.name) / "db.sqlite3")
        self.provider = FakeProvider()
        self.api = FakeAPI([], [])
        self.player = Player({**GAME, "rule_variant": "wild16"}, self.api, self.memory, self.provider,
                             now=lambda: 100)

    def play(self, view, plan, refreshed, answer=None):
        self.provider.responses.append({"attempts": plan, "hypotheses": [], "rationale": "Guard the rook."})
        self.api.states.extend([view, *refreshed])
        self.api.answers.extend([REFUSED] * len(refreshed) + [answer or {"move_done": True}])
        self.player.play(view, 100, threading.Event())
        return [r[2]["uci"] for r in self.api.calls if r[0] == "POST"]

    def test_local_probe_before_cached_choice_with_original_deadline(self):
        view = position()
        moves = self.play(view, [*STEPS, "d5e5"], [refuse(view, STEPS[0]), retry(view)])
        self.assertEqual(moves, [*STEPS, "d5f5"])
        request, = self.provider.requests
        self.assertEqual(request["deadline"], self.player.budget.model_until)
        journal = self.memory.review_context(GAME["game_id"])
        decision = [r["decision"] for r in journal if "action" in r][-1]
        self.assertEqual(decision["source"], "fallback")
        self.assertEqual(decision["reason"], "guarded_rook_probe")
        self.assertEqual(decision["rationale"], "")

    def test_blocker_restores_capture_without_replanning(self):
        plan = ["c3c2", "c3d3", "d2d3"]
        view = ending("8/8/8/8/8/2K5/3R4/8", [*plan, "d2d4"])
        view["material_summary"]["black"]["pieces_remaining"] = 3
        first = refuse(view, plan[0])
        second = refuse(first, plan[1])
        self.assertEqual(self.play(view, plan, [first, second, refuse(second, "d2d4")]),
                         ["c3c2", "c3d3", "d2d4", "d2d3"])
        self.assertEqual(len(self.provider.requests), 1)

    def test_refreshed_clock_below_reserve_keeps_original_backup(self):
        view = position()
        last = retry(view)
        last["clock"] = {**last["clock"], "white_remaining": 3.9}
        plan = [*STEPS, "d5e5"]
        self.assertEqual(self.play(view, plan, [refuse(view, STEPS[0]), last]), plan)

    def test_no_probe_if_missing_on_refresh(self):
        view = position()
        last = {**retry(view), "allowed_moves": ["d5e5"]}
        plan = [*STEPS, "d5e5"]
        self.assertEqual(self.play(view, plan, [refuse(view, STEPS[0]), last]), plan)

    def test_fresh_plan_after_refusals_keeps_first_choice(self):
        self.assertEqual(self.play(retry(position()), ["d5e5", "d5f5"], []), ["d5e5"])

    def test_uncertain_submission_ends_turn_attempts(self):
        view = position()
        moves = self.play(view, [*STEPS, "d5e5"], [refuse(view, STEPS[0]), retry(view)], requests.Timeout())
        self.assertEqual(moves, [*STEPS, "d5f5"])
        self.assertEqual(self.memory.tried_actions(GAME["game_id"], "white:31"), set(moves))
        self.assertEqual(len(self.provider.requests), 1)
