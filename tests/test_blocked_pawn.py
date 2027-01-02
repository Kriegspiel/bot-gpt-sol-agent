import threading
import unittest
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory

import chess
import requests

from bot import Player
from endgame import blocked_pawn_warning
from memory import MemoryStore
from play import fallback_rank
from rules import SUPPORTED_VARIANTS
from test_mating_followups import followup
from test_pawn_probes import refuse
from test_player import GAME, FakeAPI, FakeProvider


def ending(variant="cincinnati", *, side="white", remaining=900):
    board, move, actions = (
        ("Q7/4RQK1/8/8/8/8/P7/8", "c7e7", ("e7b7", "a8d5")) if side == "white"
        else ("8/4p3/8/1r6/1b6/8/8/2k5", "c2c1", ("b4c5", "b5a5"))
    )
    opponent = "black" if side == "white" else "white"
    view = followup(board, move, actions=actions, side=side, remaining=remaining, variant=variant)
    view["material_summary"][opponent]["pawns_captured"] = 7
    rows = view["referee_turns"]
    rows[0][side][0]["message"] = "Move attempt — Move complete"
    notice = {"kind": "status", "message": "No pawn captures"}
    rows[int(side == "black")][opponent].insert(0, {**notice, "actor": "opponent"})
    rows[-1][side].append({**notice, "actor": "self"})
    return view


def warning(view):
    return blocked_pawn_warning(view, fallback_rank(view, set()), deadline=1, now=lambda: 0)


class BlockedPawnTests(unittest.TestCase):
    def test_distinguish_possible_stalemate_from_possible_mate(self):
        result = warning(ending())
        self.assertEqual(result["possible_pawn_squares"], ["a3"])
        self.assertEqual(result["positions_tested"], 22)
        self.assertEqual(result["stalemate_risks"], ["e7b7"])
        self.assertEqual(result["alternatives"], [{"attempt": "a8d5", "mates": 1, "checks": 8}])
        for king in (chess.A1, chess.D6):
            board = chess.Board(ending()["your_fen"])
            board.set_piece_at(chess.A3, chess.Piece(chess.PAWN, chess.BLACK))
            board.set_piece_at(king, chess.Piece(chess.KING, chess.BLACK))
            self.assertTrue(board.is_valid())
            board.push_uci("e7b7")
            self.assertEqual(board.is_stalemate(), king == chess.A1)
            board.pop()
            board.push_uci("a8d5")
            self.assertFalse(board.is_stalemate())
            self.assertEqual(board.is_checkmate(), king == chess.D6)

    def test_black_uses_the_current_white_notice(self):
        result = warning(ending("wild16", side="black"))
        self.assertEqual(result["possible_pawn_squares"], ["e6"])
        self.assertEqual(result["positions_tested"], 39)
        self.assertEqual(result["stalemate_risks"], ["b4c5"])
        self.assertEqual(result["alternatives"], [{"attempt": "b5a5", "mates": 1, "checks": 6}])

    def test_require_typed_counts_in_supported_rules(self):
        for variant in SUPPORTED_VARIANTS:
            self.assertEqual(bool(warning(ending(variant))), variant in {"cincinnati", "wild16"})
        for field, invalid in (("pieces_remaining", [None, 1, 3]), ("pawns_captured", [None, 6, 8])):
            for count in invalid:
                view = ending()
                view["material_summary"]["black"][field] = count
                self.assertFalse(warning(view))

    def test_skip_missing_or_contradictory_notices_and_checks(self):
        for turn, color in ((0, "black"), (1, "white")):
            view = ending()
            view["referee_turns"][turn][color][0]["message"] = "Pawn captures available"
            self.assertFalse(warning(view))
            view["referee_turns"][turn][color].pop(0)
            self.assertFalse(warning(view))
        for side in ("white", "black"):
            view = ending()
            view["referee_turns"][0][side][-1]["message"] += " · Check on file"
            self.assertFalse(warning(view))
            view["referee_turns"][0][side].pop()
            self.assertFalse(warning(view))

    def test_only_listed_choices_before_a_refusal(self):
        for action in ending()["allowed_moves"]:
            view = ending()
            view["allowed_moves"] = [action]
            self.assertFalse(warning(view))
        self.assertFalse(warning(refuse(ending(), "e7e5")))

    def test_deadline_discards_partial_results(self):
        for ticks in (0, 35, 46):
            clock = iter([0] * ticks)
            view = ending()
            result = blocked_pawn_warning(view, view["allowed_moves"], deadline=1, now=lambda: next(clock, 1))
            self.assertFalse(result)


class BlockedPawnLoopTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.memory = MemoryStore(Path(directory.name) / "db.sqlite3")
        self.api = FakeAPI([], [{"move_done": True}])
        self.provider = FakeProvider()
        self.player = Player({**GAME, "rule_variant": "cincinnati"}, self.api, self.memory,
                             self.provider, now=lambda: 100)

    def play(self, view):
        self.player.play(view, 100, threading.Event())
        return [call[2]["uci"] for call in self.api.calls if call[0] == "POST"]

    def timeout(self, refreshed):
        future = Future()
        future.set_exception(TimeoutError())
        self.provider.responses.append(future)
        self.api.states.append(refreshed)

    def test_warning_never_overrides_the_plan(self):
        view = ending()
        self.api.states.append(view)
        self.provider.responses.append({"attempts": ["e7b7", "a8d5"], "hypotheses": [], "rationale": "Try it."})
        self.assertEqual(self.play(view), ["e7b7"])
        request, = self.provider.requests
        self.assertEqual(request["deadline"], self.player.budget.model_until)
        context = request["context"]
        self.assertEqual(context["available_attempts"], fallback_rank(view, set()))
        self.assertEqual(context["blocked_pawn_warning"], warning(view))
        self.assertIn("promoted", context["blocked_pawn_warning"]["assumption"])
        self.assertNotIn("b2b1", str(context))

    def test_on_timeout_change_only_a_flagged_fallback(self):
        view = ending()
        self.assertEqual(fallback_rank(view, set())[0], "e7b7")
        self.timeout(view)
        self.assertEqual(self.play(view), ["a8d5"])
        self.assertEqual(len(self.provider.requests), 1)
        decision, = [r["decision"] for r in self.memory.review_context(GAME["game_id"]) if "action" in r]
        self.assertEqual(decision["source"], "fallback")
        self.assertEqual(decision["reason"], "blocked_pawn_alternative")

    def test_change_of_material_disarms_the_warning(self):
        refreshed = ending()
        refreshed["material_summary"]["black"]["pawns_captured"] = 6
        self.timeout(refreshed)
        self.assertEqual(self.play(ending()), ["e7b7"])

    def test_non_risky_fallback_keeps_priority(self):
        view = ending()
        view["allowed_moves"].append("e7d7")
        self.assertTrue(warning(view))
        self.assertNotIn("e7d7", warning(view)["stalemate_risks"])
        self.assertEqual(self.play(view), ["e7d7"])

    def test_no_longer_available_after_refresh(self):
        self.timeout({**ending(), "allowed_moves": ["e7b7"]})
        self.assertEqual(self.play(ending()), ["e7b7"])

    def test_low_clock_preserves_the_original_after_one_refusal(self):
        view = ending(remaining=3)
        self.api.states.append(refuse(view, "a8d5"))
        self.api.answers.insert(0, {"move_done": False})
        self.assertEqual(self.play(view), ["a8d5", "e7b7"])
        self.assertFalse(self.provider.requests)

    def test_critical_clock_does_no_search_or_planning(self):
        self.assertEqual(self.play(ending(remaining=0.8)), ["e7b7"])
        self.assertFalse(self.provider.requests)

    def test_uncertain_submission_stops_after_a_single_journaled_attempt(self):
        self.api.answers[:] = [requests.Timeout()]
        self.assertEqual(self.play(ending()), ["a8d5"])
        self.assertEqual(self.memory.tried_actions(GAME["game_id"], "white:3"), {"a8d5"})
        self.assertEqual(len(self.provider.requests), 1)
