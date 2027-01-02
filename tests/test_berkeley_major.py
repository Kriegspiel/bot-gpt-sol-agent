import threading
import unittest
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory

import chess
import requests

from bot import Player
from endgame import guarded_major_alternative, guarded_major_slides
from memory import MemoryStore
from play import fallback_rank
from test_major_guard import ending
from test_pawn_probes import refuse
from test_player import GAME, FakeAPI, FakeProvider
from test_rook_probe import REFUSED


def position(**kwargs):
    return ending("8/8/5K2/4Q3/8/8/8/8", ["e5d4", "e5e4", "e5f5", "e5g5"], variant="berkeley", **kwargs)


def alternative(view):
    return guarded_major_alternative(view, fallback_rank(view, set()), fallback=True)


class BerkeleyMajorTests(unittest.TestCase):
    def test_guarded_fallback_never_reorders_a_berkeley_plan(self):
        view = position()
        moves = fallback_rank(view, set())
        self.assertEqual(moves[0], "e5d4")
        self.assertIsNone(guarded_major_alternative(view, moves))
        self.assertEqual(alternative(view), "e5f5")

    def test_prefer_fewer_squares_for_the_opposing_king_to_guard_a_capture(self):
        view = ending("8/8/8/8/8/8/5qk1/8", ["f2d4", "f2f3", "f2f1"], side="black", variant="berkeley")
        moves = fallback_rank(view, set())
        self.assertEqual(guarded_major_slides(view, moves), ["f2f3", "f2f1"])
        self.assertEqual(alternative(view), "f2f1")
        # A white king on e4 could defend a capture on f3. The black
        # queen already rules out a white king on e1 or e2 beside f1.
        board = chess.Board("8/8/8/8/4K3/8/5qk1/8 b - - 0 1")
        self.assertTrue(board.is_valid())
        self.assertTrue(board.is_attacked_by(chess.WHITE, chess.F3))
        self.assertTrue(board.is_attacked_by(chess.BLACK, chess.E1))
        self.assertTrue(board.is_attacked_by(chess.BLACK, chess.E2))

    def test_no_intervening_square_on_a_public_alternative(self):
        view = ending("8/8/8/r7/1k6/8/8/8", ["a5d5", "a5c5", "a5a4"], side="black", variant="berkeley")
        self.assertEqual(alternative(view), "a5a4")
        view["allowed_moves"].remove("a5a4")
        self.assertIsNone(alternative(view))
        # A longer original move that keeps king support is still protected.
        self.assertIsNone(guarded_major_alternative(view, ["a5c5", "a5a4"], fallback=True))

    def test_skip_missing_history_check_and_announced_capture(self):
        for message in ("Move complete · Check on file", "Capture done at D4"):
            self.assertIsNone(alternative(position(reply=message)))
        view = position()
        view["referee_turns"][0]["white"][0]["message"] += " · Check on rank"
        self.assertIsNone(alternative(view))
        view["referee_turns"][0]["white"].clear()
        self.assertIsNone(alternative(view))

    def test_keep_edge_king_and_possible_mate_choices(self):
        for board, moves in (("8/8/8/KR6/8/8/8/8", ["b5d5", "b5b4"]),
                             ("8/8/8/8/2R5/1K6/8/8", ["c4c1", "c4c3"])):
            view = ending(board, moves, variant="berkeley")
            self.assertTrue(guarded_major_slides(view, moves))
            self.assertIsNone(guarded_major_alternative(view, moves, fallback=True))


class BerkeleyMajorLoopTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.memory = MemoryStore(Path(directory.name) / "db.sqlite3")
        self.provider = FakeProvider()
        self.api = FakeAPI([], [{"move_done": True}])
        self.player = Player({**GAME, "rule_variant": "berkeley"}, self.api, self.memory,
                             self.provider, now=lambda: 100)

    def play(self, view):
        self.player.play(view, 100, threading.Event())
        return [c[2]["uci"] for c in self.api.calls if c[0] == "POST"]

    def failure(self, refreshed, error):
        response = Future()
        response.set_exception(error)
        self.provider.responses.append(response)
        self.api.states.append(refreshed)

    def test_model_receives_supported_options_and_keeps_its_first_move(self):
        view = position()
        self.provider.responses.append({"attempts": ["e5d4", "e5f5"], "hypotheses": [], "rationale": "Attack."})
        self.api.states.append(view)
        self.assertEqual(self.play(view), ["e5d4"])
        request, = self.provider.requests
        context = request["context"]
        self.assertEqual(context["last_major_support"]["moves"], ["e5f5", "e5g5"])
        self.assertEqual(context["available_attempts"], fallback_rank(view, set()))
        self.assertEqual(request["deadline"], self.player.budget.model_until)

    def test_incomplete_response_uses_and_journals_the_local_alternative(self):
        self.failure(position(), ValueError("response incomplete"))
        self.assertEqual(self.play(position()), ["e5f5"])
        self.assertEqual(len(self.provider.requests), 1)
        decision, = [r["decision"] for r in self.memory.review_context(GAME["game_id"]) if "action" in r]
        self.assertEqual(decision["source"], "fallback")
        self.assertEqual(decision["reason"], "guarded_major_alternative")
        self.assertFalse(decision["rationale"])

    def test_public_pin_refusal_rechecks_the_fallback_without_a_new_plan(self):
        view = position()
        self.failure(view, TimeoutError())
        self.api.answers.insert(0, REFUSED)
        self.api.states.append(refuse(view, "e5f5"))
        self.assertEqual(self.play(view), ["e5f5", "e5d4"])
        self.assertEqual(len(self.provider.requests), 1)
        board = chess.Board("8/8/5K2/4Q3/8/8/k7/b7 w - - 4 3")
        self.assertTrue(board.is_pinned(chess.WHITE, chess.E5))
        self.assertFalse(board.is_legal(chess.Move.from_uci("e5f5")))
        self.assertTrue(board.is_legal(chess.Move.from_uci("e5d4")))

    def test_unconfirmed_refusal_does_not_authorize_a_second_attempt(self):
        self.api.answers[:] = [REFUSED]
        self.api.states.append(position())
        self.assertEqual(self.play(position()), ["e5f5"])
        self.assertEqual(len(self.provider.requests), 1)

    def test_ambiguous_submission_stops_with_saved_intent(self):
        self.api.answers[:] = [requests.Timeout()]
        self.assertEqual(self.play(position()), ["e5f5"])
        self.assertEqual(self.memory.tried_actions(GAME["game_id"], "white:31"), {"e5f5"})

    def test_recheck_available_options_and_ignore_longer_slides(self):
        self.failure({**position(), "allowed_moves": ["e5d4", "e5g5"]}, TimeoutError())
        self.assertEqual(self.play(position()), ["e5d4"])

    def test_clock_reserve_applies_after_the_refresh(self):
        self.failure(position(remaining=3.9), TimeoutError())
        self.assertEqual(self.play(position()), ["e5d4"])

    def test_four_seconds_to_act_allows_local_choice_without_request(self):
        self.assertEqual(self.play(position(remaining=4.5)), ["e5f5"])
        self.assertFalse(self.provider.requests)

    def test_nearly_out_of_time_keeps_the_original(self):
        self.assertEqual(self.play(position(remaining=0.8)), ["e5d4"])
        self.assertFalse(self.provider.requests)

    def test_prior_refusal_suppresses_hint_and_reordering(self):
        self.assertEqual(self.play(refuse(position(), "f6e6")), ["e5d4"])
        request, = self.provider.requests
        self.assertNotIn("last_major_support", request["context"])
