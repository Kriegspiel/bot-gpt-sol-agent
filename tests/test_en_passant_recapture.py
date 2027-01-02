import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import chess
import requests

from bot import Player
from endgame import en_passant_recapture
from memory import MemoryStore
from play import fallback_rank, project
from rules import SUPPORTED_VARIANTS
from test_output_limit import ACCEPTED, REFUSAL, failure
from test_pawn_probes import refuse
from test_player import GAME, FakeAPI, FakeProvider, state

SLIDE, REPLY = "d1d4", "c2d3"
PLAN = {"attempts": ["e2e4"], "hypotheses": [], "rationale": "Center."}


def opening(variant="cincinnati", *, board="8/8/8/8/8/8/2P1P3/2BQK3", remaining=500):
    live = state(remaining=remaining, ask=False, actions=(SLIDE, REPLY, "e2e4", "e2d3"))
    live.update(
        your_fen=board, move_number=5, reserve_summary={"white": {}, "black": {}},
        referee_turns=[
            {"turn": 2, "white": [{"actor": "self", "kind": "move", "move_uci": "d2d4",
                                    "message": "Move attempt — Move complete"}],
             "black": [{"actor": "opponent", "kind": "capture", "message": "Opponent move — Pawn captured at D4"}]},
            {"turn": 3, "white": [], "black": []},
        ],
    )
    return project(live, "white", variant)


def recapture(view, slide):
    return en_passant_recapture(view, slide, fallback_rank(view, {slide}))


class EnPassantEvidenceTests(unittest.TestCase):
    def test_only_en_passant_obstructs_the_file_after_the_double_push(self):
        for rank in ("4p3/8", "8/4p3"):
            board = chess.Board(f"7k/8/8/{rank}/8/2PPP3/2BQK3 w - - 0 1")
            board.push_uci("d2d4")
            ordinary = rank.startswith("4")
            board.push_uci("e5d4" if ordinary else "e4d3")
            self.assertEqual(board.is_legal(chess.Move.from_uci(SLIDE)), ordinary)
            self.assertEqual(board.is_legal(chess.Move.from_uci(REPLY)), not ordinary)
        self.assertEqual(recapture(refuse(opening(), SLIDE), SLIDE), REPLY)

    def test_only_supported_rules_and_visible_pawn_capture(self):
        for variant in SUPPORTED_VARIANTS:
            view = refuse(opening(variant), SLIDE)
            result = recapture(view, SLIDE)
            self.assertEqual(result, REPLY if variant in ("cincinnati", "wild16") else None)

    def test_black_and_mirrored_rook(self):
        live = opening()
        live.update(
            your_color="black", turn="black", move_number=6, your_fen="4krb1/6p1/8/8/8/8/8/8 b - - 0 1",
            allowed_moves=["g7f6"],
            referee_turns=[
                {"turn": 2, "white": [], "black": [{"actor": "self", "kind": "move", "move_uci": "f7f5"}]},
                {"turn": 3, "white": [{"actor": "opponent", "kind": "capture", "message": "Opponent move — Pawn captured at F5"}],
                 "black": [{"actor": "self", "kind": "illegal_move", "move_uci": "f8f5"}]},
            ],
        )
        self.assertEqual(recapture(live, "f8f5"), "g7f6")

    def test_skip_checks_missing_piece_identity_and_different_capture_square(self):
        for message in ("Pawn captured at D4 · Check on file", "Capture done at D4",
                        "Piece captured at D4", "Pawn captured at D3", "Move complete"):
            view = refuse(opening(), SLIDE)
            view["referee_turns"][0]["black"][0]["message"] = "Opponent move — " + message
            self.assertIsNone(recapture(view, SLIDE))

    def test_refusal_cannot_rule_out_a_pin_without_the_shield(self):
        board = chess.Board("7k/8/8/4p3/8/8/2PPP3/r2QK3 w - - 0 1")
        board.push_uci("d2d4")
        board.push_uci("e5d4")
        self.assertFalse(board.is_legal(chess.Move.from_uci(SLIDE)))
        self.assertFalse(board.is_legal(chess.Move.from_uci(REPLY)))
        view = refuse(opening(board="8/8/8/8/8/8/2P1P3/3QK3"), SLIDE)
        self.assertIsNone(recapture(view, SLIDE))

    def test_skip_unprotected_slider_other_piece_missing_pawn_or_obstruction(self):
        for layout in ("2P1P3/2BQ1K2", "2P1P3/2BBK3", "4P3/2BQK3", "2PNP3/2BQK3", "2P5/2BQ4"):
            view = refuse(opening(board="8/8/8/8/8/8/" + layout), SLIDE)
            self.assertIsNone(recapture(view, SLIDE))

    def test_keep_a_fallback_that_can_shield_an_unguarded_rook(self):
        exposed = refuse(opening(board="8/8/8/8/8/8/2P1P3/2BQK2R"), SLIDE)
        self.assertEqual(fallback_rank(exposed, {SLIDE})[0], "e2e4")
        self.assertIsNone(recapture(exposed, SLIDE))
        shielded = refuse(opening(board="8/8/8/8/8/8/2P1P1P1/2BQK2R"), SLIDE)
        self.assertEqual(recapture(shielded, SLIDE), REPLY)
        self.assertIsNone(en_passant_recapture(shielded, SLIDE, ["e2e4"]))

    def test_defer_if_another_major_is_away_from_home_without_support(self):
        exposed = refuse(opening(board="8/8/8/8/8/8/R1P1P3/2BQK3"), SLIDE)
        self.assertIsNone(recapture(exposed, SLIDE))
        protected = refuse(opening(board="8/8/8/8/8/8/R1P1P3/R1BQK3"), SLIDE)
        self.assertEqual(recapture(protected, SLIDE), REPLY)

    def test_require_immediately_preceding_double_push_by_self(self):
        for change in ({"kind": "illegal_move"}, {"actor": "opponent"}, {"move_uci": "d3d4"},
                       {"move_uci": "c2c4"}, {"move_uci": "d2d3"}):
            view = refuse(opening(), SLIDE)
            view["referee_turns"][0]["white"][0].update(change)
            self.assertIsNone(recapture(view, SLIDE))
        stale = refuse(opening(), SLIDE)
        stale["referee_turns"][0]["turn"] -= 1
        self.assertIsNone(recapture(stale, SLIDE))

    def test_only_current_single_matching_refusal_and_listed_reply(self):
        first = opening()
        self.assertIsNone(recapture(first, SLIDE))
        for action in ("d1d5", "d1d3", "c1d2", "ask_any", "e2d3"):
            self.assertIsNone(recapture(refuse(first, action), action))
        after = refuse(first, SLIDE)
        self.assertIsNone(recapture(refuse(after, "e2d3"), SLIDE))
        after["allowed_moves"].remove(REPLY)
        self.assertIsNone(recapture(after, SLIDE))


class EnPassantLoopTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.memory = MemoryStore(Path(folder.name) / "db")

    def play(self, live, responses, *, changed=None, answers=None, refresh=True):
        variant = live["rule_variant"]
        after = changed or refuse(live, SLIDE)
        api = FakeAPI(([live] if refresh else []) + [after, after], answers or [REFUSAL, ACCEPTED])
        provider = FakeProvider(*responses)
        game = {**GAME, "game_id": variant, "rule_variant": variant}
        p = Player(game, api, self.memory, provider, now=lambda: 100)
        p.play(live, 100, threading.Event())
        self.assertFalse(provider.embedding_requests)
        self.assertTrue(all(r["deadline"] == p.budget.model_until for r in provider.requests))
        return [a[2]["uci"] for a in api.calls if a[0] == "POST"], provider.requests

    def test_after_exhaustion_one_request_and_a_journaled_local_recapture(self):
        for variant in ("cincinnati", "wild16"):
            live = opening(variant)
            self.assertEqual(fallback_rank(live, set())[0], SLIDE)
            moves, calls = self.play(live, [failure(), PLAN])
            self.assertEqual(moves, [SLIDE, REPLY])
            self.assertEqual(len(calls), 1)
            decisions = [r["decision"] for r in self.memory.review_context(variant) if "action" in r]
            self.assertEqual(decisions[-1]["source"], "fallback")
            self.assertEqual(decisions[-1]["reason"], "en_passant_recapture")

    def test_preserve_a_valid_model_backup(self):
        moves, calls = self.play(opening(), [{**PLAN, "attempts": [SLIDE, "e2e4"]}])
        self.assertEqual(moves, [SLIDE, "e2e4"])
        self.assertEqual(len(calls), 1)

    def test_local_recapture_keeps_the_next_turn_effort_signal(self):
        live = opening()
        next_turn = {**opening(), "move_number": 7, "ply_count": 7}
        api = FakeAPI([live, refuse(live, SLIDE), next_turn], [REFUSAL, ACCEPTED, ACCEPTED])
        provider = FakeProvider(failure(), PLAN)
        player = Player({**GAME, "rule_variant": "cincinnati"}, api, self.memory, provider, now=lambda: 100)
        for view in (live, next_turn):
            player.play(view, 100, threading.Event())
        self.assertEqual([r["effort"] for r in provider.requests], ["medium", "low"])
        self.assertEqual([a[2]["uci"] for a in api.calls if a[0] == "POST"], [SLIDE, REPLY, "e2e4"])

    def test_preserve_replan_after_a_model_move(self):
        moves, calls = self.play(opening(), [{**PLAN, "attempts": [SLIDE]}, PLAN])
        self.assertEqual(moves, [SLIDE, "e2e4"])
        self.assertEqual(len(calls), 2)

    def test_short_clock_uses_no_provider(self):
        moves, calls = self.play(opening(remaining=3), [], refresh=False)
        self.assertEqual(moves, [SLIDE, REPLY])
        self.assertEqual(calls, [])

    def test_unexpected_referee_change_does_not_trigger_the_reply(self):
        live = opening()
        after = refuse(live, SLIDE)
        after["ply_count"] += 1
        moves, calls = self.play(live, [failure(), PLAN], changed=after)
        self.assertEqual(moves, [SLIDE, "e2e4"])
        self.assertEqual(len(calls), 2)

    def test_missing_reply_keeps_replanning(self):
        live = opening()
        after = refuse(live, SLIDE)
        after["allowed_moves"].remove(REPLY)
        moves, calls = self.play(live, [failure(), PLAN], changed=after)
        self.assertEqual(moves, [SLIDE, "e2e4"])
        self.assertEqual(len(calls), 2)

    def test_refresh_after_expiry_does_not_submit(self):
        live = opening()
        after = refuse(live, SLIDE)
        after["clock"] = {**live["clock"], "white_remaining": 0}
        moves, calls = self.play(live, [failure()], changed=after)
        self.assertEqual(moves, [SLIDE])
        self.assertEqual(len(calls), 1)

    def test_ambiguous_submission_stops_on_either_action(self):
        for variant, expected in (("cincinnati", [SLIDE]), ("wild16", [SLIDE, REPLY])):
            answers = [REFUSAL] * (len(expected) - 1) + [requests.Timeout()]
            moves, calls = self.play(opening(variant), [failure()], answers=answers)
            self.assertEqual(moves, expected)
            self.assertEqual(len(calls), 1)
            self.assertEqual(self.memory.tried_actions(variant, "white:5"), set(expected))
