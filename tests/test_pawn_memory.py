import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import requests

from bot import Player
from memory import MemoryStore
from play import fallback_rank, pawn_capture_alternative
from rules import SUPPORTED_VARIANTS
from test_major_guard import ending
from test_pawn_probes import context, refuse
from test_player import GAME, FakeAPI, FakeProvider


def repeated(board="8/8/8/8/8/8/3PP3/7K", actions=("d2d3", "e2d3", "h1g1", "d2d4"),
             *, side="white", variant="berkeley", **kwargs):
    view = ending(board, actions, side=side, variant=variant, **kwargs)
    view["material_summary"][side]["pieces_remaining"] = 3
    view["referee_turns"].insert(0, {"turn": 14, "white": [], "black": []})
    steps = ("g1g2", "g2h1") if side == "white" else ("g8g7", "g7h8")
    for row, step in zip(view["referee_turns"], steps):
        row[side] = [
            {"kind": "illegal_move", "actor": "self", "move_uci": actions[0], "message": "Illegal move"},
            {"kind": "move", "actor": "self", "move_uci": step, "message": "Move attempt — Move complete"},
        ]
    return view


class PawnMemoryTests(unittest.TestCase):
    def test_report_turn_numbers_without_asserting_occupancy_or_removing_moves(self):
        view = repeated()
        plan = context(view)
        self.assertEqual(plan["recent_pawn_refusals"]["turns"], {"d2d3": [14, 15]})
        self.assertNotIn("confirmed_pawn_blockers", plan)
        self.assertEqual(plan["pawn_push_contingencies"], {"d2d3": ["e2d3"]})
        self.assertCountEqual(plan["available_attempts"], view["allowed_moves"])
        self.assertNotIn("a2a3", str(plan))
        self.assertEqual(pawn_capture_alternative(view, view["allowed_moves"]), "e2d3")

    def test_distinct_prior_turns_in_the_last_ten_with_own_confirmed_refusals(self):
        view = repeated()
        older, recent, _ = view["referee_turns"]
        older["turn"] = 6
        self.assertEqual(context(view)["recent_pawn_refusals"]["turns"], {"d2d3": [6, 15]})
        older["turn"] = 5
        recent["white"].insert(0, recent["white"][0])
        self.assertNotIn("recent_pawn_refusals", context(view))
        older["turn"] = 6
        older["white"][0]["actor"] = "opponent"
        self.assertNotIn("recent_pawn_refusals", context(view))

    def test_clear_history_when_our_piece_crossed_target_or_replaced_pawn(self):
        for action in ("a3h3", "g3d3", "d3a3", "d2e3", "e1d2", ""):
            with self.subTest(action=action):
                view = repeated()
                view["referee_turns"][0]["white"][-1]["move_uci"] = action
                self.assertNotIn("recent_pawn_refusals", context(view))
                self.assertIsNone(pawn_capture_alternative(view, view["allowed_moves"]))

    def test_only_quiet_fresh_berkeley_turns_against_more_than_a_king(self):
        lone = repeated()
        lone["material_summary"]["black"]["pieces_remaining"] = 1
        for view in [lone, refuse(repeated(), "h1g1"), repeated(reply="Move complete · Check on file"),
                     repeated(reply="Capture done at A3"),
                     *(repeated(variant=v) for v in SUPPORTED_VARIANTS if v != "berkeley")]:
            with self.subTest(variant=view["rule_variant"]):
                self.assertNotIn("recent_pawn_refusals", context(view))
                self.assertIsNone(pawn_capture_alternative(view, view["allowed_moves"]))

    def test_black_pawns_after_quiet_white_reply(self):
        view = repeated("7k/3pp3/8/8/8/8/8/8", ("d7d6", "e7d6"), side="black")
        self.assertEqual(context(view)["recent_pawn_refusals"]["turns"], {"d7d6": [14, 15]})
        self.assertEqual(pawn_capture_alternative(view, view["allowed_moves"]), "e7d6")

    def test_skip_en_passant_ranks_promotions_double_pushes_pins_and_piece_captures(self):
        for view in (
            repeated("8/8/8/3PP3/8/8/8/7K", ("d5d6", "e5d6")),
            repeated("7k/8/8/8/3pp3/8/8/8", ("d4d3", "e4d3"), side="black"),
            repeated("8/3PP3/8/8/8/8/8/7K", ("d7d8q", "e7d8q")),
            repeated("8/8/8/8/8/4P3/3P4/7K", ("d2d4", "e3d4")),
            repeated("8/8/8/8/8/8/3PP3/2K5"),
            repeated("8/8/8/8/8/8/3PP3/4K3"),
            repeated("8/8/8/8/8/R7/3P4/7K", ("d2d3", "a3d3")),
        ):
            with self.subTest(board=view["your_fen"]):
                self.assertIsNone(pawn_capture_alternative(view, view["allowed_moves"]))

    def test_never_jump_over_another_move_or_use_an_unlisted_capture(self):
        view = repeated()
        view["allowed_moves"].append("e2f3")
        for plan in ([], ["d2d3"], ["d2d3", "e2f3"], ["d2d3", "h1g1", "e2d3"], ["e2d3", "d2d3"]):
            self.assertIsNone(pawn_capture_alternative(view, plan))
        view["allowed_moves"].remove("e2d3")
        self.assertIsNone(pawn_capture_alternative(view, ["d2d3", "e2d3"]))


class PawnMemoryLoopTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.memory = MemoryStore(Path(folder.name) / "db")
        self.view = repeated()
        self.api = FakeAPI([self.view], [{"move_done": True}])
        self.provider = FakeProvider({"attempts": ["d2d3", "e2d3", "h1g1"],
                                      "hypotheses": ["The way may be clear."], "rationale": "Push."})
        self.player = Player({**GAME, "rule_variant": "berkeley"}, self.api, self.memory, self.provider,
                             now=lambda: 100)

    def play(self):
        self.player.play(self.view, 100, threading.Event())
        return [call[2]["uci"] for call in self.api.calls if call[0] == "POST"]

    def test_confirmed_public_refusal_retains_push_on_same_plan_and_deadline(self):
        self.api.answers.insert(0, {"move_done": False, "announcement": "ILLEGAL_MOVE"})
        self.api.states.append(refuse(self.view, "e2d3"))
        self.assertEqual(self.play(), ["e2d3", "d2d3"])
        request, = self.provider.requests
        self.assertIn("recent_pawn_refusals", request["context"])
        self.assertEqual(request["deadline"], self.player.budget.model_until)
        self.assertEqual(self.player.beliefs, [])
        first, second = [row["decision"] for row in self.memory.review_context(GAME["game_id"]) if "action" in row]
        self.assertEqual((first["source"], first["reason"], first["rationale"]), ("model", "repeated_pawn_capture", ""))
        self.assertEqual(second["reason"], "planned_alternative")

    def test_uncertain_capture_stops_before_any_backup(self):
        self.api.answers.insert(0, requests.Timeout())
        self.assertEqual(self.play(), ["e2d3"])
        self.assertEqual(self.memory.tried_actions(GAME["game_id"], "white:31"), {"e2d3"})
        self.assertEqual(len(self.provider.requests), 1)

    def test_short_refreshed_clock_keeps_original_order(self):
        self.api.states[0] = repeated(remaining=3.9)
        self.assertEqual(self.play(), ["d2d3"])
        self.assertEqual(self.player.beliefs, ["The way may be clear."])

    def test_low_clock_fallback_keeps_its_order(self):
        self.view = repeated(remaining=3)
        self.assertEqual(self.play(), fallback_rank(self.view, set())[:1])
        self.assertFalse(self.provider.requests)

    def test_check_refreshed_attempts_before_reordering(self):
        self.api.states[0] = {**self.view, "allowed_moves": ["d2d3", "h1g1"]}
        self.assertEqual(self.play(), ["d2d3"])

    def test_accepted_capture_ends_turn_without_publishing_push_hypotheses(self):
        self.assertEqual(self.play(), ["e2d3"])
        self.assertEqual(len(self.provider.requests), 1)
        self.assertEqual(self.player.beliefs, [])

    def test_no_reordering_after_an_earlier_attempt_this_turn(self):
        self.view = refuse(self.view, "h1g1")
        self.api.states[0] = self.view
        self.assertEqual(self.play(), ["d2d3"])
        self.assertNotIn("recent_pawn_refusals", self.provider.requests[0]["context"])
