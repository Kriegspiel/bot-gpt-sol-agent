import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import chess

from bot import Player
from endgame import king_plan
from memory import MemoryStore
from play import fallback_rank, lesson_query, project
from test_player import GAME, FakeAPI, FakeProvider, state


def ending(*, actions=("g6f7", "g6e4", "g6g7"), variant="wild16", remaining=1000):
    live = state(remaining=remaining, actions=actions, ask=False)
    live.update(
        move_number=31, your_fen="8/8/5KQ1/8/8/8/8/8",
        material_summary={"white": {"pieces_remaining": 2}, "black": {"pieces_remaining": 1}},
        referee_turns=[{"turn": 15, "white": [], "black": [{
            "actor": "opponent", "kind": "capture", "message": "Opponent move — Piece captured at H8",
            "move_uci": "g8h8",
        }]}],
        reserve_summary={"white": {}, "black": {"rooks": 1}},
        full_fen="hidden",
    )
    return project(live, "white", variant)


def plan(view, *, refused=None, previous=None):
    refused = refused or set()
    return king_plan(view, fallback_rank(view, refused), refused, previous)


class BareKingTests(unittest.TestCase):
    def test_known_king_distinguishes_mate_from_stalemate(self):
        result = plan(ending())
        self.assertEqual(result.squares, {chess.H8})
        self.assertTrue(result.single_mate)
        self.assertEqual(result.attempts, ["g6g7"])
        self.assertEqual(plan(ending(actions=("g6f7", "g6e4"))).attempts, ["g6e4"])
        # If all alternatives are gone, still play a legal draw.
        self.assertEqual(plan(ending(actions=("g6f7",))).attempts, ["g6f7"])

    def test_tracker_follows_one_king_step_then_restarts_from_visible_evidence(self):
        previous = plan(ending(actions=("g6e4",)))
        later = ending(actions=("e4g6", "e4g4", "f6e6"))
        later.update(
            move_number=33, your_fen="8/8/5K2/8/4Q3/8/8/8 w - - 0 1",
            referee_turns=[{"turn": 16, "white": [{
                "kind": "move", "actor": "self", "move_uci": "g6e4", "message": "Move attempt — Move complete",
            }], "black": [{
                "kind": "move", "actor": "opponent", "message": "Opponent move — Move complete",
            }]}],
        )
        self.assertEqual(plan(later, previous=previous).squares, {chess.G8})
        fresh = plan(later)
        self.assertIn(chess.G8, fresh.squares)
        self.assertGreater(len(fresh.squares), 10)
        self.assertNotIn("possible_squares", fresh.hint())
        # A gap in observed turns cannot be treated as a single king step.
        later["move_number"] += 2
        later["referee_turns"][0]["turn"] += 1
        self.assertEqual(plan(later, previous=previous).squares, fresh.squares)

    def test_directional_check_filters_predecessors_for_either_side(self):
        for color, number, fen in (
            ("white", 33, "8/8/8/8/2Q5/8/8/6K1 w - - 0 1"),
            ("black", 34, "8/8/8/8/2q5/8/8/6k1 b - - 0 1"),
        ):
            with self.subTest(color=color):
                opponent = "white" if color == "black" else "black"
                view = ending(actions=("c4b4",))
                view.update(
                    your_color=color, turn=color, move_number=number, your_fen=fen,
                    material_summary={color: {"pieces_remaining": 2}, opponent: {"pieces_remaining": 1}},
                )
                own = {"kind": "move", "actor": "self", "message": "Move attempt — Move complete · Check on file"}
                reply = {"kind": "move", "actor": "opponent", "message": "Opponent move — Move complete"}
                view["referee_turns"] = [{"turn": 16, color: [own], opponent: []}]
                if color == "black":
                    view["referee_turns"].append({"turn": 17, "white": [], "black": []})
                view["referee_turns"][-1][opponent].append(reply)
                result = plan(view)
                self.assertTrue(result.squares)
                self.assertTrue(all(chess.square_file(sq) in (1, 3) for sq in result.squares))

    def test_only_referee_refusals_can_narrow_locations(self):
        view = ending(actions=("e1f1", "e1d1", "a3a4"))
        view.update(your_fen="8/8/8/8/8/R7/8/4K3 w - - 0 1", referee_turns=[])
        first = plan(view)
        self.assertGreater(len(first.squares), 10)
        reduced = plan(view, previous=first, refused={"e1f1"})
        self.assertEqual(reduced.squares, {chess.G1, chess.G2})
        self.assertNotIn("e1f1", reduced.attempts)
        self.assertIsNone(plan(view, previous=first, refused={"a3a4"}))

    def test_other_material_reserves_and_rand_keep_normal_play_and_search(self):
        for variant in ("crazykrieg", "rand"):
            view = ending(variant=variant)
            self.assertIsNone(plan(view))
            self.assertNotIn("stalemate", lesson_query(view))
        view = ending()
        self.assertIn("stalemate", lesson_query(view))
        view["material_summary"]["black"]["pieces_remaining"] = 2
        self.assertIsNone(plan(view))
        self.assertNotIn("stalemate", lesson_query(view))


class EndgamePlayerTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.memory = MemoryStore(Path(folder.name) / "memory.sqlite3")
        self.provider = FakeProvider()
        self.api = FakeAPI([], [{"move_done": True}])
        self.player = Player(
            {**GAME, "rule_variant": "wild16"}, self.api, self.memory, self.provider, now=lambda: 100,
        )

    def test_only_certain_mate_needs_no_inference(self):
        self.player.play(ending(), 100, threading.Event())
        self.assertEqual(self.provider.requests, [])
        self.assertEqual(self.api.calls[-1][2], {"uci": "g6g7"})
        receipt = self.memory.review_context(GAME["game_id"])[-1]
        self.assertEqual(receipt["decision"]["reason"], "mate_in_all_king_positions")

    def test_model_and_fallback_share_the_screen_and_only_infer_public_locations(self):
        view = ending(actions=("g6f7", "g6e4"))
        self.provider.responses.append({"attempts": ["g6f7"], "hypotheses": ["stale"], "rationale": ""})
        self.api.states.append(view)
        self.player.play(view, 100, threading.Event())
        request, = self.provider.requests
        context = request["context"]
        self.assertEqual(context["available_attempts"], ["g6e4"])
        self.assertEqual(context["opponent_king_hypotheses"], {"possible_count": 1, "possible_squares": ["h8"]})
        self.assertNotIn("g8h8", str(context))
        self.assertNotIn("hidden", str(context))
        self.assertEqual(self.api.calls[-1][2], {"uci": "g6e4"})
        self.assertEqual(self.player.beliefs, [])

    def test_nearly_expired_clock_skips_search(self):
        with patch("bot.king_plan") as search:
            self.player.play(ending(remaining=0.8), 100, threading.Event())
        search.assert_not_called()
        self.assertEqual(self.provider.requests, [])
        self.assertEqual(self.api.calls[0][0], "POST")
