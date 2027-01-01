import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import chess

from bot import Player
from memory import MemoryStore
from play import fallback_rank
from rules import SUPPORTED_VARIANTS
from test_pawn_probes import context, position, refuse
from test_player import GAME, FakeAPI, FakeProvider


def queen_pin(variant="cincinnati"):
    view = position(variant)
    view.update(
        your_fen="8/8/8/8/8/8/8/1K2Q3 w - - 0 1",
        allowed_moves=["e1e2", "e1e3", "e1b4", "e1d1", "e1h1", "b1a2"],
        possible_actions=["move"],
    )
    return view


def two_step(variant="cincinnati"):
    view = position(variant)
    view.update(
        your_fen="8/8/8/2B5/R7/1PP5/8/7K w - - 0 1",
        allowed_moves=["a4c4", "a4b4", "a4e4", "a4a6", "c5a3", "c5b4", "b3b4", "c3b4", "h1g1"],
    )
    if variant == "crazykrieg":
        view["allowed_moves"].extend(["N@b4", "N@b5"])
    return view


class PieceRefusalTests(unittest.TestCase):
    def test_adjacent_slide_proves_a_pin_and_preserves_moves_along_it(self):
        board = chess.Board("7k/8/8/8/8/8/8/1K2Q2r w - - 0 1")
        self.assertFalse(board.is_legal(chess.Move.from_uci("e1e2")))
        for variant in SUPPORTED_VARIANTS:
            with self.subTest(variant=variant):
                result = context(refuse(queen_pin(variant), "e1e2"))
                self.assertEqual(result["pinned_pieces_this_turn"], ["e1"])
                self.assertNotIn("confirmed_slider_blockers", result)
                self.assertCountEqual(result["available_attempts"], ["e1d1", "e1h1", "b1a2"])
                self.assertTrue(all(board.is_legal(chess.Move.from_uci(m)) for m in result["available_attempts"]))

    def test_knight_refusal_rules_out_only_that_knight(self):
        view = position()
        view.update(your_fen="8/8/8/8/8/2N5/8/4K1N1 w - - 0 1",
                    allowed_moves=["c3a4", "c3d5", "c3e2", "g1e2", "e1f1"])
        retry = context(refuse(view, "c3a4"))
        self.assertEqual(retry["pinned_pieces_this_turn"], ["c3"])
        self.assertCountEqual(retry["available_attempts"], ["g1e2", "e1f1"])

    def test_two_square_slide_identifies_blocker_and_preserves_captures(self):
        board = chess.Board("7k/8/8/2B5/Rr6/1PP5/8/7K w - - 0 1")
        self.assertTrue(board.is_valid())
        for variant in SUPPORTED_VARIANTS:
            with self.subTest(variant=variant):
                view = two_step(variant)
                retry = context(refuse(view, "a4c4"))
                self.assertEqual(retry["confirmed_slider_blockers"], ["b4"])
                self.assertNotIn("pinned_pieces_this_turn", retry)
                actions = retry["available_attempts"]
                self.assertTrue({"a4e4", "c5a3", "b3b4", "N@b4"}.isdisjoint(actions))
                self.assertEqual([a for a in actions if a in view["allowed_moves"] and "@" not in a],
                                 [a for a in fallback_rank(view, set()) if a != "ask_any" and "@" not in a
                                  and board.is_legal(chess.Move.from_uci(a))])
                self.assertTrue({"a4b4", "c5b4", "c3b4"}.issubset(actions))
                if variant == "crazykrieg":
                    self.assertIn("N@b5", actions)
                if "ask_any" in view["possible_actions"]:
                    self.assertIn("ask_any", actions)

    def test_long_slide_only_excludes_farther_moves_from_the_same_origin(self):
        view = position()
        view.update(your_fen="8/8/8/8/3Q4/8/2R5/7K w - - 0 1",
                    allowed_moves=["d4g4", "d4h4", "d4f4", "d4a4", "d4g7", "c2c7"])
        retry = context(refuse(view, "d4g4"))
        self.assertNotIn("confirmed_slider_blockers", retry)
        self.assertNotIn("pinned_pieces_this_turn", retry)
        self.assertCountEqual(retry["available_attempts"], ["d4f4", "d4a4", "d4g7", "c2c7"])

    def test_possible_pin_or_blocker_keeps_both_explanations_open(self):
        view = position()
        view.update(your_fen="8/8/8/8/8/8/4R3/4K1B1 w - - 0 1",
                    allowed_moves=["e2g2", "e2h2", "e2f2", "e2e8", "g1e3"])
        retry = context(refuse(view, "e2g2"))
        self.assertNotIn("pinned_pieces_this_turn", retry)
        self.assertNotIn("confirmed_slider_blockers", retry)
        self.assertCountEqual(retry["available_attempts"], ["e2f2", "e2e8", "g1e3"])
        for fen in ("4r2k/8/8/8/8/8/4R3/4K1B1", "7k/8/8/8/8/8/4Rn2/4K1B1"):
            board = chess.Board(fen + " w - - 0 1")
            self.assertTrue(board.is_valid())
            self.assertFalse(board.is_legal(chess.Move.from_uci("e2g2")))
            self.assertFalse(board.is_legal(chess.Move.from_uci("e2h2")))
            self.assertTrue(all(a in retry["available_attempts"] for a in view["allowed_moves"]
                                if board.is_legal(chess.Move.from_uci(a))))

    def test_missing_history_or_check_does_not_establish_a_pin(self):
        for reply in ("", "Opponent move — Move complete · Check on rank", "Opponent move — Knight check"):
            view = queen_pin()
            view["referee_turns"][0]["black"][0]["message"] = reply
            retry = context(refuse(view, "e1e2"))
            self.assertNotIn("pinned_pieces_this_turn", retry)
            self.assertNotIn("confirmed_slider_blockers", retry)

    def test_pin_and_same_ray_limits_expire_and_ignore_unconfirmed_intents(self):
        view = queen_pin()
        pending = context(view, pending=["e1e2", "e1e3"])
        self.assertNotIn("pinned_pieces_this_turn", pending)
        self.assertIn("e1b4", pending["available_attempts"])
        later = refuse(view, "e1e2")
        later["move_number"] += 2
        later["referee_turns"][-1]["black"] = view["referee_turns"][0]["black"]
        self.assertIn("e1b4", context(later)["available_attempts"])
        self.assertIn("a4e4", context(two_step(), pending=["a4c4"])["available_attempts"])

    def test_ignore_impossible_geometry_and_own_obstructions(self):
        view = queen_pin()
        view["your_fen"] = "8/8/8/8/8/8/4P3/1K2Q3 w - - 0 1"
        for action in ("e1e2", "e1e3", "e1d3", "e1e1", "Q@e2"):
            retry = context(refuse(view, action))
            self.assertNotIn("pinned_pieces_this_turn", retry)
            self.assertNotIn("confirmed_slider_blockers", retry)
            self.assertIn("e1b4", retry["available_attempts"])

    def test_black_can_capture_the_only_intervening_piece(self):
        view = position("cincinnati")
        view.update(your_fen="6k1/8/1r6/8/8/8/8/8 b - - 0 1", your_color="black", turn="black", move_number=4,
                    allowed_moves=["b6b5", "b6b3", "b6b2", "b6c6", "g8h8"])
        row = view["referee_turns"][-1]
        row["white"] = view["referee_turns"][0]["black"]
        row["black"] = [{"actor": "self", "kind": "illegal_move", "move_uci": "b6b4"}]
        retry = context(view)
        self.assertEqual(retry["confirmed_slider_blockers"], ["b5"])
        self.assertCountEqual(retry["available_attempts"], ["b6b5", "b6c6", "g8h8"])


class PieceRefusalLoopTests(unittest.TestCase):
    def run_plan(self, view, *plans):
        rejected = refuse(view, plans[0][0])
        replies = [view, rejected] + [rejected] * (len(plans) - 1)
        api = FakeAPI(replies, [{"move_done": False, "announcement": "ILLEGAL_MOVE"}, {"move_done": True}])
        provider = FakeProvider(*({"attempts": actions, "hypotheses": [], "rationale": ""} for actions in plans))
        with TemporaryDirectory() as folder:
            game = {**GAME, "rule_variant": view["rule_variant"]}
            player = Player(game, api, MemoryStore(Path(folder) / "db"), provider, now=lambda: 100)
            player.play(view, 100, threading.Event())
        return [call[2]["uci"] for call in api.calls if call[0] == "POST"], provider.requests

    def test_skip_off_line_backups_without_an_extra_request(self):
        moves, requests = self.run_plan(queen_pin(), ["e1e2", "e1b4", "e1e3", "e1h1"])
        self.assertEqual(moves, ["e1e2", "e1h1"])
        self.assertEqual(len(requests), 1)

    def test_replan_receives_evidence_and_retains_deadline(self):
        moves, requests = self.run_plan(two_step(), ["a4c4", "a4e4"], ["c5a3", "c5b4"])
        self.assertEqual(moves, ["a4c4", "c5b4"])
        first, second = requests
        self.assertNotIn("confirmed_slider_blockers", first["context"])
        self.assertEqual(second["context"]["confirmed_slider_blockers"], ["b4"])
        self.assertNotIn("c5a3", second["context"]["available_attempts"])
        self.assertEqual(first["deadline"], second["deadline"])
