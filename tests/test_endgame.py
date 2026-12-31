import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import chess

from bot import Player
from endgame import KingPlan, king_plan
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


class MajorPieceSafetyTests(unittest.TestCase):
    def shortlist(self, layout, squares, moves, *, side="white"):
        view = ending(actions=moves.split())
        view.update(your_fen=f"{layout} {side[0]} - - 0 1", turn=side, your_color=side, referee_turns=[])
        if side == "black":
            view["material_summary"] = {"white": {"pieces_remaining": 1}, "black": {"pieces_remaining": 2}}
            view["move_number"] += 1
        locations = frozenset(chess.parse_square(sq) for sq in squares.split())
        previous = KingPlan(view["move_number"], locations, [], False)
        result = plan(view, previous=previous)
        self.assertEqual(result.squares, locations)
        return result.attempts

    def test_skip_an_undefended_queen_for_both_colors(self):
        self.assertEqual(self.shortlist("4K3/8/6Q1/8/8/8/8/8", "h8", "g6g7 g6g2"), ["g6g2"])
        self.assertEqual(self.shortlist("8/8/8/8/8/6q1/8/4k3", "h1", "g3g2 g3g7", side="black"), ["g3g7"])

    def test_account_for_a_stationary_rook_when_moving_its_defender(self):
        board = "8/8/8/8/8/8/8/K1R4Q"
        moves = "h1h2 h1g1 c1b1"
        self.assertCountEqual(self.shortlist(board, "d2 d3", moves), ["h1g1", "c1b1"])
        # Dispersed hypotheses could suppress too many ways to make progress.
        self.assertCountEqual(self.shortlist(board, "d2 a7", moves), moves.split())

    def test_require_one_safe_alternative_legal_in_every_position(self):
        board = "8/8/8/8/6K1/8/8/2Q5"
        squares = "d5 e5 d7 e7 f7 d6 f6"
        # The two king moves cover the possibilities together. Neither is universal.
        self.assertCountEqual(self.shortlist(board, squares, "c1c8 g4f4 g4g5"), ["c1c8", "g4f4", "g4g5"])
        self.assertNotIn("c1c8", self.shortlist(board, squares, "c1c8 g4f4 g4g5 c1e3"))
        self.assertEqual(self.shortlist(board, squares, "c1c8"), ["c1c8"])

    def test_keep_a_move_that_can_mate_even_if_it_could_lose_a_rook(self):
        layout = "8/7Q/1R6/5N2/8/8/8/K7"
        self.assertCountEqual(self.shortlist(layout, "c8 e8", "b6d6 h7c7 b6b8"), ["b6b8", "b6d6"])
        for square in (chess.C8, chess.E8):
            board = chess.Board(layout)
            board.set_piece_at(square, chess.Piece(chess.KING, chess.BLACK))
            board.push_uci("b6b8")
            self.assertEqual(board.is_checkmate(), square == chess.E8)
            self.assertEqual(board.is_legal(chess.Move.from_uci("c8b8")), square == chess.C8)

    def test_keep_promotions_and_do_not_force_underpromotion(self):
        layout = "8/P7/8/8/8/8/7R/7K"
        moves = "h2h3 a7a8q a7a8r a7a8n a7a8b"
        self.assertCountEqual(self.shortlist(layout, "b7", moves), moves.split())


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

    def test_model_cannot_restore_an_exposed_queen_on_refresh(self):
        view = ending(actions=("g6g7", "g6g2"))
        view["your_fen"] = "4K3/8/6Q1/8/8/8/8/8 w - - 0 1"
        self.provider.responses.append({"attempts": ["g6g7", "g6g2"], "hypotheses": [], "rationale": "Check."})
        self.api.states.append(view)
        self.player.play(view, 100, threading.Event())
        request, = self.provider.requests
        self.assertEqual(request["context"]["available_attempts"], ["g6g2"])
        self.assertEqual(self.api.calls[-1][2], {"uci": "g6g2"})
        self.assertEqual(request["deadline"], self.player.budget.model_until)

    def test_nearly_expired_clock_skips_search(self):
        with patch("bot.king_plan") as search:
            self.player.play(ending(remaining=0.8), 100, threading.Event())
        search.assert_not_called()
        self.assertEqual(self.provider.requests, [])
        self.assertEqual(self.api.calls[0][0], "POST")
