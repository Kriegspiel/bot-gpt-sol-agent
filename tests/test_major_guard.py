import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import chess
import requests

from bot import Player
from endgame import guarded_major_alternative, guarded_major_slides
from memory import MemoryStore
from play import fallback_rank, project
from rules import SUPPORTED_VARIANTS
from test_pawn_probes import refuse
from test_player import GAME, FakeAPI, FakeProvider, state


def ending(
    board="8/8/8/3R4/4K3/8/8/8", actions=("d5d6", "d5e5", "d5d4", "e4f4"),
    *, side="white", variant="wild16", remaining=900, reply="Move complete",
):
    opponent = "black" if side == "white" else "white"
    live = state(remaining=remaining, actions=actions, ask=False, active_color=side)
    own = {"kind": "move", "actor": "self", "message": "Move attempt — Move complete"}
    other = {"kind": "capture" if "Capture" in reply else "move", "actor": "opponent",
             "message": "Opponent move — " + reply, "move_uci": "a2a3"}
    turns = [{"turn": 15, side: [own], opponent: []}, {"turn": 16, side: [], opponent: []}]
    turns[int(side == "black")][opponent].append(other)
    live.update(
        your_color=side, turn=side, your_fen=board, move_number=31 + int(side == "black"),
        referee_turns=turns, material_summary={c: {"pieces_remaining": 2} for c in ("white", "black")},
        reserve_summary={"white": {}, "black": {}},
    )
    return project(live, side, variant)


class MajorGuardTests(unittest.TestCase):
    def test_preserve_the_order_of_listed_supported_moves(self):
        view = ending()
        moves = view["allowed_moves"]
        self.assertEqual(guarded_major_slides(view, moves), ["d5e5", "d5d4"])
        self.assertEqual(guarded_major_alternative(view, moves), "d5e5")
        self.assertEqual(guarded_major_alternative(view, ["d5d6", "d5d4", "d5e5"]), "d5d4")
        for plan in ([], ["d5d6"], ["d5d6", "e4f4"], ["e4f4", "d5e5"], ["d5e5", "d5d4"]):
            self.assertIsNone(guarded_major_alternative(view, plan))

    def test_black_queen_stays_supported_after_a_quiet_white_reply(self):
        view = ending("8/8/8/3kq3/8/8/8/8", ["e5f5", "e5d4"], side="black")
        self.assertEqual(guarded_major_alternative(view, view["allowed_moves"]), "e5d4")
        view["move_number"] += 2
        self.assertEqual(guarded_major_slides(view, view["allowed_moves"]), [])

    def test_preserve_check_replies_recaptures_and_mating_followups(self):
        for reply in ("Capture done at D6", "Move complete · Check on file", "Move complete · Check by knight"):
            view = ending(reply=reply)
            self.assertEqual(guarded_major_slides(view, view["allowed_moves"]), [])
        view = ending()
        view["referee_turns"][0]["white"][0]["message"] += " · Check on file"
        self.assertIsNone(guarded_major_alternative(view, view["allowed_moves"]))

    def test_only_wild16_and_berkeley_with_two_pieces_each_and_an_adjacent_major(self):
        for variant in SUPPORTED_VARIANTS:
            view = ending(variant=variant)
            self.assertEqual(bool(guarded_major_slides(view, view["allowed_moves"])), variant in {"wild16", "berkeley"})
        for side in ("black", "white"):
            for count in (1, 3, None):
                view = ending()
                view["material_summary"][side]["pieces_remaining"] = count
                self.assertEqual(guarded_major_slides(view, view["allowed_moves"]), [])
        for board in ("8/8/8/3R4/8/4K3/8/8", "8/8/8/3B4/4K3/8/8/8", "8/8/8/3R4/4K3/8/P7/8"):
            view = ending(board)
            self.assertEqual(guarded_major_slides(view, view["allowed_moves"]), [])

    def test_edge_kings_get_advice_only(self):
        for board, moves in (("8/8/8/8/8/8/3R4/4K3", ["d2d4", "d2e2"]),
                             ("8/8/8/KR6/8/8/8/8", ["b5d5", "b5b4"]),
                             ("6RK/8/8/8/8/8/8/8", ["g8d8", "g8g7"])):
            view = ending(board, moves)
            self.assertEqual(guarded_major_slides(view, moves), [moves[1]])
            self.assertIsNone(guarded_major_alternative(view, moves))

    def test_preserve_possible_mates_even_with_an_enemy_blocking_its_king(self):
        for fen, moves in (("8/8/8/8/2R5/1K6/p7/k7 w - - 1 2", ["c4c1", "c4c3"]),
                           ("8/8/5Q2/5K1k/8/8/8/4b3 w - - 1 2", ["f6h8", "f6g6"])):
            full = chess.Board(fen)
            own = full.copy()
            for square in chess.scan_forward(own.occupied_co[chess.BLACK]):
                own.remove_piece_at(square)
            view = ending(own.board_fen(), moves)
            full.push_uci(moves[0])
            self.assertTrue(full.is_checkmate())
            self.assertEqual(guarded_major_slides(view, moves), [moves[1]])
            self.assertIsNone(guarded_major_alternative(view, moves))


class MajorGuardLoopTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.memory = MemoryStore(Path(folder.name) / "db.sqlite3")
        self.provider = FakeProvider()
        self.api = FakeAPI([], [{"move_done": True}])
        self.player = Player({**GAME, "rule_variant": "wild16"}, self.api, self.memory, self.provider,
                             now=lambda: 100)

    def plan(self, refreshed, moves):
        self.api.states.append(refreshed)
        self.provider.responses.append({"attempts": moves, "hypotheses": ["Maybe blocked."], "rationale": "Attack."})

    def play(self, view):
        self.player.play(view, 100, threading.Event())
        return [c[2]["uci"] for c in self.api.calls if c[0] == "POST"]

    def test_private_refusal_restores_original_choice_without_another_request(self):
        # After an adjacent move fails, a capture along the diagonal
        # pin is still possible. An off-line rook slide could not work.
        view = ending("8/8/8/3Q4/4K3/8/8/8", ["d5c6", "d5e5", "d5d4", "e4f4"])
        self.plan(view, view["allowed_moves"])
        self.api.answers.insert(0, {"move_done": False, "announcement": "ILLEGAL_MOVE"})
        self.api.states.append(refuse(view, "d5e5"))
        self.assertEqual(self.play(view), ["d5e5", "d5c6"])
        request, = self.provider.requests
        context = request["context"]
        self.assertCountEqual(context["last_major_support"]["moves"], ["d5e5", "d5d4"])
        self.assertNotIn("a2a3", str(context))
        self.assertCountEqual(context["available_attempts"], view["allowed_moves"])
        self.assertEqual(request["deadline"], self.player.budget.model_until)
        self.assertEqual(self.player.beliefs, [])
        journal = self.memory.review_context(GAME["game_id"])
        first, second = [row["decision"] for row in journal if "action" in row]
        self.assertEqual(first["reason"], "guarded_major_alternative")
        self.assertEqual(first["rationale"], "")
        self.assertEqual(second["reason"], "planned_alternative")

    def test_edge_hint_does_not_override_the_model(self):
        view = ending("8/8/8/8/8/8/3R4/4K3", ["d2d4", "d2e2"])
        self.plan(view, view["allowed_moves"])
        self.assertEqual(self.play(view), ["d2d4"])
        hint = self.provider.requests[0]["context"]["last_major_support"]
        self.assertEqual(hint["moves"], ["d2e2"])
        self.assertIn("edge", hint["note"])
        self.assertEqual(self.player.beliefs, ["Maybe blocked."])

    def test_cannot_insert_a_move_absent_from_the_plan(self):
        view = ending()
        self.plan(view, ["d5d6", "e4f4"])
        self.assertEqual(self.play(view), ["d5d6"])

    def test_recheck_referee_options_after_planning(self):
        view = ending()
        self.plan({**view, "allowed_moves": ["d5d6"]}, view["allowed_moves"])
        self.assertEqual(self.play(view), ["d5d6"])

    def test_prior_refusal_disables_both_hint_and_reordering(self):
        view = refuse(ending(), "e4f4")
        self.plan(view, ["d5d6", "e4f4", "d5e5"])
        self.assertEqual(self.play(view), ["d5d6"])
        context = self.provider.requests[0]["context"]
        self.assertNotIn("last_major_support", context)
        self.assertNotIn("e4f4", context["available_attempts"])

    def test_guarded_rook_refusal_disproves_the_original_off_line_move(self):
        view = ending()
        self.plan(view, view["allowed_moves"])
        self.api.answers.insert(0, {"move_done": False, "announcement": "ILLEGAL_MOVE"})
        self.api.states.append(refuse(view, "d5e5"))
        self.assertEqual(self.play(view), ["d5e5", "e4f4"])
        self.assertEqual(len(self.provider.requests), 1)

    def test_uncertain_submission_stops_and_is_excluded_on_resumption(self):
        view = ending()
        self.plan(view, view["allowed_moves"])
        self.api.answers.insert(0, requests.Timeout())
        self.assertEqual(self.play(view), ["d5e5"])
        self.plan(view, view["allowed_moves"])
        self.assertEqual(self.play(view), ["d5e5", "d5d6"])
        context = self.provider.requests[1]["context"]
        self.assertNotIn("last_major_support", context)
        self.assertNotIn("d5e5", context["available_attempts"])

    def test_local_fallback_reorders_when_time_permits(self):
        view = ending("8/8/8/8/2R5/1K6/8/8", ["c4d4", "c4c3"], remaining=3)
        self.assertEqual(fallback_rank(view, set())[0], "c4d4")
        self.assertEqual(self.play(view), ["c4c3"])
        self.assertEqual(self.provider.requests, [])

    def test_skip_when_nearly_out_of_time(self):
        view = ending("8/8/8/8/2R5/1K6/8/8", ["c4d4", "c4c3"], remaining=0.8)
        self.assertEqual(self.play(view), ["c4d4"])
        self.assertEqual(self.provider.requests, [])
