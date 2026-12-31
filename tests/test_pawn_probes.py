import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import chess

from bot import Player
from memory import MemoryStore
from play import fallback_rank, model_context, ongoing_rejections, pawn_push_targets, project
from rules import SUPPORTED_VARIANTS
from test_player import GAME, FakeAPI, FakeProvider, state


def position(variant="berkeley", *, remaining=1000):
    actions = ["d2d3", "d2d4", "e2d3", "a3d3", "a3g3", "h1g1"]
    if variant == "crazykrieg":
        actions.extend(["N@d3", "N@a4"])
    live = state(remaining=remaining, actions=actions, ask=variant in {"crazykrieg", "berkeley_any", "english", "dutch"})
    live.update(
        your_fen="8/8/8/8/8/R7/3PP3/7K", reserve_summary={"white": {"knights": 1}, "black": {}},
        referee_turns=[{"turn": 1, "white": [], "black": [{
            "actor": "opponent", "kind": "move", "message": "Opponent move — Move complete", "move_uci": "d4d3",
        }]}, {"turn": 2, "white": [], "black": []}],
    )
    return project(live, "white", variant)


def refuse(view, action):
    row = view["referee_turns"][-1]
    entry = {"actor": "self", "kind": "illegal_move", "message": "Illegal move", "move_uci": action}
    return {
        **view, "ply_count": view["ply_count"] + int(view["rule_variant"] != "wild16"),
        "allowed_moves": [move for move in view["allowed_moves"] if move != action],
        "referee_turns": [*view["referee_turns"][:-1], {**row, "white": [*row["white"], entry]}],
    }


def context(view, pending=()):
    return model_context(
        view, attempts=fallback_rank(view, ongoing_rejections(view) | set(pending)),
        beliefs=[], lessons=[], opponent={}, budget_seconds=10,
    )


def paired_pawns(variant="berkeley"):
    view = position(variant)
    view.update(
        your_fen="8/8/8/8/2PPP3/8/8/7K w - - 0 1",
        allowed_moves=["c4d5", "e4d5", "d4d5", "e4f5", "h1g1"],
        material_summary={"white": {"pieces_remaining": 4}, "black": {"pieces_remaining": 8}},
    )
    return view


class PawnProbeTests(unittest.TestCase):
    def test_skip_other_captures_of_proven_empty_square_but_keep_pushes_and_drops(self):
        for variant in SUPPORTED_VARIANTS:
            with self.subTest(variant=variant):
                view = paired_pawns(variant)
                if variant == "crazykrieg":
                    view["allowed_moves"].append("N@d5")
                self.assertNotIn("confirmed_empty_squares_this_turn", context(view))
                retry = context(refuse(view, "c4d5"))
                self.assertEqual(retry["confirmed_empty_squares_this_turn"], ["d5"])
                expected = {"d4d5", "e4f5", "h1g1"}
                if variant == "crazykrieg":
                    expected.add("N@d5")
                if "ask_any" in view["possible_actions"]:
                    expected.add("ask_any")
                self.assertCountEqual(retry["available_attempts"], expected)

    def test_pinned_pawn_can_fail_while_another_can_capture(self):
        hidden = chess.Board("2r4k/8/8/3p4/2P1P3/8/8/2K5 w - - 0 1")
        self.assertFalse(hidden.is_legal(chess.Move.from_uci("c4d5")))
        self.assertTrue(hidden.is_legal(chess.Move.from_uci("e4d5")))
        view = paired_pawns()
        view.update(your_fen="8/8/8/8/2P1P3/8/8/2K5 w - - 0 1", allowed_moves=["c4d5", "e4d5", "c1b1"])
        retry = context(refuse(view, "c4d5"))
        self.assertNotIn("confirmed_empty_squares_this_turn", retry)
        self.assertIn("e4d5", retry["available_attempts"])

    def test_empty_target_clears_conditional_capture_without_removing_a_rook_move(self):
        view = paired_pawns()
        view.update(your_fen="8/8/8/R7/2PPP3/8/8/7K w - - 0 1")
        view["allowed_moves"].append("a5d5")
        self.assertIn("a5d5", context(view)["pawn_push_contingencies"]["d4d5"])
        retry = context(refuse(view, "c4d5"))
        self.assertNotIn("d4d5", retry.get("pawn_push_contingencies", {}))
        self.assertIn("a5d5", retry["available_attempts"])

    def test_protect_possible_en_passant_and_avoid_inference_during_check(self):
        view = paired_pawns()
        view.update(your_fen="8/8/8/2P1P3/8/8/8/7K w - - 0 1", allowed_moves=["c5d6", "e5d6", "h1g1"])
        retry = context(refuse(view, "c5d6"))
        self.assertNotIn("confirmed_empty_squares_this_turn", retry)
        self.assertIn("e5d6", retry["available_attempts"])
        for reply in ("", "Opponent move — Move complete · Check on file"):
            view = paired_pawns()
            view["referee_turns"][0]["black"][0]["message"] = reply
            self.assertNotIn("confirmed_empty_squares_this_turn", context(refuse(view, "c4d5")))

    def test_unconfirmed_intents_and_earlier_turns_never_prove_an_empty_square(self):
        view = paired_pawns()
        self.assertIn("e4d5", context(view, ["c4d5"])["available_attempts"])
        later = refuse(view, "c4d5")
        later["move_number"] += 2
        later["referee_turns"][-1]["black"] = view["referee_turns"][0]["black"]
        self.assertIn("e4d5", context(later)["available_attempts"])
        self.assertNotIn("confirmed_empty_squares_this_turn", context(later))

    def test_black_promotion_capture_rejection_excludes_all_pawns_on_that_target(self):
        view = paired_pawns()
        view.update(
            your_fen="7k/8/8/8/8/8/2p1p3/8 b - - 0 1", your_color="black", turn="black", move_number=4,
            allowed_moves=["c2d1q", "e2d1q", "e2d1b", "e2e1q", "h8h7"],
        )
        row = view["referee_turns"][-1]
        row["white"] = view["referee_turns"][0]["black"]
        row["black"] = [{"actor": "self", "kind": "illegal_move", "move_uci": "c2d1q"}]
        retry = context(view)
        self.assertEqual(retry["confirmed_empty_squares_this_turn"], ["d1"])
        self.assertCountEqual(retry["available_attempts"], ["e2e1q", "h8h7"])

    def test_recheck_planned_backups_after_a_public_capture_refusal(self):
        view = paired_pawns()
        api = FakeAPI([view, refuse(view, "c4d5")], [
            {"move_done": False, "announcement": "ILLEGAL_MOVE"}, {"move_done": True},
        ])
        provider = FakeProvider({"attempts": ["c4d5", "e4d5", "e4f5"], "rationale": "", "hypotheses": []})
        with TemporaryDirectory() as folder:
            player = Player({**GAME, "rule_variant": "berkeley"}, api, MemoryStore(Path(folder) / "db"), provider,
                            now=lambda: 100)
            player.play(view, 100, threading.Event())
        self.assertEqual(len(provider.requests), 1)
        self.assertEqual([call[2]["uci"] for call in api.calls if call[0] == "POST"], ["c4d5", "e4f5"])

    def test_propose_conditional_captures_then_recheck_the_blocked_path_in_all_variants(self):
        for variant in SUPPORTED_VARIANTS:
            with self.subTest(variant=variant):
                before = position(variant)
                plan = context(before)
                self.assertCountEqual(plan["pawn_push_contingencies"]["d2d3"], ["a3d3", "e2d3"])
                self.assertNotIn("confirmed_pawn_blockers", plan)
                self.assertNotIn("d4d3", str(plan))
                retry = context(refuse(before, "d2d3"))
                self.assertEqual(retry["confirmed_pawn_blockers"], ["d3"])
                self.assertNotIn("pawn_push_contingencies", retry)
                moves = retry["available_attempts"]
                self.assertEqual(moves[0], "e2d3")
                self.assertIn("a3d3", moves)
                self.assertTrue({"d2d4", "a3g3", "N@d3"}.isdisjoint(moves))
                if variant == "crazykrieg":
                    self.assertIn("N@a4", moves)
                if "ask_any" in before["possible_actions"]:
                    self.assertIn("ask_any", moves)

    def test_black_pawn_file_pin_and_moving_in_the_wrong_direction(self):
        view = position()
        view.update(your_fen="3k4/3p4/8/8/8/8/8/8 b - - 0 1", your_color="black", turn="black", move_number=4)
        view["referee_turns"][-1]["white"] = view["referee_turns"][0]["black"]
        self.assertEqual(pawn_push_targets(view, ["d7d6", "d7d5", "d7e6", "d7d8", "d7d6q"]), {"d7d6": "d6"})

    def test_rejection_could_be_a_pin_or_an_unanswered_check(self):
        for king in ("8/8/8/8/8/8/3P2K1/8", "8/8/8/8/8/8/3P4/2K5"):
            view = position()
            view["your_fen"] = king + " w - - 0 1"
            self.assertFalse(pawn_push_targets(view, ["d2d3"]))
        view = position()
        view["referee_turns"][0]["black"][0]["message"] += " · Knight check"
        self.assertFalse(pawn_push_targets(view, ["d2d3"]))
        view["referee_turns"] = []
        self.assertFalse(pawn_push_targets(view, ["d2d3"]))

    def test_intents_and_last_turn_refusals_prove_nothing(self):
        view = position()
        unresolved = context(view, pending=["d2d3"])
        self.assertNotIn("confirmed_pawn_blockers", unresolved)
        self.assertIn("d2d4", unresolved["available_attempts"])
        self.assertIn("a3g3", unresolved["available_attempts"])
        later = refuse(view, "d2d3")
        later["move_number"] += 2
        later["referee_turns"][-1]["black"] = view["referee_turns"][0]["black"]
        self.assertNotIn("confirmed_pawn_blockers", context(later))

    def test_refused_capture_promotion_rules_out_only_that_route(self):
        view = position()
        view.update(your_fen="8/3P4/8/8/8/8/8/7K w - - 0 1",
                    allowed_moves=["d7c8q", "d7c8n", "d7c8r", "d7c8b", "d7d8q", "d7e8q"])
        self.assertIn("d7c8n", context(view, pending=["d7c8q"])["available_attempts"])
        retry = context(refuse(view, "d7c8q"))
        self.assertNotIn("confirmed_pawn_blockers", retry)
        self.assertCountEqual(retry["available_attempts"], ["d7d8q", "d7e8q"])

    def test_forward_promotion_and_diagonal_refusals_do_not_exhaust_other_options(self):
        view = position()
        view.update(your_fen="8/3P4/8/8/8/8/8/7K w - - 0 1",
                    allowed_moves=["d7d8q", "d7d8n", "d7e8q", "d7e8n", "h1g1"])
        after_push = refuse(view, "d7d8q")
        plan = context(after_push)
        self.assertEqual(plan["confirmed_pawn_blockers"], ["d8"])
        self.assertCountEqual(plan["available_attempts"], ["d7e8q", "d7e8n", "h1g1"])
        self.assertEqual(context(refuse(after_push, "d7e8q"))["available_attempts"], ["h1g1"])

    def test_low_clock_uses_a_pawn_capture_of_the_blocker_without_inference(self):
        view = refuse(position(remaining=3), "d2d3")
        api, provider = FakeAPI([], [{"move_done": True}]), FakeProvider()
        with TemporaryDirectory() as folder:
            player = Player({**GAME, "rule_variant": "berkeley"}, api, MemoryStore(Path(folder) / "db"), provider,
                            now=lambda: 100)
            player.play(view, 100, threading.Event())
        self.assertFalse(provider.requests)
        self.assertEqual(api.calls[0][2], {"uci": "e2d3"})

    def test_skip_a_blocked_planned_backup_without_requesting_another_plan(self):
        view = position("wild16")
        api = FakeAPI([view, refuse(view, "d2d3")], [
            {"move_done": False, "announcement": "ILLEGAL_MOVE"}, {"move_done": True},
        ])
        provider = FakeProvider({"attempts": ["d2d3", "a3g3", "e2d3"], "rationale": "", "hypotheses": []})
        with TemporaryDirectory() as folder:
            player = Player({**GAME, "rule_variant": "wild16"}, api, MemoryStore(Path(folder) / "db"), provider,
                            now=lambda: 100)
            player.play(view, 100, threading.Event())
        request, = provider.requests
        self.assertIn("e2d3", request["context"]["pawn_push_contingencies"]["d2d3"])
        self.assertEqual([call[2]["uci"] for call in api.calls if call[0] == "POST"], ["d2d3", "e2d3"])
