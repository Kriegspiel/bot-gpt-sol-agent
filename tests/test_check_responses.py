import unittest

from play import check_responses, fallback_rank, project
from test_player import state


class CheckResponsesTests(unittest.TestCase):
    def test_each_diagonal_depends_on_the_kings_quadrant(self):
        for king, long, short in (
            ("b2", "f6", "a3"), ("b7", "e4", "a6"),
            ("g2", "c6", "h3"), ("g7", "b2", "h6"),
        ):
            for direction, target in (("long", long), ("short", short)):
                with self.subTest(king=king, direction=direction):
                    actions = ["N@" + long, "N@" + short, "N@e3"]
                    self.assertEqual(
                        check_responses(f"Check on {direction} diagonal", {king: "k"}, actions),
                        ["N@" + target],
                    )

    def test_check_types_include_dutch_knight_wording_and_double_check(self):
        pieces = {"e1": "k", "b1": "n", "e2": "r"}
        attempts = ["ask_any", "e1d2", "e1g1", "b1c3", "e2e5", "e2f2", "N@f3", "N@b1", "N@e3", "e2f3"]
        for check, extra in (
            ("Check on file", ["e2e5", "N@e3"]),
            ("Check on rank", ["N@b1"]),
            ("Check by knight", ["e2f3"]),
            ("Knight check", ["e2f3"]),
            ("Double check · Check on file · Check by knight", []),
        ):
            with self.subTest(check=check):
                self.assertEqual(
                    check_responses("Opponent move — Move complete · " + check, pieces, attempts),
                    ["ask_any", "e1d2", *extra],
                )

    def test_en_passant_can_remove_a_checking_pawn_off_the_destination(self):
        for king, pawn, attempt in (("e4", "e5", "e5d6"), ("e5", "e4", "e4d3")):
            with self.subTest(king=king):
                self.assertEqual(
                    check_responses("Check on long diagonal", {king: "k", pawn: "p"}, ["a1a2", attempt]),
                    [attempt],
                )

    def test_unknown_or_inconsistent_feedback_keeps_remaining_attempts(self):
        for message in ("", "Checkmate", "Check on file"):
            with self.subTest(message=message):
                self.assertEqual(check_responses(message, {"g8": "k"}, ["a2a4"]), ["a2a4"])

    def test_only_the_preceding_opponent_move_governs_check_and_recapture(self):
        live = state(actions=("d2d4", "e2e4", "e1d1"), ask=False)
        live["referee_turns"] = [
            {"turn": 1, "white": [], "black": [
                {"actor": "opponent", "kind": "capture", "message": "Opponent move — Capture done at E4 · Check on file"},
            ]},
            {"turn": 2, "white": [
                {"actor": "self", "kind": "status", "message": "No pawn captures"},
                {"actor": "self", "kind": "illegal_move", "message": "Illegal move", "move_uci": "e1f1"},
            ], "black": []},
        ]
        self.assertEqual(fallback_rank(project(live, "white"), set()), ["e2e4", "e1d1"])
        live["move_number"] = 5
        live["referee_turns"][-1]["black"] = [
            {"actor": "opponent", "kind": "move", "message": "Opponent move — Move complete"},
        ]
        # A stale capture bonus would rank e2e4 first.
        self.assertEqual(fallback_rank(project(live, "white"), set()), ["d2d4", "e2e4", "e1d1"])

    def test_black_sees_white_check_in_same_scoresheet_row(self):
        live = state(actions=("g7f8", "g7h6", "a7a5", "b7b5", "d8d4"), ask=False)
        live.update(
            turn="black", your_color="black", move_number=4, your_fen="3r4/pp4k1/8/8/8/8/8/8",
            referee_turns=[{"turn": 2, "black": [], "white": [
                {"actor": "opponent", "kind": "move", "message": "Opponent move — Move complete · Check on short diagonal"},
            ]}],
        )
        projected = project(live, "black", "berkeley")
        self.assertEqual(fallback_rank(projected, {"g7h6"}), ["g7f8"])
