from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from memory import MemoryStore
from review import MAX_REVIEW_CHARS, ReviewWorker, validate_lessons


FULL_FEN = "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1"
OWN_FEN = "8/8/8/8/3P4/8/PPP1PPPP/RNBQKBNR b - - 0 1"


def complete_review():
    return {
        "game": {
            "game_id": "match",
            "game_code": "PLAY23",
            "rule_variant": "berkeley_any",
            "state": "completed",
            "white": {"username": "agent_gpt_sol"},
            "black": {"username": "opponent"},
            "result": {"winner": "white", "reason": "checkmate"},
        },
        "transcript": {
            "game_id": "match",
            "rule_variant": "berkeley_any",
            "viewer_color": "white",
            "moves": [{
                "ply": 1, "color": "white", "question_type": "COMMON", "uci": "d2d4", "move_done": True,
                "answer": {"main": "OK", "capture_square": None},
                "replay_fen": {"full": FULL_FEN, "white": OWN_FEN, "black": "black perspective"},
            }],
        },
    }


def candidate():
    return {
        "scope": "general", "phase": "opening", "confidence": "medium",
        "observation": "An accepted center pawn move opened development options.",
        "adjustment": "Consider central development when the center is not already contested.",
        "evidence_plies": [1],
    }


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = MemoryStore(Path(self.directory.name) / "memory.sqlite3")
        self.store.open_game(
            "match", game_code="PLAY23", variant="berkeley_any", own_color="white",
            opponent_key="stable-opponent", opponent_role="bot", opponent_elo=1500,
        )
        self.store.mark_completed("match")

    def test_review_uses_full_replay_and_publishes_only_validated_lessons(self):
        response = complete_review()
        fetch = Mock(return_value=response)
        valid = candidate()
        model = Mock(return_value={"lessons": [
            valid,
            {**valid, "observation": FULL_FEN, "adjustment": "Save board information for exposed positions."},
            {**valid, "evidence_plies": [2], "adjustment": "Probe with a pawn when development is blocked."},
        ]})
        self.store.record_attempt(
            "match", turn_key="white:0", action="d2d4", answer={"move_done": True},
            decision={"source": "model", "rationale": "Contests the center."},
        )
        worker = ReviewWorker(self.store, fetch_review=fetch, model_review=model)

        self.assertTrue(worker.run_once())
        fetch.assert_called_once_with("match")
        payload = model.call_args.args[0]
        self.assertEqual(payload["game_id"], "match")
        self.assertEqual(payload["replay"][0]["full_fen_after"], FULL_FEN)
        self.assertEqual(payload["replay"][0]["own_fen_after"], OWN_FEN)
        self.assertNotIn("black perspective", str(payload))
        data = self.store.status()
        self.assertNotIn(FULL_FEN, str(data))
        published, = data["lessons"]
        self.assertEqual(published["status"], "approved")
        live_advice, = self.store.open_game(
            "next", variant="berkeley_any", own_color="white",
            opponent_key="stable-opponent", opponent_role="bot",
        )
        self.assertEqual(live_advice["id"], published["id"])
        self.assertEqual(live_advice["adjustment"], valid["adjustment"])
        self.assertNotIn("evidence_plies", live_advice)
        self.assertEqual(data["games"][0]["result"]["accepted_moves"], 1)
        self.assertEqual(data["games"][0]["result"]["model_attempts"], 1)
        self.assertFalse(worker.run_once())
        model.assert_called_once()

    def test_review_requires_completed_own_game_and_exact_archive(self):
        game = self.store.pending_games()[0]
        changes = [
            ("game", "state", "active"),
            ("game", "white", {"username": "other"}),
            ("game", "game_code", "ELSE23"),
            ("game", "game_id", "not-match"),
            ("transcript", "viewer_color", "black"),
            ("transcript", "game_id", "not-match"),
        ]
        for section, key, wrong_value in changes:
            with self.subTest(section=section, key=key):
                response = complete_review()
                response[section][key] = wrong_value
                model = Mock()
                worker = ReviewWorker(self.store, fetch_review=lambda _: response, model_review=model)
                self.assertFalse(worker.review_game(game))
                model.assert_not_called()
        self.assertEqual(self.store.status()["lessons"], [])

    def test_memory_advice_rejects_private_replay_and_invalid_evidence(self):
        game = self.store.pending_games()[0]
        for field, value in (
            ("observation", FULL_FEN),
            ("observation", "4k3/8/8/8/3Q~4/8/8/4K3[Pb] w - - 0 1"),
            ("adjustment", "Play d2d4 here"), ("adjustment", "Try N@e4"),
            ("adjustment", "Replay PLAY23"), ("evidence_plies", [2]), ("evidence_plies", [True]),
            ("evidence_plies", []),
        ):
            with self.subTest(field=field, value=value):
                note = deepcopy(candidate())
                note[field] = value
                self.assertEqual(validate_lessons({"lessons": [note]}, game=game, replay_events=1), [])
        self.assertEqual(validate_lessons({"lessons": [candidate()]}, game=game, replay_events=1), [candidate()])

    def test_disabling_persists_without_running_review(self):
        self.store.set_enabled(False)
        model, fetch = Mock(), Mock()
        worker = ReviewWorker(self.store, fetch_review=fetch, model_review=model)
        self.assertFalse(worker.run_once())
        fetch.assert_not_called()
        model.assert_not_called()

    def test_compact_journal_matches_confirmed_actions_by_turn_and_referee_result(self):
        response = complete_review()
        template, = response["transcript"]["moves"]
        moves = []
        journal = [{"recent_referee_at_start": ["★" * 50_000]}]
        # Two uses of the same probe. Questions and private retries advance
        # the replay index but leave the accepted-move counter unchanged.
        for ply, (turn, side, action, main, accepted) in enumerate((
            (1, "white", "ask_any", "HAS_ANY", False),
            (1, "white", "c2d3", "ILLEGAL_MOVE", False),
            (1, "white", "d2d4", "REGULAR_MOVE", True),
            (2, "black", "b7a6", "ILLEGAL_MOVE", False),
            (2, "black", "e7e5", "REGULAR_MOVE", True),
            (3, "white", "c2d3", "ILLEGAL_MOVE", False),
            (3, "white", "g1f3", "REGULAR_MOVE", True),
        ), 1):
            moves.append({
                **template, "ply": ply, "color": side, "answer": {"main": main}, "move_done": accepted,
                "question_type": "ASK_ANY" if action == "ask_any" else "COMMON",
                "uci": None if action == "ask_any" else action,
            })
            if side == "white":
                journal.append({
                    "turn": f"white:{turn}", "action": action,
                    "decision": {"source": "model", "elapsed_ms": 10 * ply, "rationale": "omit this summary"},
                    "answer": {"announcement": main, "move_done": accepted},
                })
        # Never attribute an uncertain or contradictory receipt to the replay.
        journal[-1].pop("answer")
        journal[3]["answer"]["announcement"] = "CAPTURE_DONE"
        response["transcript"]["moves"] = moves
        model = Mock(return_value={"lessons": [{**candidate(), "evidence_plies": [6]}]})
        worker = ReviewWorker(self.store, fetch_review=lambda _: response, model_review=model)
        with patch.object(self.store, "review_context", return_value=journal[::-1]):
            self.assertTrue(worker.run_once())
        model.assert_called_once()
        payload = model.call_args.args[0]
        self.assertEqual(payload["replay_format"], "compact")
        self.assertNotIn("decision_log", payload)
        self.assertNotIn("omit this summary", str(payload))
        self.assertEqual([event["ply"] for event in payload["replay"]], list(range(1, 8)))
        linked = {e["ply"]: e["decision"]["elapsed_ms"] for e in payload["replay"] if "decision" in e}
        self.assertEqual(linked, {1: 10, 2: 20, 6: 60})
        result = self.store.status()["games"][0]["result"]
        self.assertEqual(result["unconfirmed_attempts"], 1)
        self.assertEqual(result["included_replay_events"], 7)
        self.assertEqual(self.store.status()["lessons"][0]["evidence_plies"], [6])

    def test_hundreds_of_events_fit_in_one_review_after_deduplicating_observations(self):
        response = complete_review()
        template, = response["transcript"]["moves"]
        moves, journal = [], []
        for turn in range(1, 225):
            side = "white" if turn % 2 else "black"
            probe = turn <= (36 if side == "white" else 180)
            for accepted in ([False, True] if probe else [True]):
                action = "d2d4" if accepted else "d2e3"
                main = "REGULAR_MOVE" if accepted else "ILLEGAL_MOVE"
                moves.append({
                    **template, "ply": len(moves) + 1, "color": side, "uci": action,
                    "answer": {"main": main}, "move_done": accepted,
                })
                if side == "white":
                    journal.append({"recent_referee_at_start": [{"message": "Move complete"}] * 70})
                    journal.append({
                        "turn": f"white:{turn}", "action": action, "decision": {"source": "model"},
                        "answer": {"announcement": main, "move_done": accepted},
                    })
        response["transcript"]["moves"] = moves
        model = Mock(return_value={"lessons": []})
        worker = ReviewWorker(self.store, fetch_review=lambda _: response, model_review=model)
        with patch.object(self.store, "review_context", return_value=journal):
            self.assertTrue(worker.run_once())
        model.assert_called_once()
        payload = model.call_args.args[0]
        self.assertLessEqual(len(json.dumps(payload)), MAX_REVIEW_CHARS)
        self.assertEqual(payload["replay_format"], "compact")
        self.assertEqual([e["ply"] for e in payload["replay"]], list(range(1, 333)))
        self.assertEqual(sum("decision" in e for e in payload["replay"]), 130)

    def test_long_excerpts_preserve_boards_original_numbers_and_only_included_citations(self):
        response = complete_review()
        template, = response["transcript"]["moves"]
        moves = []
        accepted = 0
        for i in range(1600):
            # Each excerpt starts with an unchanged board after a refused try.
            done = i % 8 != 0
            side = "white" if accepted % 2 == 0 else "black"
            accepted += done
            answer = {"main": "REGULAR_MOVE" if done else "ILLEGAL_MOVE"}
            if 1080 <= i < 1088 and done:
                answer["special"] = "CHECK_FILE"
            moves.append({
                **template, "ply": i + 1, "color": side, "move_done": done, "answer": answer,
                "replay_fen": {"full": FULL_FEN[:-1] + str(accepted + 1), "white": OWN_FEN},
            })
        response["transcript"]["moves"] = moves

        def review_excerpt(payload):
            events = payload["replay"]
            numbers = [event["ply"] for event in events]
            self.assertEqual(payload["replay_format"], "excerpts")
            self.assertEqual(payload["total_replay_events"], len(moves))
            self.assertLessEqual(len(json.dumps(payload)), MAX_REVIEW_CHARS)
            self.assertEqual(numbers, sorted(set(numbers)))
            self.assertEqual((numbers[0], numbers[-1]), (1, len(moves)))
            self.assertIn(1088, numbers)
            self.assertLess(len(numbers), len(moves))
            for previous, current in zip(events, events[1:]):
                if current["ply"] != previous["ply"] + 1:
                    expected = moves[current["ply"] - 2]["replay_fen"]
                    self.assertEqual(current["full_fen_before"], expected["full"])
                    self.assertEqual(current["own_fen_before"], expected["white"])
            missing = min(set(range(1, len(moves) + 1)) - set(numbers))
            return {"lessons": [
                {**candidate(), "evidence_plies": [missing], "adjustment": "Omitted evidence."},
                {**candidate(), "evidence_plies": [1, missing], "adjustment": "Partially omitted evidence."},
                {**candidate(), "evidence_plies": [len(moves), 1]},
            ]}

        model = Mock(side_effect=review_excerpt)
        worker = ReviewWorker(self.store, fetch_review=lambda _: response, model_review=model)
        self.assertTrue(worker.run_once())
        self.assertFalse(worker.run_once())
        model.assert_called_once()
        status = self.store.status()
        lesson, = status["lessons"]
        self.assertEqual(lesson["evidence_plies"], [1, len(moves)])
        result = status["games"][0]["result"]
        self.assertEqual(result["review_format"], "excerpts")
        self.assertEqual(result["replay_events"], len(moves))
        self.assertEqual(result["included_replay_events"], len(model.call_args.args[0]["replay"]))

    def test_unrepresentable_event_is_not_sent_or_requeued(self):
        response = complete_review()
        response["transcript"]["moves"][0]["replay_fen"]["full"] = "x" * MAX_REVIEW_CHARS
        model = Mock()
        worker = ReviewWorker(self.store, fetch_review=lambda _: response, model_review=model)
        self.assertTrue(worker.run_once())
        self.assertEqual(self.store.status()["games"][0]["last_error"], "replay_exceeds_review_limit")
        self.assertFalse(worker.run_once())
        model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
