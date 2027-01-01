from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from memory import MemoryStore
from review import ReviewWorker, _fit_review, _replay_events
from test_memory import open_game
from test_review import candidate, complete_review


def history(*, private=False, side="white"):
    """Include a question, repeated public messages and multiple attempts per turn."""
    response = complete_review()
    template, = response["transcript"]["moves"]
    moves, journal = [], []
    other = "black" if side == "white" else "white"
    offset = int(side == "black")
    history = [{"turn": 1, "white": [], "black": []}]
    clock = {"white_remaining": 110.5, "black_remaining": 115, "active_color": side}
    public = 0

    def add(actor, action, main, *, observe=True):
        nonlocal public
        own = actor == side
        accepted = main in ("REGULAR_MOVE", "CAPTURE_DONE")
        question = action == "ask_any"
        move = None if question else action
        turn = f"{side}:{(len(history) - 1) * 2 + 1 + offset}"
        if own and observe:
            journal.append({
                "turn": turn, "clock_at_start": clock, "referee_event_index": public,
                "recent_referee_at_start": deepcopy(history),
            })
        moves.append({
            **template, "ply": len(moves) + 1, "color": actor, "move_done": accepted,
            "question_type": "ASK_ANY" if question else "COMMON", "uci": move, "answer": {"main": main},
        })
        if own:
            answer = {"announcement": main, "move_done": accepted, "clock": clock, "game_over": False}
            if question:
                answer["has_any"] = True
            journal.append({
                "turn": turn, "action": action, "answer": answer,
                "decision": {"source": "model", "rationale": f"Reason for event {len(moves)}.", "elapsed_ms": 12},
            })
        if own or accepted or not private:
            item = {"actor": "self" if own else "opponent", "message": main, "kind": "move" if accepted else "status"}
            if own and move:
                item["move_uci"] = move
            history[-1][actor].append(item)
        public += int(accepted or not private)

    if offset:
        add(other, "g1f3", "REGULAR_MOVE")
    add(side, "e7e5" if offset else "e2e4", "REGULAR_MOVE")
    if offset:
        history.append({"turn": 2, "white": [], "black": []})
    add(other, "b2a3" if offset else "b7a6", "ILLEGAL_MOVE")
    add(other, "f2g3" if offset else "f7g6", "ILLEGAL_MOVE")
    add(other, "d2d4" if offset else "d7d5", "REGULAR_MOVE")
    if not offset:
        history.append({"turn": 2, "white": [], "black": []})
    if not private:
        add(side, "ask_any", "HAS_ANY")
    add(side, "c7d6" if offset else "c2d3", "ILLEGAL_MOVE")
    add(side, "e5d4" if offset else "e4d5", "CAPTURE_DONE", observe=not private)
    response["transcript"]["moves"] = moves
    replay, _ = _replay_events(moves, side)
    payload = {
        "own_color": side, "rule_variant": "wild16" if private else "berkeley_any",
        "replay": replay, "decision_log": journal,
    }
    return response, payload


class TimelineTests(unittest.TestCase):
    def test_join_confirmed_decisions_preserving_evidence_and_repeated_refusals(self):
        _, payload = history()
        before = deepcopy(payload)
        fitted = _fit_review(payload)
        self.assertEqual(fitted["replay_format"], "timeline")
        self.assertEqual(payload, before)
        self.assertNotIn("decision_log", fitted)
        self.assertLess(len(json.dumps(fitted, separators=(",", ":"))),
                        len(json.dumps(payload, separators=(",", ":"))))
        replay = fitted["replay"]
        self.assertEqual([e["ply"] for e in replay], list(range(1, 8)))
        self.assertEqual(replay[1:4], payload["replay"][1:4])
        self.assertEqual([e["turn_key"] for e in replay[4:]], ["white:3"] * 3)
        self.assertEqual(replay[4]["question"], "ASK_ANY")
        self.assertTrue(replay[4]["feedback"]["has_any"])
        self.assertFalse(replay[4]["feedback"]["game_over"])
        self.assertEqual(replay[5]["decision"]["rationale"], "Reason for event 6.")
        self.assertEqual(replay[6]["feedback"]["clock"], payload["decision_log"][-1]["answer"]["clock"])
        self.assertEqual(replay[4]["visible_before"]["public_count"], 4)
        visible = replay[4]["visible_before"]["updates"][0]["black"]
        self.assertEqual([item["message"] for item in visible], ["ILLEGAL_MOVE", "ILLEGAL_MOVE", "REGULAR_MOVE"])
        self.assertNotIn("move_uci", str(visible))
        for event, expected in zip(replay[5:], ("HAS_ANY", "ILLEGAL_MOVE")):
            row, = event["visible_before"]["updates"]
            self.assertEqual(row["turn"], 2)
            self.assertNotIn("black", row)
            self.assertEqual([a["message"] for a in row["white"]], [expected])

    def test_black_turn_keys_advance_only_after_acceptance(self):
        _, payload = history(side="black")
        fitted = _fit_review(payload)
        own = [e for e in fitted["replay"] if e["color"] == "black"]
        self.assertEqual([e["turn_key"] for e in own], ["black:2", "black:4", "black:4", "black:4"])
        self.assertEqual([e["ply"] for e in own], [2, 6, 7, 8])

    def test_private_attempt_does_not_invent_an_observation_or_advance_the_turn(self):
        _, payload = history(private=True)
        replay = _fit_review(payload)["replay"]
        refused, accepted = replay[-2:]
        self.assertEqual(refused["turn_key"], accepted["turn_key"])
        self.assertEqual(refused["visible_before"]["public_count"], 2)
        self.assertEqual(accepted["ply"], 6)
        self.assertNotIn("visible_before", accepted)
        self.assertNotIn("ILLEGAL_MOVE", str(refused["visible_before"]))
        self.assertEqual(accepted["decision"]["rationale"], "Reason for event 6.")

    def test_incomplete_or_contradictory_receipts_keep_the_separate_journal(self):
        for change in ("empty", "missing", "pending", "answer", "accepted", "legacy", "action", "turn", "extra"):
            with self.subTest(change=change):
                _, payload = history()
                log = payload["decision_log"]
                if change == "empty":
                    log.clear()
                elif change == "missing":
                    log.pop(1)
                elif change == "pending":
                    del log[-1]["answer"]
                elif change == "answer":
                    log[-1]["answer"]["announcement"] = "ILLEGAL_MOVE"
                elif change == "accepted":
                    log[-1]["answer"]["move_done"] = False
                elif change == "legacy":
                    log[-1]["decision"] = "Older journal."
                elif change == "extra":
                    log.append(log[-1])
                else:
                    log[-1][change] = "mismatch"
                self.assertIs(_fit_review(payload), payload)
                self.assertFalse(any("decision" in e for e in payload["replay"]))

    def test_changed_scoresheet_or_observation_turn_uses_original_log(self):
        for mismatch in ("prefix", "shrink", "turn", "unavailable"):
            _, payload = history()
            observation = payload["decision_log"][-2]
            row = observation["recent_referee_at_start"][0]
            if mismatch == "prefix":
                row["black"][0]["message"] = "Correction"
            elif mismatch == "shrink":
                row["black"].pop()
            elif mismatch == "turn":
                observation["turn"] = "white:99"
            else:
                observation["recent_referee_at_start"] = None
            self.assertIs(_fit_review(payload), payload)

    def test_duplicate_action_on_one_turn_is_ambiguous(self):
        _, payload = history()
        payload["replay"].insert(-1, deepcopy(payload["replay"][-2]))
        payload["replay"][-2]["ply"] = 7
        payload["replay"][-1]["ply"] = 8
        payload["decision_log"].insert(-2, deepcopy(payload["decision_log"][-3]))
        self.assertIs(_fit_review(payload), payload)

    def test_smaller_full_review_keeps_its_format(self):
        _, payload = history()
        payload["replay"] = payload["replay"][:1]
        payload["decision_log"] = payload["decision_log"][1:2]
        self.assertIs(_fit_review(payload), payload)

    def test_oversized_review_still_uses_compact_replay_even_when_timeline_would_fit(self):
        _, payload = history()
        bound = len(json.dumps(_fit_review(payload))) + 1
        self.assertLess(bound, len(json.dumps(payload)))
        with patch("review.MAX_REVIEW_CHARS", bound):
            compact = _fit_review(payload)
        self.assertEqual(compact["replay_format"], "compact")
        self.assertNotIn("rationale", str(compact))
        self.assertNotIn("visible_before", str(compact))
        self.assertEqual([e["ply"] for e in compact["replay"] if "decision" in e], [1, 5, 6, 7])

    def test_review_survives_restart_and_keeps_the_original_citations(self):
        response, payload = history()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "memory.sqlite3"
            store = MemoryStore(path)
            open_game(store, "match", code="PLAY23")
            for row in payload["decision_log"]:
                if "action" in row:
                    store.record_attempt("match", turn_key=row["turn"], action=row["action"],
                                         decision=row["decision"], answer=row["answer"])
                else:
                    store.record_observation("match", {
                        "your_color": "white", "turn": "white", "move_number": int(row["turn"].split(":")[1]),
                        "ply_count": row["referee_event_index"], "clock": row["clock_at_start"],
                        "referee_turns": row["recent_referee_at_start"],
                    })
            store.mark_completed("match")
            journal = store.review_context("match")
            model = Mock(return_value={"lessons": [{**candidate(), "evidence_plies": [5, 6, 7]}]})
            worker = ReviewWorker(MemoryStore(path), fetch_review=lambda _: response, model_review=model)
            self.assertTrue(worker.run_once())
            self.assertEqual(model.call_args.args[0]["replay_format"], "timeline")
            self.assertEqual(store.review_context("match"), journal)
            result = store.status()["games"][0]["result"]
            self.assertEqual(result["review_format"], "timeline")
            self.assertEqual(result["included_replay_events"], result["replay_events"])
            self.assertEqual(store.status()["lessons"][0]["evidence_plies"], [5, 6, 7])
            restarted = ReviewWorker(MemoryStore(path), fetch_review=lambda _: response, model_review=model)
            self.assertFalse(restarted.run_once())
            model.assert_called_once()
