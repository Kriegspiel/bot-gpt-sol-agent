import sqlite3
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from bot import Player
from memory import MemoryStore
from play import lesson_checkpoint, project
from test_memory import embedding, lesson, open_game
from test_player import GAME, FakeAPI, FakeProvider, completed_future, state


def position(completed=34, *, remaining=1500, enemy=9):
    raw = state(remaining=remaining, ask=False)
    raw.update(move_number=completed * 2 + 1, ply_count=completed * 3)
    raw["material_summary"]["black"]["pieces_remaining"] = enemy
    raw["referee_turns"] = [
        {"turn": 34, "white": [{"actor": "self", "kind": "capture"}], "black": []},
    ] if completed >= 34 else []
    return project(raw, "white")


def ending(scope="general", confidence="high"):
    return {**lesson(scope), "phase": "endgame", "confidence": confidence}


class CheckpointTests(unittest.TestCase):
    def test_reconstructs_crossing_after_more_captures_and_ignores_refusals(self):
        live = position(37, enemy=7)
        live["referee_turns"].extend([
            {"turn": 35, "white": [{"kind": "illegal_move"}], "black": [{"kind": "capture"}]},
            {"turn": 37, "white": [{"kind": "capture"}], "black": [{"kind": "status"}]},
        ])
        self.assertEqual(lesson_checkpoint(live, 10), 34)
        self.assertEqual(lesson_checkpoint(position(40), 10), 40)
        self.assertEqual(lesson_checkpoint(position(41), 10), 40)

    def test_black_can_see_the_transition_before_the_full_move_ends(self):
        live = position(36)
        live.update(your_color="black", turn="black", move_number=74, your_fen="4k3/3pp3/8/8/8/8/8/8 b - - 0 1")
        live["material_summary"]["white"]["pieces_remaining"] = 9
        live["referee_turns"] = [
            {"turn": 37, "white": [{"actor": "opponent", "kind": "capture"}], "black": []},
        ]
        self.assertEqual(lesson_checkpoint(live, 10), 36)
        live["referee_turns"][0]["turn"] = 31
        self.assertEqual(lesson_checkpoint(live, 10), 30)

    def test_requires_public_crossing_and_monotone_material(self):
        unknown_turn = position()
        unknown_turn["referee_turns"][0]["turn"] = None
        for live in (
            position(enemy=10), position(enemy=None), position(enemy=8), unknown_turn,
            {**position(), "referee_turns": []}, {**position(), "rule_variant": "crazykrieg"},
        ):
            self.assertEqual(lesson_checkpoint(live, 10), 30)


class EndgameLessonTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "memory.sqlite3"
        self.store = MemoryStore(self.path)

    def publish(self, game_id, notes, **options):
        open_game(self.store, game_id, **options)
        self.store.mark_completed(game_id)
        game = next(g for g in self.store.pending_games() if g["game_id"] == game_id)
        self.assertTrue(self.store.finish_review(game, notes))
        return [note["id"] for note in self.store.status()["lessons"] if note["game_id"] == game_id]

    def test_keeps_semantic_order_and_both_opponent_slots(self):
        best, = self.publish("first", [ending()])
        self.publish("next", [ending(confidence="medium"), ending("opponent"), lesson("opponent")])
        ids = self.publish("more", [lesson()] * 4)
        self.store.save_lesson_embeddings([(i, embedding(k)) for k, i in enumerate(ids)])
        open_game(self.store, "current")
        before = self.store.refresh_lessons("current", 30, query_vector=embedding(3))
        self.assertEqual([note["scope"] for note in before], ["opponent"] * 2 + ["general"] * 4)
        self.assertEqual(before[2]["id"], ids[3])
        after = self.store.refresh_lessons("current", 34, endgame=True)
        self.assertEqual(after[:-1], before[:5])
        self.assertEqual(after[-1]["id"], best)
        self.assertEqual(set(after[-1]), set(before[-1]))
        self.assertTrue(self.store.rollback(best))
        restarted = MemoryStore(self.path)
        self.assertEqual(open_game(restarted, "current"), after)
        self.assertEqual(restarted.refresh_lessons("current", 34, endgame=True), after)
        self.assertNotIn(best, [n["id"] for n in restarted.refresh_lessons("current", 40)])

    def test_current_endgame_advice_is_preserved(self):
        self.publish("old", [ending(confidence="medium")])
        before = open_game(self.store, "current")
        self.publish("new", [ending()])
        self.assertEqual(self.store.refresh_lessons("current", 34, endgame=True), before)

    def test_filters_ineligible_lessons_and_rechecks_rollback(self):
        revoked, = self.publish("old", [lesson()])
        open_game(self.store, "current")
        self.store.refresh_lessons("current", 30)
        self.assertTrue(self.store.rollback(revoked))
        self.publish("wrong", [ending()], variant="wild16")
        self.publish("narrow", [ending("opponent")], opponent="another")
        self.publish("weak", [ending(confidence="low")])
        self.assertEqual(self.store.refresh_lessons("current", 34, endgame=True), [])

    def test_pause_and_no_memory_apply_at_transition(self):
        self.publish("old", [ending()])
        for game in ("paused", "baseline"):
            self.assertTrue(open_game(self.store, game))
        baseline = MemoryStore(self.path, use_memory=False)
        self.assertEqual(baseline.refresh_lessons("baseline", 34, endgame=True), [])
        self.store.set_enabled(False)
        self.assertEqual(self.store.refresh_lessons("paused", 34, endgame=True), [])

    def test_only_scheduled_searches_embed_and_planner_receives_local_lesson(self):
        note, = self.publish("early", [lesson()])
        self.store.save_lesson_embeddings([(note, embedding(0))])
        provider = FakeProvider()
        provider.embedding_responses = [completed_future([embedding(0)]) for _ in range(2)]
        api = FakeAPI([], [{"move_done": True}] * 4)
        player = Player(GAME, api, self.store, provider, now=lambda: 100)
        player.play(position(30, enemy=10), 100, threading.Event())
        added, = self.publish("recent", [ending(confidence="medium")])
        player.play(position(34), 100, threading.Event())
        player = Player(GAME, api, self.store, provider, now=lambda: 100)
        player.play(position(35), 100, threading.Event())
        self.assertEqual(player.lesson_refresh_move, 34)
        player.play(position(40), 100, threading.Event())
        self.assertEqual(len(provider.embedding_requests), 2)
        self.assertEqual(player.lesson_refresh_move, 40)
        self.assertEqual([[n["id"] for n in req["context"]["lessons"]] for req in provider.requests],
                         [[note], [note, added], [note, added], [note, added]])

    def test_low_clock_skips_optional_refresh_and_busy_store_retries_locally(self):
        player = Player(GAME, FakeAPI([], [{"move_done": True}] * 3), self.store, FakeProvider(), now=lambda: 100)
        player.play(position(remaining=3), 100, threading.Event())
        self.assertIsNone(self.store.saved_lesson_selection(GAME["game_id"], 34))
        with patch.object(self.store, "refresh_lessons", side_effect=sqlite3.OperationalError("busy")):
            with self.assertLogs("bot", level="WARNING"):
                player.play(position(35), 100, threading.Event())
        self.assertEqual(player.lesson_refresh_move, -1)
        player.play(position(36), 100, threading.Event())
        self.assertEqual(player.lesson_refresh_move, 34)
        self.assertFalse(player.provider.embedding_requests)
