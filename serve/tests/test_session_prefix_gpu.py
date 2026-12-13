"""Exercise qualification assertions and transcripts against the real scheduler without a device."""
import importlib.util
import io
import json
import queue
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.mock import MockEngine
from serve.tests.test_parallel import FAKE_BATCH
from serve.util.text import ByteTokenizer


spec = importlib.util.spec_from_file_location("session_prefix_gpu", Path(__file__).resolve().parents[2] /
                                             "tests/program/session_prefix_gpu.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class SessionPrefixQualification(unittest.TestCase):
    def test_prompt_lengths_exact_shared_boundaries_and_vocabulary_validation(self):
        self.assertEqual(runner.repeat_ids([1, 2, 3], 8), [1, 2, 3, 1, 2, 3, 1, 2])
        prompts = runner.shared_prompts(list(range(8)), 16384)
        self.assertEqual([len(ids) for ids in prompts], [16384 + 512] * 6)
        self.assertTrue(all(ids[:16384] == prompts[0][:16384] for ids in prompts))
        self.assertEqual(len({ids[16384] for ids in prompts}), 6)
        sections = {"meta": json.dumps({"gguf_kv": {"general.architecture": "test"}}),
                    "tokenizer/vocab.json": json.dumps({str(i): i for i in range(8)}),
                    "tokenizer/token_type.json": json.dumps([1] * 7 + [3])}
        model = mock.Mock(read=mock.Mock(side_effect=sections.__getitem__))
        with mock.patch.object(runner, "ModelFile", return_value=model), \
                mock.patch.object(runner, "fixture_ids", return_value="0,1,2,3,4,5,6,7"):
            seed, _ = runner.fixture_seed("pack")
            self.assertEqual(seed, list(range(7)))
        with mock.patch.object(runner, "ModelFile", return_value=model), \
                mock.patch.object(runner, "fixture_ids", return_value="0,999"):
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                runner.fixture_seed("pack")

    def test_exact_wire_comparison_checks_tokens_top_ids_values_and_zero_sign(self):
        row = {"tokens": [7], "logprobs": [{"pick": -0.25, "top": [(7, -0.25), (8, -0.0)]}]}
        self.assertEqual(runner.compare(row, row), {"identical": True, "max_abs_logprob_delta": 0.0})
        other = {"tokens": [7], "logprobs": [{"pick": -0.25, "top": [(7, -0.25), (8, 0.0)]}]}
        self.assertFalse(runner.compare(row, other)["identical"])
        other["logprobs"][0]["top"][1] = (9, -0.0)
        self.assertFalse(runner.compare(row, other)["identical"])
        other["logprobs"][0]["pick"] = -0.5
        self.assertEqual(runner.compare(row, other)["max_abs_logprob_delta"], 0.25)

    def test_mock_completions_without_native_probabilities_cannot_pass_qualification(self):
        engine = MockEngine(ByteTokenizer(), "ok", batch=6)
        engine.close = mock.Mock()
        with self.assertRaisesRegex(RuntimeError, "native top-five"):
            runner.run_wave(engine, [[1, 2, 3]])
        engine.close.assert_called_once_with()

    def test_partial_thread_start_aborts_barrier_and_cleans_workers(self):
        created, real = [], threading.Thread
        engine = mock.Mock()

        def thread(*args, **kwargs):
            worker = real(*args, **kwargs)
            if created:
                worker.start = mock.Mock(side_effect=RuntimeError("thread capacity exhausted"))
            created.append(worker)
            return worker

        with mock.patch.object(runner.threading, "Thread", side_effect=thread):
            with self.assertRaisesRegex(RuntimeError, "thread capacity exhausted") as raised:
                runner.run_wave(engine, [[1], [2]])
        engine.close.assert_called_once_with()
        engine.generate.assert_not_called()
        self.assertTrue(all(not worker.is_alive() for worker in created))
        self.assertEqual(raised.exception.rows, [None, None])

    def test_partial_or_error_completions_cannot_count_as_executed_work(self):
        class Token(int):
            lp = (-.25, [(i, -.25) for i in range(5)])

        for finish, count, passes in (("room", 2, False), ("error", 2, False), ("length", 1, False),
                                       (None, 2, False), ("length", 2, True), ("stop", 1, True)):
            with self.subTest(finish=finish, count=count):
                engine = mock.Mock(last={"reused": 1, "finish": finish}, generate=mock.Mock(return_value=[Token(1)] * count))
                if passes:
                    self.assertEqual(len(runner.run_wave(engine, [[1]], 2)[0]["tokens"]), count)
                    engine.close.assert_not_called()
                else:
                    with self.assertRaisesRegex(runner.WaveFailure, "ordinary stop"):
                        runner.run_wave(engine, [[1]], 2)
                    engine.close.assert_called_once_with()

    def test_first_failed_request_cancels_peers_without_waiting_for_their_result(self):
        entered, closed, cancellations = threading.Event(), threading.Event(), []

        class Engine:
            last = {}

            def generate(self, ids, _tokens, _sampling, cancel):
                cancellations.append(cancel)
                if ids == [1]:
                    if not entered.wait(1):
                        raise RuntimeError("peer did not start")
                    raise RuntimeError("request failed")
                entered.set()
                if not closed.wait(1):
                    raise RuntimeError("failure was not handled promptly")
                yield from ()

        engine = Engine()
        engine.close = mock.Mock(side_effect=closed.set)
        with self.assertRaisesRegex(runner.WaveFailure, "request failed") as raised:
            runner.run_wave(engine, [[1], [2]])
        engine.close.assert_called_once_with()
        self.assertTrue(all(cancel.is_set() for cancel in cancellations))
        self.assertNotIn("failure was not handled promptly", str(raised.exception))

    def test_interrupt_cancels_waiting_requests_and_preserves_partial_rows(self):
        closed = threading.Event()

        class InterruptedQueue(queue.Queue):
            def get(self, block=True, timeout=None):
                if block:
                    raise KeyboardInterrupt()
                return super().get(block, timeout)

        class Engine:
            last = {}

            def generate(self, _ids, _tokens, _sampling, cancel):
                closed.wait(1)
                if not cancel.is_set():
                    raise RuntimeError("cancellation was not delivered")
                yield from ()

        engine = Engine()
        engine.close = mock.Mock(side_effect=closed.set)
        with mock.patch.object(runner.queue, "Queue", InterruptedQueue):
            with self.assertRaises(KeyboardInterrupt) as raised:
                runner.run_wave(engine, [[1], [2]])
        engine.close.assert_called_once_with()
        self.assertEqual(raised.exception.rows, [None, None])

    def test_stats_snapshot_consumes_two_fresh_maps_and_the_latest_card_counts(self):
        engine = runner.RecordedEngine.__new__(runner.RecordedEngine)
        engine.wire, engine.wire_lock = io.StringIO(), threading.Lock()
        engine.stats_cv = threading.Condition(engine.wire_lock)
        engine.stats_generation, engine.stats_map, engine.stats_cards = 0, None, ""
        engine.alive = mock.Mock(return_value=True)
        commands = []

        def send(command):
            commands.append(command)
            engine.record("stdout", f"XMAP experts 3 012 {1 if len(commands) == 1 else 0},0,0\n")
            engine.record("stdout", f"INFO cards=0000:01:00.0/{len(commands)}/-/10/100\n")

        engine._send = send
        got = engine.stats_snapshot()
        self.assertEqual(commands, ["STATS", "STATS"])
        self.assertEqual(got["generation"], 2)
        self.assertEqual(got["routed"], [0, 0, 0])
        self.assertIn("/2/-/10/100", got["cards"])
        engine._send = mock.Mock()
        with self.assertRaisesRegex(RuntimeError, "fresh STATS"):
            engine.stats_snapshot(timeout=0)
        engine._send = lambda _: engine.record("stdout", "XMAP experts 3 012 1,0,0\n")
        with self.assertRaisesRegex(RuntimeError, "routing work"):
            engine.stats_snapshot(timeout=0)
        engine.wire.close()

    def test_complete_qualification_uses_real_scheduling_and_records_every_protocol_line(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            script = directory / "engine.py"
            script.write_text(FAKE_BATCH, encoding="utf-8")
            real, engines = subprocess.Popen, []

            def factory(label, reference):
                args = ["--max-running", "6", "--ready", "200000", "--slotcache", "--continuous", "--prefix",
                        "--log", str(directory / f"{label}.requests")]
                if not reference:
                    args.append("--reuse")
                engine = runner.RecordedEngine("basalt", args, directory, label)
                engines.append(engine)
                return engine

            report = {}
            try:
                with mock.patch.object(subprocess, "Popen",
                                       lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw)):
                    self.assertTrue(runner.qualify(factory, list(range(97, 105)), report), report["failures"])
                self.assertEqual(len(report["cases"]), 21)
                self.assertEqual([case["full_reads"] for case in report["cases"][:7]], [1, 0, 0, 0, 0, 0, 1])
                transcript = [json.loads(line) for line in (directory / "cold.protocol.jsonl").read_text().splitlines()]
                self.assertTrue(any(row["direction"] == "stdin" and row["text"].startswith("PHEAD ") for row in transcript))
                self.assertTrue(any(row["direction"] == "stdout" and row["text"].startswith("PHEAD ") for row in transcript))
                self.assertTrue(any(row["direction"] == "stdout" and row["text"].startswith("P ") for row in transcript))
                self.assertTrue(all(engine.wire.closed for engine in engines))
            finally:
                for engine in engines:
                    engine.close()


if __name__ == "__main__":
    unittest.main()
