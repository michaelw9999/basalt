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
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve.engine.mock import MockEngine
from serve.tests.test_parallel import FAKE_BATCH
from serve.util.text import ByteTokenizer


spec = importlib.util.spec_from_file_location("session_prefix_gpu", Path(__file__).resolve().parents[2] /
                                             "tests/program/session_prefix_gpu.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def stats_engine():
    engine = runner.RecordedEngine.__new__(runner.RecordedEngine)
    engine.wire, engine.wire_lock = io.StringIO(), threading.Lock()
    engine.stats_cv = threading.Condition(engine.wire_lock)
    engine.stats_generation, engine.stats_map, engine.stats_cards = 0, None, ""
    engine.ctl, engine.prompt_lock = threading.Lock(), threading.Lock()
    engine.prompt_q, engine.lines = queue.Queue(), queue.Queue()
    engine.proc, engine.gen = object(), 1
    engine.alive = mock.Mock(return_value=True)
    return engine


class SessionPrefixQualification(unittest.TestCase):
    def test_close_is_safe_before_initialization_and_before_thread_start(self):
        engine = runner.ProcessEngine.__new__(runner.ProcessEngine)
        engine.close()
        engine._start_done = threading.Event()
        engine._start_narrator = threading.Thread(target=lambda: None)
        engine.pump = threading.Thread(target=lambda: None)
        log = engine.log = io.StringIO()
        engine.close()
        self.assertTrue(engine._start_done.is_set())
        self.assertTrue(log.closed)

    def test_failed_startup_reaps_its_child_and_narrator_and_preserves_the_exception(self):
        module = sys.modules[runner.ProcessEngine.__module__]
        real_popen, real_start, initialize = subprocess.Popen, threading.Thread.start, runner.ProcessEngine.__init__
        other = real_popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for failure in ("ready interrupt", "pump start"):
                with self.subTest(failure=failure), tempfile.TemporaryDirectory() as folder:
                    directory = Path(folder)
                    error = KeyboardInterrupt("interrupted READY") if failure == "ready interrupt" else RuntimeError("thread start failed")
                    instances, children = [], []

                    def construct(self, *args, **kwargs):
                        instances.append(self)
                        return initialize(self, *args, **kwargs)

                    def spawn(_command, **kwargs):
                        child = real_popen([sys.executable, "-u", "-c",
                                            "import sys\nfor line in sys.stdin:\n if line.strip() == 'QUIT': break\n"], **kwargs)
                        children.append(child)
                        return child

                    class InterruptedQueue(queue.Queue):
                        def get(self, block=True, timeout=None):
                            raise error

                    def start(thread):
                        if failure == "pump start" and thread._target is module.pump_lines:
                            raise error
                        return real_start(thread)

                    try:
                        with ExitStack() as patches:
                            patches.enter_context(mock.patch.object(runner.ProcessEngine, "__init__", construct))
                            patches.enter_context(mock.patch.object(subprocess, "Popen", spawn))
                            patches.enter_context(mock.patch.object(threading.Thread, "start", start))
                            if failure == "ready interrupt":
                                patches.enter_context(mock.patch.object(module, "queue", SimpleNamespace(Queue=InterruptedQueue, Empty=queue.Empty)))
                            with self.assertRaises(type(error)) as raised:
                                runner.RecordedEngine("engine", [], directory, "failed")
                        self.assertIs(raised.exception, error)
                        self.assertEqual(len(children), 1)
                        self.assertIsNotNone(children[0].poll())
                        self.assertIsNone(other.poll())
                        engine = instances[0]
                        self.assertTrue(engine.wire.closed)
                        self.assertTrue(engine._start_done.is_set())
                        self.assertFalse(engine._start_narrator.is_alive())
                        self.assertIsNone(engine.proc)
                        self.assertIsNone(engine.log)
                    finally:
                        for child in children:
                            if child.poll() is None:
                                child.kill()
                                child.wait(timeout=5)
        finally:
            other.stdin.close()
            other.wait(timeout=5)

    def test_constructor_preserves_failure_when_cleanup_also_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            error = KeyboardInterrupt("interrupted before initialization")
            with mock.patch.object(runner.ProcessEngine, "__init__", side_effect=error), \
                    mock.patch.object(runner.ProcessEngine, "close", side_effect=RuntimeError("cleanup refused")) as close:
                with self.assertRaises(KeyboardInterrupt) as raised:
                    runner.RecordedEngine("engine", [], Path(folder), "early")
            self.assertIs(raised.exception, error)
            self.assertIn("cleanup refused", " ".join(error.__notes__))
            close.assert_called_once_with()

    def test_startup_log_close_error_cannot_replace_the_constructor_failure(self):
        class FailingLog(io.StringIO):
            def close(self):
                super().close()
                raise OSError("log close failed")

        wire, log = io.StringIO(), FailingLog()
        error = ValueError("initialization failed")

        def construct(self, *_, **__):
            self.log = log
            raise error

        with mock.patch.object(runner.ProcessEngine, "__init__", construct), mock.patch.object(Path, "open", return_value=wire):
            with self.assertRaises(ValueError) as raised:
                runner.RecordedEngine("engine", [], Path("output"), "early")
        self.assertIs(raised.exception, error)
        self.assertIn("log close failed", " ".join(error.__notes__))
        self.assertTrue(log.closed)
        self.assertTrue(wire.closed)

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
        engine = stats_engine()
        commands = []

        def send(command, **_):
            commands.append(command)
            if command == "PROMPTI 0":
                engine.prompt_q.put("PROMPT 17 1")
            elif command == "STATS":
                count = commands.count("STATS")
                engine.record("stdout", f"XMAP experts 3 012 {1 if count == 1 else 0},0,0\n")
                engine.record("stdout", f"INFO cards=0000:01:00.0/{count}/-/10/100\n")
            elif command == "PMATCH 17":
                engine.lines.put("PMATCH 17 0:100")

        engine._send = send
        got = engine.stats_snapshot()
        self.assertEqual(commands, ["PROMPTI 0", "STATS", "STATS", "PMATCH 17", "PFREE 17"])
        self.assertEqual(got["generation"], 2)
        self.assertEqual(got["routed"], [0, 0, 0])
        self.assertIn("/2/-/10/100", got["cards"])
        self.assertFalse(engine.ctl.locked())
        self.assertFalse(engine.prompt_lock.locked())
        engine.wire.close()

    def test_stats_snapshot_waits_for_asynchronous_trailing_info_before_its_barrier(self):
        engine = stats_engine()
        commands, answers = queue.Queue(), queue.Queue()
        trailing, barrier, release, freed = (threading.Event() for _ in range(4))

        def send(command, **_):
            commands.put(command)
            if command == "PMATCH 17":
                barrier.set()

        def output():
            count = 0
            while (command := commands.get()) is not None:
                if command == "PROMPTI 0":
                    engine.prompt_q.put("PROMPT 17 1")
                elif command == "STATS":
                    count += 1
                    engine.record("stdout", "XMAP experts 3 012 0,0,0\n")
                    if count == 2:
                        trailing.set()
                        if not release.wait(3):
                            return
                    engine.record("stdout", f"INFO cards=0000:01:00.0/{count}/-/10/100\n")
                elif command == "PMATCH 17":
                    engine.lines.put("PMATCH 17 0:100")
                elif command == "PFREE 17":
                    freed.set()

        def snapshot():
            try:
                answers.put(engine.stats_snapshot(timeout=3))
            except BaseException as error:
                answers.put(error)

        engine._send = send
        pump, caller = threading.Thread(target=output), threading.Thread(target=snapshot)
        pump.start()
        caller.start()
        try:
            self.assertTrue(trailing.wait(2))
            self.assertTrue(barrier.wait(2))
            self.assertTrue(answers.empty())
            release.set()
            got = answers.get(timeout=2)
            self.assertIsInstance(got, dict)
            self.assertIn("/2/-/10/100", got["cards"])
            self.assertTrue(freed.wait(2))
        finally:
            release.set()
            caller.join(4)
            commands.put(None)
            pump.join(4)
            engine.wire.close()
        self.assertFalse(caller.is_alive())
        self.assertFalse(pump.is_alive())

    def test_stats_barrier_failures_free_the_prompt_and_release_control(self):
        for defect in ("no map", "routing", "no barrier", "wrong handle", "EOF", "cleanup"):
            with self.subTest(defect=defect):
                engine = stats_engine()
                commands = []

                def send(command, **_):
                    commands.append(command)
                    if command == "PROMPTI 0":
                        engine.prompt_q.put("PROMPT 17 1")
                    elif command == "STATS" and defect != "no map":
                        engine.record("stdout", f"XMAP experts 3 012 {1 if defect == 'routing' else 0},0,0\n")
                    elif command == "PMATCH 17" and defect != "no barrier":
                        engine.lines.put(None if defect == "EOF" else "PMATCH 18" if defect in ("wrong handle", "cleanup") else "PMATCH 17")
                    elif command == "PFREE 17" and defect == "cleanup":
                        raise RuntimeError("prompt free failed")

                engine._send = send
                with self.assertRaises(RuntimeError) as raised:
                    engine.stats_snapshot(timeout=.02)
                self.assertEqual(commands[-1], "PFREE 17")
                self.assertFalse(engine.ctl.locked())
                self.assertFalse(engine.prompt_lock.locked())
                if defect == "cleanup":
                    self.assertIn("acknowledge", str(raised.exception))
                    self.assertIn("prompt free failed", " ".join(raised.exception.__notes__))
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
