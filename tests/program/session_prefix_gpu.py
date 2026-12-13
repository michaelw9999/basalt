"""Qualify long prompt reuse through the production Python scheduler and a model pack.

    python3 tests/program/session_prefix_gpu.py ENGINE PACK [-- ENGINE_ARGS...]

The report, request metrics, complete protocol transcript and engine logs remain in the printed output directory.
Tokens and the emitted top-five log probabilities must agree exactly. The existing protocol rounds probabilities
to six decimal places; this check does not substitute for a direct comparison of native floating-point buffers.
"""
from __future__ import annotations

import hashlib
import json
import math
import queue
import struct
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from serve.api.logprobs import REQUEST_KEY  # noqa: E402
from serve.engine.console import parse_xmap  # noqa: E402
from serve.engine.process import ProcessEngine, WakeEvent  # noqa: E402
from serve.engine.process_lines import engine_line, info_facts  # noqa: E402
from tools.batch_identity import fixture_ids  # noqa: E402
from tools.greedy_identity import set_args  # noqa: E402
from tools.model_file import ModelFile  # noqa: E402

SLOTS, PROMPT_TOKENS, OUTPUT_TOKENS = 6, 97171, 32
BASE = ["--max-running", str(SLOTS), "--spec", "5", "--kv", "int8", "--max-context", "98304",
        "--prompt-cache", "6", "--conversation-cache-mib", "32768", "--conversation-cache-disk-mib", "0"]


def repeat_ids(seed, count):
    if not seed or count < 0:
        raise ValueError("a prompt needs a nonempty token seed and a nonnegative length")
    return (seed * ((count + len(seed) - 1) // len(seed)))[:count]


def fixture_seed(pack):
    model = ModelFile(str(pack))
    meta = json.loads(model.read("meta"))
    arch = (meta.get("gguf_kv") or {}).get("general.architecture", "")
    folder = ROOT / "data" / "bench"
    if arch and (folder / arch).is_dir():
        folder /= arch
    vocab = set(json.loads(model.read("tokenizer/vocab.json")).values())
    types = json.loads(model.read("tokenizer/token_type.json"))
    ids = [int(token) for token in fixture_ids(folder, "prose").split(",")]
    if any(token not in vocab or token < 0 or token >= len(types) for token in ids):
        raise ValueError(f"the fixture {folder / 'prose.ids'} does not match this pack's vocabulary")
    seed = [token for token in ids if types[token] not in (3, 4)]
    if len(set(seed)) < SLOTS:
        raise ValueError("the fixture needs six distinct ordinary tokens for separate request tails")
    return seed, {"architecture": arch, "fixture": str(folder / "prose.ids"), "seed": seed}


def shared_prompts(seed, prefix, tail=512):
    common = repeat_ids(seed, prefix)
    starts = list(dict.fromkeys(seed))[:SLOTS]
    return [common + [token] + repeat_ids(seed, tail - 1) for token in starts]


class RecordedStream:
    def __init__(self, stream, direction, record):
        self.stream, self.direction, self.record = stream, direction, record

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def write(self, text):
        result = self.stream.write(text)
        self.record(self.direction, text)
        return result

    def readline(self, *args):
        text = self.stream.readline(*args)
        if text:
            self.record(self.direction, text)
        return text

    def __iter__(self):
        return self

    def __next__(self):
        text = self.readline()
        if not text:
            raise StopIteration
        return text


class RecordedEngine(ProcessEngine):
    def __init__(self, binary, args, directory, label):
        self.wire = (directory / f"{label}.protocol.jsonl").open("w", encoding="utf-8")
        self.wire_lock = threading.Lock()
        self.stats_cv = threading.Condition(self.wire_lock)
        self.stats_generation, self.stats_map, self.stats_cards = 0, None, ""
        try:
            super().__init__(str(binary), args, log=str(directory / f"{label}.engine.log"))
        except BaseException as error:
            try:
                super().close()
            except BaseException as cleanup:
                error.add_note(f"engine startup cleanup: {type(cleanup).__name__}: {cleanup}")
            try:
                self.wire.close()
            except BaseException as cleanup:
                error.add_note(f"protocol cleanup: {type(cleanup).__name__}: {cleanup}")
            raise

    def record(self, direction, text):
        with self.wire_lock:
            if not self.wire.closed:
                self.wire.write(json.dumps({"time": time.monotonic(), "direction": direction, "text": text}) + "\n")
                self.wire.flush()
            if direction == "stdout":
                for raw in text.splitlines():
                    line = engine_line(raw)
                    if line.startswith("INFO "):
                        self.stats_cards = info_facts(line).get("cards", self.stats_cards)
                    if parsed := parse_xmap(line):
                        self.stats_generation += 1
                        self.stats_map = {"kind": parsed[0], "total": parsed[1], "homes": parsed[2],
                                          "routed": parsed[3], "generation": self.stats_generation}
                        self.stats_cv.notify_all()

    def stats_snapshot(self, timeout=15.0):
        """Drain routing deltas and fence trailing INFO through a read-only PMATCH round trip."""
        deadline = time.monotonic() + timeout
        with ExitStack() as held:
            for lock in (self.ctl, self.prompt_lock):
                if not lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
                    raise RuntimeError("the idle STATS control channel is busy")
                held.callback(lock.release)
            proc, born, target = self.proc, self.gen, (self.proc, self._wlock())

            def reply(channel):
                while True:
                    left = deadline - time.monotonic()
                    if left <= 0 or self.gen != born or not self.alive():
                        raise RuntimeError("the engine did not complete the STATS barrier")
                    try:
                        line = channel.get(timeout=min(left, .1))
                    except queue.Empty:
                        continue
                    if line is None:
                        raise RuntimeError("the engine ended during the STATS barrier")
                    return line

            handle, failure = None, None
            try:
                # PROMPTI holds only CPU token metadata. PMATCH runs on the main command FIFO; PROMPT/PHEAD do not.
                self._send("PROMPTI 0", target=target)
                words = reply(self.prompt_q).split()
                if len(words) == 3 and words[0] == "PROMPT" and words[1].isdecimal() and int(words[1]) > 0:
                    handle = int(words[1])
                if handle is None or words[2:] != ["1"]:
                    raise RuntimeError("the engine did not hold the STATS barrier prompt")
                for _ in range(2):
                    with self.stats_cv:
                        before = self.stats_generation
                    self._send("STATS", target=target)
                    with self.stats_cv:
                        while self.stats_generation <= before:
                            left = deadline - time.monotonic()
                            if left <= 0 or self.gen != born or not self.alive():
                                raise RuntimeError("the engine did not provide a fresh STATS snapshot")
                            self.stats_cv.wait(min(left, .1))
                self._send(f"PMATCH {handle}", target=target)
                if reply(self.lines).split()[:2] != ["PMATCH", str(handle)]:
                    raise RuntimeError("the engine did not acknowledge the STATS barrier prompt")
                with self.stats_cv:
                    if any(self.stats_map["routed"]):
                        raise RuntimeError("the idle STATS snapshot still contains routing work")
                    return {**self.stats_map, "homes": list(self.stats_map["homes"]),
                            "routed": list(self.stats_map["routed"]), "cards": self.stats_cards}
            except BaseException as error:
                failure = error
                raise
            finally:
                if handle is not None and self.proc is proc and self.gen == born:
                    try:
                        self._send(f"PFREE {handle}", target=target)
                    except BaseException as cleanup:
                        if failure is None:
                            raise
                        failure.add_note(f"STATS prompt cleanup: {type(cleanup).__name__}: {cleanup}")

    def _ready_pump(self, proc, out, log=None):
        proc.stdin = RecordedStream(proc.stdin, "stdin", self.record)
        proc.stdout = RecordedStream(proc.stdout, "stdout", self.record)
        super()._ready_pump(proc, out, log)

    def close(self):
        try:
            super().close()
        finally:
            with self.wire_lock:
                self.wire.close()
                self.stats_cv.notify_all()


class WaveFailure(RuntimeError):
    def __init__(self, failures, rows):
        super().__init__("; ".join(failures))
        self.rows = rows


def run_wave(engine, prompts, max_new=OUTPUT_TOKENS, sampling=None):
    if not prompts or max_new < 1:
        raise ValueError("a request wave needs prompts and a positive token budget")
    ready = threading.Barrier(len(prompts))
    answers, cancels, threads = queue.Queue(), [WakeEvent() for _ in prompts], []

    def request(index, ids):
        tokens, probabilities, token_times = [], [], []
        start, first = None, None
        try:
            ready.wait(timeout=30)
            start = time.monotonic()
            parameters = {"temperature": 0, **(sampling or {}), REQUEST_KEY: 5}
            for token in engine.generate(ids, max_new, parameters, cancels[index]):
                if token is None:
                    continue
                first = time.monotonic() if first is None else first
                tokens.append(int(token))
                token_times.append(time.monotonic() - start)
                lp = getattr(token, "lp", None)
                if lp is None or len(lp[1]) != 5 or not all(math.isfinite(v) for v in [lp[0], *(v for _, v in lp[1])]):
                    raise RuntimeError("the engine did not supply finite native top-five log probabilities")
                probabilities.append({"pick": lp[0], "top": lp[1]})
            metrics = dict(engine.last)
            if not tokens or not isinstance(metrics.get("reused"), int):
                raise RuntimeError("the request produced no tokens or no reused-prefix metric")
            if metrics.get("finish") not in ("length", "stop") or (metrics["finish"] == "length" and len(tokens) != max_new):
                raise RuntimeError("the request did not reach its token budget or an ordinary stop")
            answers.put((index, {"tokens": tokens, "logprobs": probabilities, "metrics": metrics,
                                  "prompt_tokens": len(ids), "wall_s": time.monotonic() - start,
                                  "first_token_s": first - start, "token_times_s": token_times}, None))
        except BaseException as error:
            answers.put((index, None, error))

    rows, failures, interrupted = [None] * len(prompts), [], None
    closed = False

    def abort():
        nonlocal closed
        ready.abort()
        for cancel in cancels:
            cancel.set()
        if not closed:
            closed = True
            try:
                engine.close()
            except BaseException as error:
                failures.append(f"engine cleanup: {type(error).__name__}: {error}")

    try:
        for i, ids in enumerate(prompts):
            thread = threading.Thread(target=request, args=(i, ids), daemon=True)
            threads.append(thread)
            thread.start()
        deadline = time.monotonic() + 7200
        for _ in prompts:
            index, row, error = answers.get(timeout=max(0.0, deadline - time.monotonic()))
            rows[index] = row
            if error is not None:
                failures.append(f"request {index}: {error}")
                break
    except queue.Empty:
        failures.append("the request wave exceeded its two-hour deadline")
    except BaseException as error:
        failures.append("the request wave was interrupted")
        interrupted = error
    finally:
        if failures:
            abort()
        deadline = time.monotonic() + 10
        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if any(thread.is_alive() for thread in threads):
            failures.append("a request thread did not stop after its engine ended")
            abort()
        while True:
            try:
                index, row, error = answers.get_nowait()
                rows[index] = row
                if error is not None:
                    failures.append(f"request {index}: {error}")
            except queue.Empty:
                break
    if interrupted is not None:
        interrupted.rows = rows
        raise interrupted
    if failures:
        raise WaveFailure(failures, rows)
    return rows


def compare(reference, actual):
    def signature(row):
        return [(p["pick"].hex(), [(int(token), value.hex()) for token, value in p["top"]])
                for p in row["logprobs"]]

    exact = reference["tokens"] == actual["tokens"] and signature(reference) == signature(actual)
    differences = []
    for expected, found in zip(reference["logprobs"], actual["logprobs"]):
        differences.append(abs(expected["pick"] - found["pick"]))
        differences.extend(abs(a[1] - b[1]) for a, b in zip(expected["top"], found["top"]))
    return {"identical": exact, "max_abs_logprob_delta": max(differences, default=0.0)}


def qualify(factory, seed, report):
    failures = report["failures"] = []
    cases = report["cases"] = []
    prompt = repeat_ids(seed, PROMPT_TOKENS)
    report["prompt_sha256"] = hashlib.sha256(struct.pack(f"<{len(prompt)}i", *prompt)).hexdigest()

    def check(ok, why):
        if not ok:
            failures.append(why)

    def wave(engine, label, prompts, reference=None):
        rows = run_wave(engine, prompts)
        case = {"name": label, "requests": rows, "full_reads": sum(row["metrics"]["reused"] == 0 for row in rows)}
        if reference is not None:
            references = reference if isinstance(reference, list) else [reference] * len(rows)
            case["parity"] = [compare(expected, row) for expected, row in zip(references, rows)]
            check(all(item["identical"] for item in case["parity"]), f"{label}: emitted token or log probability differs")
        cases.append(case)
        print(f"{label}: cached tokens {[row['metrics']['reused'] for row in rows]}, full reads {case['full_reads']}",
              flush=True)
        return rows, case

    engine = factory("staged", False)
    try:
        reference = None
        for stage, copies in enumerate((1, 1, 3, 6, 6, 1), 1):
            rows, case = wave(engine, f"stage-{stage}", [prompt] * copies, reference)
            check(case["full_reads"] == (1 if stage == 1 else 0), f"stage-{stage}: redundant full prompt reads")
            if stage == 1:
                reference = rows[0]
            else:
                check(all(row["metrics"]["reused"] == PROMPT_TOKENS - 1 for row in rows),
                      f"stage-{stage}: the identical prompt was not restored to its final checkpoint")
    finally:
        engine.close()

    engine = factory("cold", False)
    try:
        rows, case = wave(engine, "cold-six", [prompt] * SLOTS, reference)
        check(case["full_reads"] == 1, "cold-six: expected exactly one full prompt read")
        check(sorted(row["metrics"]["reused"] for row in rows) == [0] + [PROMPT_TOKENS - 1] * (SLOTS - 1),
              "cold-six: followers did not restore the identical prompt's final checkpoint")
    finally:
        engine.close()

    for prefix in (16384, 97170):
        prompts = shared_prompts(seed, prefix)
        baseline = factory(f"shared-{prefix}-reference", True)
        try:
            references = [wave(baseline, f"shared-{prefix}-reference-{i}", [ids])[0][0]
                          for i, ids in enumerate(prompts)]
            check(all(row["metrics"]["reused"] == 0 for row in references),
                  f"shared-{prefix}: the reference unexpectedly reused a prefix")
        finally:
            baseline.close()
        engine = factory(f"shared-{prefix}", False)
        try:
            rows, case = wave(engine, f"shared-{prefix}", prompts, references)
            minimum = int(engine.info["prefix_min"])
            check(case["full_reads"] == 1, f"shared-{prefix}: expected exactly one full prompt read")
            check(all(row["metrics"]["reused"] == 0 or minimum <= row["metrics"]["reused"] <= prefix for row in rows),
                  f"shared-{prefix}: a follower has no eligible shared checkpoint")
        finally:
            engine.close()
    return not failures


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2 or (len(args) > 2 and args[2] != "--"):
        print(__doc__, file=sys.stderr)
        return 2
    binary, pack = Path(args[0]).resolve(), Path(args[1]).resolve()
    extra = args[3:]
    directory = Path(tempfile.mkdtemp(prefix="basalt-session-prefix-"))
    report = {"engine": str(binary), "pack": str(pack), "output": str(directory), "engines": {},
              "logprob_precision": "existing protocol: six decimal places; native float bits are not exposed"}
    print(f"Qualification output: {directory}", flush=True)

    def factory(label, reference):
        engine_args = set_args(["--model", str(pack), *BASE], extra)
        if reference:
            engine_args = set_args(engine_args, ["--prompt-cache", "0", "--conversation-cache-mib", "0"])
        engine = RecordedEngine(binary, engine_args, directory, label)
        report["engines"][label] = {"arguments": engine_args, "info": dict(engine.info)}
        if engine.batch != SLOTS or (not reference and int(engine.info.get("prefix_min") or 0) <= 0):
            engine.close()
            raise RuntimeError("the engine must advertise six slots and long-prefix coalescing")
        return engine

    try:
        seed, report["prompt_source"] = fixture_seed(pack)
        passed = qualify(factory, seed, report)
        report["passed"] = passed
        status = 0 if passed else 1
    except (Exception, KeyboardInterrupt) as error:
        report.update(passed=False, error=str(error))
        status = 2
    finally:
        (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Session prefix qualification: {'PASS' if status == 0 else 'FAIL'}; {directory / 'report.json'}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
