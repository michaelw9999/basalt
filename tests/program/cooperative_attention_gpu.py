"""Compare independent serving builds in repeated ABBA order through the production scheduler.

    python3 tests/program/cooperative_attention_gpu.py CONTROL CANDIDATE PACK --out DIRECTORY [OPTIONS] -- ENGINE_ARGS

The native diagnostic trace comparison runs separately from timing when --native-check is selected. Both binaries
must include the same diagnostic implementation. Performance reports retain every request, protocol line, command,
binary digest, sampled power reading and failure. They never classify an unexecuted configuration as supported.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

from session_prefix_gpu import RecordedEngine, compare, fixture_seed, repeat_ids, run_wave
from cooperative_measure import (WAVE_SCOPE, PowerMonitor, controlled_residency, file_digest, idle_devices,
                                 profile_provenance, residency_snapshot, wave_metrics)
from tools.greedy_identity import set_args

CONTEXTS = "16384,65536,97171,131072,262144,524288,1048576"
SLOTS = "1,2,3,4,6,8,12,16,24,32"
CASES = ("shared", "partial", "unrelated", "groups", "unequal")


def numbers(text):
    result = [int(item) for item in text.split(",")]
    if not result or len(result) != len(set(result)) or any(n < 1 for n in result):
        raise argparse.ArgumentTypeError("use distinct positive integers separated by commas")
    return result


def prompts_for(seed, context, slots, case, tail):
    if not seed or context < 8 or not 1 <= slots <= 64 or case not in CASES or tail < 8:
        raise ValueError("invalid shared-prefix workload geometry")
    distinct = list(dict.fromkeys(seed))
    if len(distinct) < 2:
        raise ValueError("private sentinels require at least two vocabulary tokens")
    result = []
    for slot in range(slots):
        group = slot % 2 if case == "groups" else slot if case == "unrelated" else 0
        head = repeat_ids(seed, context)
        if group:
            head[0] = distinct[1]
            for bit in range(min(6, context - 1)):
                head[bit + 1] = distinct[(group >> bit) & 1]
        if case == "partial" and slot % 2:
            head[context // 2] = distinct[1] if head[context // 2] != distinct[1] else distinct[0]
        extra = tail + slot * 17 if case == "unequal" else tail
        private = repeat_ids(seed[slot % len(seed):] + seed[:slot % len(seed)], extra)
        for bit in range(6):
            private[bit] = distinct[(slot >> bit) & 1]
        result.append(head + private)
    return result


def save_result(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def native_trace_rows(path):
    header, metadata = struct.Struct("<8s4I"), struct.Struct("<12Q")
    size, count, kinds = path.stat().st_size, 0, set()
    with path.open("rb") as trace:
        if trace.read(header.size) != header.pack(b"BSBTRC1\0", 1, 0x01020304, 4, 8):
            raise RuntimeError("native trace has an incompatible header")
        while True:
            raw = trace.read(metadata.size)
            if len(raw) != metadata.size:
                raise RuntimeError("native trace has a truncated row or missing footer")
            fields = metadata.unpack(raw)
            if fields[0] == 2:
                if fields != (2, count, *([0] * 10)) or not count or kinds != {0, 1} or trace.read(1):
                    raise RuntimeError("native trace has an invalid footer or lacks solo and batch coverage")
                return count
            tag, ordinal, batched, round_, phase, slot, row, position, input_, pick, vocab, probabilities = fields
            if (tag != 1 or ordinal != count or batched not in (0, 1) or phase > 2 or
                    max(round_, slot, row) > 0x7fffffff or position > 0x7fffffffffffffff or
                    not 1 <= vocab <= 0x7fffffff or max(input_, pick) >= vocab or probabilities != 2 + 2 * min(5, vocab)):
                raise RuntimeError("native trace has invalid row metadata")
            payload = (vocab + probabilities) * 4
            if payload > size - trace.tell():
                raise RuntimeError("native trace has a truncated row payload")
            trace.seek(payload, 1)
            kinds.add(batched)
            count += 1


def diagnostic(control, candidate, args, prompt, directory):
    ids = directory / "native.ids"
    ids.write_text(",".join(map(str, prompt)) + "\n", encoding="utf-8")
    trace = directory / "native.trace"
    report = {"commands": [], "status": "running", "rounds": 4,
              "workload": "the native diagnostic's cloned-prefix and private-sentinel windows; separate from the request-wave workload"}
    try:
        if trace.exists():
            raise RuntimeError("native trace already exists; preserve it in a separate experiment directory")
        for label, binary, flag, action, conclusion in (("control", control, "--diag-gpu-trace", "recorded", "COMPLETE"),
                                                       ("candidate", candidate, "--diag-gpu-ref", "compared", "BITWISE")):
            idle_devices()
            command = [str(binary), *set_args(args, ["--diag-batch-check", "--max-new", "4", "--tokens-file", str(ids), flag, str(trace)])]
            report["commands"].append(command)
            save_result(directory / "native.result.json", report)
            output = directory / f"native-{label}.log"
            with output.open("w", encoding="utf-8") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=14400)
            if result.returncode:
                raise RuntimeError(f"native {label} check failed with exit {result.returncode}")
            if not trace.is_file():
                raise RuntimeError("control did not write a native shared-batch trace")
            rows = native_trace_rows(trace)
            pattern = rf"shared batch native trace: ([0-9]+) rows {action}; full logits and native logprobs: {conclusion}(?:\x1b\[[0-9;]*m)?$"
            markers = re.findall(pattern, output.read_text(encoding="utf-8", errors="replace"), re.MULTILINE)
            if markers != [str(rows)]:
                raise RuntimeError(f"native {label} did not confirm {rows} successfully {action} rows")
            digest = file_digest(trace)
            if label == "control":
                report.update(trace_sha256=digest, trace_bytes=trace.stat().st_size, rows=rows)
            elif digest != report["trace_sha256"]:
                raise RuntimeError("candidate modified the control native trace")
        report.update(status="passed", comparison="exact native logits, native log probabilities and row identity")
        return report
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        save_result(directory / "native.result.json", report)


def run_configuration(binary, args, prompts, tokens, directory, label, sampling, placement="automatic"):
    result = {"binary": str(binary), "arguments": args, "sampling": sampling, "status": "running",
              "placement": placement, "scope": WAVE_SCOPE, "phase": "availability", "snapshots": {}, "profiles": {}}
    path = directory / f"{label}.result.json"
    save_result(path, result)
    monitor = engine = failure = begin = end = None
    try:
        idle_devices()
        result["profiles"]["before"] = profile_provenance(args)
        monitor = PowerMonitor(directory / f"{label}.power.csv")
        monitor.start()
        result["phase"] = "startup"
        save_result(path, result)
        engine = RecordedEngine(binary, args, directory, label)
        if max(engine.batch, 1) < len(prompts):
            raise RuntimeError("engine advertised fewer slots than the requested workload")
        result["engine_info"] = dict(engine.info)
        result["snapshots"]["start"] = residency_snapshot(engine)
        result["phase"] = "warmup"
        save_result(path, result)
        result["warmup"] = run_wave(engine, prompts, min(tokens, 16), sampling)
        result["snapshots"]["warm"] = residency_snapshot(engine)
        result["phase"] = "timed wave"
        save_result(path, result)
        begin = time.monotonic()
        rows = run_wave(engine, prompts, tokens, sampling)
        end = time.monotonic()
        result.update(requests=rows, metrics=wave_metrics(rows, end - begin), phase="final residency snapshot")
        save_result(path, result)
        result["snapshots"]["end"] = residency_snapshot(engine)
        result["engine_info"] = dict(engine.info)
    except BaseException as error:
        failure = error
        if hasattr(error, "rows"):
            result["partial_requests"] = error.rows
    finally:
        for name, resource in (("engine", engine), ("power monitor", monitor)):
            if resource is not None:
                try:
                    resource.close()
                except BaseException as error:
                    result.setdefault("cleanup_errors", []).append(f"{name}: {type(error).__name__}: {error}")
                    if failure is None:
                        failure = error
        try:
            result["profiles"]["after"] = profile_provenance(args)
            result["residency"] = controlled_residency(args, result["snapshots"], result["profiles"])
            if placement == "fixed" and not result["residency"]["verified"] and failure is None:
                failure = RuntimeError("controlled expert residency was not verified: " + "; ".join(result["residency"]["issues"]))
            if monitor is not None:
                if begin is not None and end is not None:
                    buses = {bus for snapshot in result["snapshots"].values() for bus in snapshot["cards"]}
                    result["power"] = monitor.result(begin, end, result["metrics"]["tokens"], buses)
                else:
                    result["power"] = {"errors": list(monitor.errors), "scope": "no completed timed interval"}
        except BaseException as error:
            result.setdefault("measurement_errors", []).append(f"{type(error).__name__}: {error}")
            if failure is None:
                failure = error
        result["status"] = "failed" if failure is not None else "executed"
        if failure is not None:
            result["error"] = f"{type(failure).__name__}: {failure}"
        save_result(path, result)
    if failure is not None:
        raise failure
    return result


def abba_report(runs, placement="fixed"):
    if len(runs) != 4:
        raise ValueError("an ABBA block requires four completed runs")
    times = [run["metrics"]["wall_s"] for run in runs]
    if any(len(run["requests"]) != len(runs[0]["requests"]) for run in runs):
        raise ValueError("ABBA request counts differ")
    parity = [[compare(a, b) for a, b in zip(runs[0]["requests"], run["requests"])] for run in runs[1:]]
    work = [[(len(row["tokens"]), row["metrics"].get("finish")) for row in run["requests"]] for run in runs]
    equal_work = bool(work[0]) and all(w == work[0] for w in work[1:]) and all(
        count > 0 and finish in ("length", "stop") for wave in work for count, finish in wave)
    certificates = [run.get("residency", {}) for run in runs]
    verified = all(c.get("verified") for c in certificates) and all(
        (c.get("signature"), c.get("profile")) == (certificates[0].get("signature"), certificates[0].get("profile"))
        for c in certificates[1:])
    same_tokens = all(a["tokens"] == b["tokens"] for run in runs[1:]
                      for a, b in zip(runs[0]["requests"], run["requests"]))
    identical = all(row["identical"] for block in parity for row in block)
    comparable = equal_work and same_tokens and all(math.isfinite(t) and t > 0 for t in times) and (
        placement == "automatic" or verified and identical)
    return {"scope": WAVE_SCOPE, "wall_s_in_run_order": times,
            "tokens_in_run_order": [sum(count for count, _ in wave) for wave in work],
            "request_work_in_run_order": work, "equal_request_work": equal_work,
            "controlled_residency_verified": verified, "timings_comparable": comparable,
            "residency_scope": "capacity, profile digests and idle tier summaries; no full runtime expert identity dump",
            "control_over_candidate": (times[0] + times[3]) / (times[1] + times[2]) if comparable else None,
            "wire_parity": parity, "emitted_tokens_identical": same_tokens,
            "emitted_tokens_and_rounded_logprobs_identical": identical}


def main(argv=None):
    invoked = list(sys.argv[1:] if argv is None else argv)
    argv = list(invoked)
    cut = argv.index("--") if "--" in argv else len(argv)
    extra, argv = argv[cut + 1:], argv[:cut]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("pack", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--contexts", type=numbers, default=numbers(CONTEXTS))
    parser.add_argument("--slots", type=numbers, default=numbers(SLOTS))
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--tail", type=int, default=512)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--top-k", type=int, default=0, help="per-request top-K; zero retains the whole vocabulary")
    parser.add_argument("--top-p", type=float, default=1)
    parser.add_argument("--min-p", type=float, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--placement", choices=("fixed", "automatic"), default="fixed")
    parser.add_argument("--native-check", action="store_true")
    args = parser.parse_args(argv)
    cases = args.cases.split(",")
    if (args.tokens < 2 or args.tail < 8 or args.rounds < 1 or max(args.slots) > 64 or min(args.contexts) < 8 or
            not math.isfinite(args.temperature) or args.temperature < 0 or len(cases) != len(set(cases)) or
            any(case not in CASES for case in cases)):
        parser.error("invalid workload, token count, sampling temperature or concurrency")
    if (args.temperature > 3.4028234663852886e38 or not 0 <= args.top_k <= 0x7fffffff or
            not math.isfinite(args.top_p) or not 0 < args.top_p <= 1 or
            not math.isfinite(args.min_p) or not 0 <= args.min_p <= 1 or not 0 <= args.seed <= 0xffffffffffffffff or
            struct.unpack("<f", struct.pack("<f", args.top_p))[0] == 0 or
            args.min_p > 0 and struct.unpack("<f", struct.pack("<f", args.min_p))[0] == 0 or
            args.temperature > 0 and struct.unpack("<f", struct.pack("<f", args.temperature))[0] == 0):
        parser.error("sampling needs finite native float values, top-k in [0, 2147483647], top-p in (0, 1], "
                     "min-p in [0, 1] and an unsigned 64-bit seed")
    sampling = {key: getattr(args, key) for key in ("temperature", "top_k", "top_p", "min_p", "seed")}
    owned = {"--model", "--max-running", "--max-context", "--tokens-file", "--diag-gpu-trace", "--diag-gpu-ref", "--diag-batch-check",
             "--temperature", "--top-k", "--top-p", "--min-p", "--seed"}
    if any(word.split("=", 1)[0] in owned for word in extra):
        parser.error("engine arguments cannot override the matrix's model, geometry, sampling or native diagnostic paths")
    effective = set_args([], extra)
    if args.placement == "fixed":
        try:
            value = effective[effective.index("--expert-cache") + 1]
            if int(value) <= 0:
                raise ValueError
        except (ValueError, IndexError):
            parser.error("fixed placement requires a positive numeric --expert-cache value after --")
        if any(word.split("=", 1)[0] == "--expert-profile-save" for word in extra):
            parser.error("fixed placement cannot load or replace a learned --expert-profile-save")
    if any(word.split("=", 1)[0] == "--profile" for word in extra):
        parser.error("--profile changes dependent launch behavior; use external profiling for the production path")
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"platform": platform.platform(), "runs": [], "placement": args.placement,
              "sampling": sampling,
              "wire_logprob_precision": "six decimal places; native-check is the full-buffer comparison",
              "measurement_scope": WAVE_SCOPE, "command": invoked, "errors": []}
    status = 0
    try:
        idle_devices()
        seed, report["prompt_source"] = fixture_seed(args.pack)
        for name in ("control", "candidate", "pack"):
            path = getattr(args, name).resolve()
            setattr(args, name, path)
            report[name] = {"path": str(path), "bytes": path.stat().st_size, "sha256": file_digest(path)}
        for context in args.contexts:
            for slots in args.slots:
                for case in cases:
                    prompts = prompts_for(seed, context, slots, case, args.tail)
                    needed = max(map(len, prompts)) + args.tokens + 256
                    flags = set_args(["--model", str(args.pack), "--max-running", str(slots), "--max-context", str(needed),
                                      "--spec", "0", "--kv", "int8", "--prompt-cache", str(max(2, slots)),
                                      "--conversation-cache-mib", "32768", "--conversation-cache-disk-mib", "0"], extra)
                    if args.placement == "fixed":
                        flags = set_args(flags, ["--adapt-swaps", "0", "--peer-adapt-swaps", "0"])
                    configuration = {"context": context, "slots": slots, "case": case, "blocks": []}
                    report["runs"].append(configuration)
                    directory = args.out / f"c{context}-s{slots}-{case}"
                    directory.mkdir()
                    try:
                        if args.native_check:
                            if slots < 2:
                                configuration["native_check"] = {"status": "not applicable: fewer than two slots"}
                            else:
                                configuration["native_check"] = diagnostic(args.control, args.candidate, flags, prompts[0], directory)
                        for repeat in range(args.rounds):
                            runs = []
                            block = {"runs": runs}
                            configuration["blocks"].append(block)
                            for i, binary in enumerate((args.control, args.candidate, args.candidate, args.control)):
                                label = f"r{repeat}-{i}-{'control' if i in (0, 3) else 'candidate'}"
                                print(f"{directory.name} {label}", flush=True)
                                block["current_run_result"] = str(directory / f"{label}.result.json")
                                runs.append(run_configuration(binary, flags, prompts, args.tokens, directory, label,
                                                              sampling, args.placement))
                            block["summary"] = abba_report(runs, args.placement)
                            if args.placement == "fixed" and not block["summary"]["emitted_tokens_and_rounded_logprobs_identical"]:
                                raise RuntimeError("controlled ABBA outputs differ; inspect native parity before accepting timings")
                            if not block["summary"]["timings_comparable"]:
                                raise RuntimeError("ABBA continuation work or controlled residency differs; no timing ratio is reported")
                        configuration["status"] = "executed"
                    except (Exception, KeyboardInterrupt) as error:
                        configuration.update(status="failed", error=str(error))
                        report["errors"].append(f"{directory.name}: {error}")
                        status = 1
                        if isinstance(error, KeyboardInterrupt):
                            raise
                    finally:
                        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (Exception, KeyboardInterrupt) as error:
        report["errors"].append(str(error))
        status = 2
    finally:
        (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Experiment status {status}: {args.out / 'report.json'}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
