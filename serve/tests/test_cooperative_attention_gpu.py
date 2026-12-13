"""Exercise experiment accounting and failure reporting without a GPU."""
import argparse
import hashlib
import importlib.util
import io
import json
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

PROGRAM = Path(__file__).resolve().parents[2] / "tests/program"
sys.path.insert(0, str(PROGRAM))
spec = importlib.util.spec_from_file_location("cooperative_attention_gpu", PROGRAM / "cooperative_attention_gpu.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
import cooperative_measure as measure  # noqa: E402


def row(token=7):
    return {"tokens": [token, token], "logprobs": [{"pick": -0.25, "top": [(token, -0.25)]}] * 2,
            "wall_s": 1.0, "first_token_s": .2, "token_times_s": [.2, .3],
            "metrics": {"reused": 100, "windows": 2, "drafts_accepted": 1, "drafts_offered": 2, "finish": "length"}}


def run(value=1.0, token=7):
    return {"requests": [row(token)], "metrics": {"wall_s": value},
            "residency": {"verified": True, "signature": {"held": 3}, "profile": None}}


def trace_bytes():
    content = struct.pack("<8s4I", b"BSBTRC1\0", 1, 0x01020304, 4, 8)
    for ordinal in range(2):
        content += struct.pack("<12Q", 1, ordinal, ordinal, 0, 0, 0, 0, 1, 1, 2, 3, 8)
        content += struct.pack("<11f", *range(11))
    return content + struct.pack("<12Q", 2, 2, *([0] * 10))


def snapshot(total=3):
    return {"generation": 2, "kind": "experts", "total": total, "homes": [0] * min(576, total),
            "ram_experts_mib": 5,
            "cards": {"0:1:0.0": {"expert_slots": 2, "expert_mib": 10, "kv_mib": 100}}}


FIXED = ["--expert-cache", "2", "--adapt-swaps", "0", "--peer-adapt-swaps", "0"]


class CooperativeExperiment(unittest.TestCase):
    def test_prompt_groups_and_private_sentinels(self):
        seed = list(range(30, 39))
        for count in (1, 2, 3, 6, 8, 16, 24, 32, 64):
            for case in runner.CASES:
                with self.subTest(count=count, case=case):
                    prompts = runner.prompts_for(seed, 128, count, case, 16)
                    self.assertEqual(len(prompts), count)
                    self.assertEqual(len({tuple(p[128:134]) for p in prompts}), count)
                    self.assertTrue(all(set(p) <= set(seed) for p in prompts))
                    heads = {tuple(p[:128]) for p in prompts}
                    self.assertEqual(len(heads), count if case == "unrelated" else min(count, 2) if case in ("groups", "partial") else 1)
                    if case == "partial":
                        self.assertTrue(all(p[:64] == prompts[0][:64] for p in prompts))
                    self.assertEqual([len(p) for p in prompts], [144 + (i * 17 if case == "unequal" else 0) for i in range(count)])
        for arguments in (([], 128, 6, "shared", 16), ([1], 128, 6, "shared", 16),
                          (seed, 1, 6, "unrelated", 16), (seed, 128, 65, "shared", 16),
                          (seed, 128, 6, "missing", 16), (seed, 128, 6, "shared", 2)):
            with self.assertRaises(ValueError):
                runner.prompts_for(*arguments)

    def test_abba_order_and_strict_wire_parity(self):
        report = runner.abba_report([run(4), run(2), run(3), run(6)])
        self.assertEqual(report["wall_s_in_run_order"], [4, 2, 3, 6])
        self.assertEqual(report["control_over_candidate"], 2)
        self.assertTrue(report["emitted_tokens_and_rounded_logprobs_identical"])
        self.assertFalse(runner.abba_report([run(), run(token=8), run(), run()])["emitted_tokens_and_rounded_logprobs_identical"])
        self.assertIsNone(runner.abba_report([run(), run(token=8), run(), run()])["control_over_candidate"])
        for malformed in ([run()] * 3, [run(), run(), run(), {**run(), "requests": []}]):
            with self.assertRaises(ValueError):
                runner.abba_report(malformed)

    def test_abba_suppresses_ratios_for_unequal_work_or_unverified_residency(self):
        for defect in ("count", "finish", "unknown finish", "unverified", "different residency", "different profile", "zero time"):
            runs = [run() for _ in range(4)]
            changed = runs[1]
            if defect == "count":
                changed["requests"][0]["tokens"].pop()
            elif defect == "finish":
                changed["requests"][0]["metrics"]["finish"] = "stop"
            elif defect == "unknown finish":
                changed["requests"][0]["metrics"].pop("finish")
            elif defect == "unverified":
                changed["residency"]["verified"] = False
            elif defect == "different residency":
                changed["residency"]["signature"]["held"] += 1
            elif defect == "different profile":
                changed["residency"]["profile"] = "other"
            else:
                changed["metrics"]["wall_s"] = 0
            with self.subTest(defect=defect):
                result = runner.abba_report(runs)
                self.assertFalse(result["timings_comparable"])
                self.assertIsNone(result["control_over_candidate"])
                if defect in ("unverified", "different residency", "different profile"):
                    self.assertIsNotNone(runner.abba_report(runs, "automatic")["control_over_candidate"])
        for finish in ("room", "error", None):
            runs = [run() for _ in range(4)]
            for item in runs:
                item["requests"][0]["metrics"]["finish"] = finish
            self.assertIsNone(runner.abba_report(runs, "automatic")["control_over_candidate"])

    def test_automatic_placement_requires_token_identity_but_reports_numerical_differences(self):
        runs = [run(4), run(1, token=8), run(1, token=8), run(4)]
        report = runner.abba_report(runs, "automatic")
        self.assertTrue(report["equal_request_work"])
        self.assertFalse(report["emitted_tokens_identical"])
        self.assertFalse(report["timings_comparable"])
        self.assertIsNone(report["control_over_candidate"])
        runs = [run(4), run(1), run(1), run(4)]
        for changed in runs[1:3]:
            changed["requests"][0]["logprobs"] = [{"pick": -.5, "top": [(7, -.5)]}] * 2
            changed["residency"]["verified"] = False
        automatic = runner.abba_report(runs, "automatic")
        self.assertTrue(automatic["emitted_tokens_identical"])
        self.assertFalse(automatic["emitted_tokens_and_rounded_logprobs_identical"])
        self.assertTrue(automatic["timings_comparable"])
        self.assertEqual(automatic["control_over_candidate"], 4)
        self.assertIsNone(runner.abba_report(runs, "fixed")["control_over_candidate"])

    def test_residency_requires_idle_fresh_complete_cards_and_stable_profile(self):
        raw = {"generation": 2, "kind": "experts", "total": 3, "homes": [0, 1, 2], "routed": [0, 0, 0],
               "cards": "00000000:01:00.0/2/-/10/100;0000:02:00.0/1/20.0/5/-"}
        engine = mock.Mock(stats_snapshot=mock.Mock(return_value=raw), info={"ram_experts_mib": 5})
        got = measure.residency_snapshot(engine)
        self.assertEqual(got["cards"]["0:1:0.0"], {"expert_slots": 2, "expert_mib": 10, "kv_mib": 100})
        self.assertEqual(got["memory_resolution_bytes"], 1 << 20)
        for field, value in (("cards", ""), ("cards", raw["cards"] + ";bad"),
                             ("cards", raw["cards"] + ";0000:01:00.0/2/-/10/100"),
                             ("routed", [1, 0, 0]), ("homes", [0, 1]), ("homes", [0, 1, 9]), ("total", 0)):
            with self.subTest(field=field, value=value):
                engine.stats_snapshot.return_value = {**raw, field: value}
                with self.assertRaises(RuntimeError):
                    measure.residency_snapshot(engine)
        snapshots = {stage: snapshot() for stage in ("start", "warm", "end")}
        profiles = {"before": {}, "after": {}}
        self.assertTrue(measure.controlled_residency(FIXED, snapshots, profiles)["verified"])
        snapshots["end"]["cards"]["0:1:0.0"]["kv_mib"] += 1
        self.assertTrue(measure.controlled_residency(FIXED, snapshots, profiles)["verified"])
        snapshots["end"]["cards"]["0:1:0.0"]["expert_slots"] += 1
        self.assertFalse(measure.controlled_residency(FIXED, snapshots, profiles)["verified"])
        for arguments, evidence in (([], snapshots), (FIXED + ["--adapt-swaps", "1"], snapshots),
                                    (FIXED + ["--expert-profile-save", "learned"], snapshots), (FIXED, {})):
            self.assertFalse(measure.controlled_residency(arguments, evidence, profiles)["verified"])
        bucketed = {stage: snapshot(600) for stage in ("start", "warm", "end")}
        self.assertFalse(measure.controlled_residency(FIXED, bucketed, profiles)["verified"])
        with tempfile.TemporaryDirectory() as folder:
            profile = Path(folder) / "placement.prof"
            profile.write_bytes(b"fixed expert order")
            arguments = FIXED + ["--expert-profile", str(profile)]
            profiles = {stage: measure.profile_provenance(arguments) for stage in ("before", "after")}
            self.assertTrue(measure.controlled_residency(arguments, bucketed, profiles)["verified"])
            bucketed["end"]["ram_experts_mib"] = 6
            self.assertFalse(measure.controlled_residency(arguments, bucketed, profiles)["verified"])
            bucketed["end"]["ram_experts_mib"] = None
            self.assertFalse(measure.controlled_residency(arguments, bucketed, profiles)["verified"])
            bucketed["end"]["ram_experts_mib"] = 5
            profile.write_bytes(b"changed expert order")
            profiles["after"] = measure.profile_provenance(arguments)
            self.assertFalse(measure.controlled_residency(arguments, bucketed, profiles)["verified"])

    def test_power_interpolation_rejects_missing_coverage(self):
        samples = [(0, 100), (1, 200), (2, 300)]
        self.assertEqual(measure.integrate_power(samples, .25, 1.75), 300)
        for data, a, b in ((samples, -.1, 1), (samples, 0, 3), (samples, 1, 1),
                           ([(0, 100)], 0, 1), ([(0, 100), (0, 200), (1, 300)], 0, 1)):
            self.assertIsNone(measure.integrate_power(data, a, b))
        self.assertEqual(measure.percentile([4, 1, 2, 3], .5), 2.5)
        self.assertIsNone(measure.percentile([], .5))
        with self.assertRaises(ValueError):
            measure.percentile([1], 1.1)
        result = measure.wave_metrics([row(), row()], 2)
        self.assertEqual(result["aggregate_tokens_s"], 2)
        self.assertEqual(result["speculative_acceptance"], .5)
        self.assertAlmostEqual(result["delivery_gap_s"]["0.99"], .1)
        plain = row()
        plain["metrics"] = {}
        self.assertIsNone(measure.wave_metrics([plain], 1)["speculative_acceptance"])

    def test_binary_digest(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.log"
            content = b"ordinary log\nLH 3 98192 aabbccdd\nLH 1 89123 00ff\n"
            path.write_bytes(content)
            self.assertEqual(measure.file_digest(path), hashlib.sha256(content).hexdigest())

    def test_power_associates_only_engine_pci_buses_and_aggregates_once(self):
        with tempfile.TemporaryDirectory() as folder:
            monitor = measure.PowerMonitor(Path(folder) / "power.csv")
            monitor.samples = [(t, device, bus, power, 1000, 400, 2000, 14000, 60)
                               for t in (0, 1, 2) for device, bus, power in
                               (("GPU-A", "0:1:0.0", 100), ("GPU-B", "0:2:0.0", 200), ("GPU-C", "0:3:0.0", 900))]
            monitor.close()
            result = monitor.result(.25, 1.75, 90, ["00000000:01:00.0", "0000:02:00.0"])
            self.assertEqual(result["workload"]["joules"], 450)
            self.assertEqual(result["workload"]["tokens_per_joule"], .2)
            self.assertEqual(result["workload"]["matched_devices"], ["GPU-A", "GPU-B"])
            self.assertFalse(result["devices"]["GPU-C"]["used_by_engine"])
            self.assertTrue(all("tokens_per_joule" not in device for device in result["devices"].values()))
            for buses, begin in (([], .25), (["0:9:0.0"], .25), (["invalid"], .25), (["0:1:0.0"], -1)):
                self.assertIsNone(monitor.result(begin, 1.75, 90, buses)["workload"]["joules"])
            valid = list(monitor.samples)
            for missing_at, begin in ((1, .25), (0, .25), (2, .25)):
                monitor.samples = [(*r[:3], None, *r[4:]) if r[0] == missing_at and r[1] == "GPU-A" else r for r in valid]
                missing = monitor.result(begin, 1.75, 90, ["0:1:0.0"])
                self.assertIsNone(missing["workload"]["joules"])
                self.assertEqual(missing["devices"]["GPU-A"]["missing_timed_power_samples"], int(missing_at == 1))
                self.assertEqual(missing["devices"]["GPU-A"]["missing_coverage_power_samples"], 1)
            monitor.samples = valid
            monitor.samples += [(t, "GPU-D", "0:1:0.0", 10, 1000, 400, 2000, 14000, 60) for t in (0, 1, 2)]
            self.assertIsNone(monitor.result(.25, 1.75, 90, ["0:1:0.0"])["workload"]["joules"])
            monitor.errors.append("reader failed")
            self.assertIsNone(monitor.result(.25, 1.75, 90, ["0:2:0.0"])["workload"]["joules"])

    def test_monitor_records_reader_errors_and_cleans_partial_start(self):
        class BrokenReader(io.StringIO):
            def __next__(self):
                raise OSError("read failed")

        for defect in ("reader", "thread start", "malformed"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as folder:
                stream = BrokenReader() if defect == "reader" else io.StringIO("not a sample\n")
                process = mock.Mock(stdout=stream, poll=mock.Mock(return_value=None))
                monitor = measure.PowerMonitor(Path(folder) / "power.csv")
                with mock.patch.object(measure.subprocess, "Popen", return_value=process):
                    if defect == "thread start":
                        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("thread limit")):
                            with self.assertRaisesRegex(RuntimeError, "thread limit"):
                                monitor.start()
                    else:
                        monitor.start()
                        monitor.thread.join(1)
                monitor.close()
                process.terminate.assert_called_once_with()
                self.assertTrue(stream.closed)
                self.assertTrue(monitor.log.closed)
                if defect != "thread start":
                    self.assertTrue(monitor.errors)
                    self.assertIsNone(monitor.result(0, 1, 10, ["0:1:0.0"])["workload"]["tokens_per_joule"])

    def test_existing_compute_job_refuses_experiment_without_terminating_it(self):
        with mock.patch.object(subprocess, "run", return_value=mock.Mock(returncode=0, stdout="GPU-123, 9, active", stderr="")):
            with self.assertRaisesRegex(RuntimeError, "existing GPU work"):
                measure.idle_devices()
        with mock.patch.object(subprocess, "run", return_value=mock.Mock(returncode=1, stdout="", stderr="unavailable")):
            with self.assertRaisesRegex(RuntimeError, "availability"):
                measure.idle_devices()

    def test_native_diagnostic_requires_real_trace_and_successful_comparison(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            calls = []

            def execute(command, **kwargs):
                calls.append(command)
                if "--diag-gpu-trace" in command:
                    Path(command[command.index("--diag-gpu-trace") + 1]).write_bytes(trace_bytes())
                    marker = "2 rows recorded; full logits and native logprobs: COMPLETE"
                else:
                    marker = "2 rows compared; full logits and native logprobs: BITWISE"
                kwargs["stdout"].write("basalt diagnostic: shared batch native trace: " + marker + "\n")
                return mock.Mock(returncode=0)

            with mock.patch.object(runner, "idle_devices"), mock.patch.object(subprocess, "run", side_effect=execute):
                result = runner.diagnostic("C", "D", ["--model", "pack"], [1, 2, 3], directory)
            self.assertEqual(result["trace_bytes"], len(trace_bytes()))
            self.assertEqual(result["rows"], 2)
            self.assertEqual(result["status"], "passed")
            self.assertEqual([command[0] for command in calls], ["C", "D"])
            self.assertIn("--diag-gpu-trace", calls[0])
            self.assertIn("--diag-gpu-ref", calls[1])
            self.assertTrue(all(command[command.index("--max-new") + 1] == "4" for command in calls))
            self.assertEqual(result["rounds"], 4)
            (directory / "native.trace").unlink()
            with mock.patch.object(runner, "idle_devices"), mock.patch.object(subprocess, "run", return_value=mock.Mock(returncode=0)):
                with self.assertRaisesRegex(RuntimeError, "did not write"):
                    runner.diagnostic("C", "D", [], [1], directory)
            with mock.patch.object(runner, "idle_devices"), mock.patch.object(subprocess, "run", return_value=mock.Mock(returncode=1)):
                with self.assertRaisesRegex(RuntimeError, "check failed"):
                    runner.diagnostic("C", "D", [], [1], directory)
            self.assertEqual(json.loads((directory / "native.result.json").read_text())["status"], "failed")

    def test_trace_validation_rejects_truncation_corruption_and_missing_coverage(self):
        valid = trace_bytes()
        malformed = [valid[:20], b"badmagic" + valid[8:], valid[:-1], valid + b"x", valid[:24] + valid[-96:],
                     valid[:24 + 140] + valid[-96:], valid[:24 + 96 + 4]]
        for offset, value in ((24, 7), (32, 8), (40, 9), (56, 4), (64, 1 << 63),
                              (80, 1 << 63), (88, 3), (96, 3), (104, 0), (112, 7),
                              (24 + 140 + 16, 0), (len(valid) - 88, 7), (len(valid) - 8, 1)):
            malformed.append(valid[:offset] + struct.pack("<Q", value) + valid[offset + 8:])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "native.trace"
            path.write_bytes(valid)
            self.assertEqual(runner.native_trace_rows(path), 2)
            for number, data in enumerate(malformed):
                with self.subTest(number=number):
                    path.write_bytes(data)
                    with self.assertRaises(RuntimeError):
                        runner.native_trace_rows(path)

    def test_native_exit_zero_requires_matching_success_marker_and_immutable_trace(self):
        for defect in ("no control marker", "no candidate marker", "wrong count", "duplicate marker", "mutated trace"):
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as folder:
                directory = Path(folder)

                def execute(command, **kwargs):
                    control = "--diag-gpu-trace" in command
                    if control:
                        (directory / "native.trace").write_bytes(trace_bytes())
                    elif defect == "mutated trace":
                        data = bytearray(trace_bytes())
                        data[120] ^= 1
                        (directory / "native.trace").write_bytes(data)
                    action, conclusion = ("recorded", "COMPLETE") if control else ("compared", "BITWISE")
                    marker = f"shared batch native trace: {3 if defect == 'wrong count' else 2} rows {action}; full logits and native logprobs: {conclusion}\n"
                    if defect != ("no control marker" if control else "no candidate marker"):
                        kwargs["stdout"].write(marker * (2 if defect == "duplicate marker" else 1))
                    return mock.Mock(returncode=0)

                with mock.patch.object(runner, "idle_devices"), mock.patch.object(subprocess, "run", side_effect=execute):
                    with self.assertRaises(RuntimeError):
                        runner.diagnostic("C", "D", [], [1], directory)
                report = json.loads((directory / "native.result.json").read_text())
                self.assertEqual(report["status"], "failed")
                self.assertTrue(report["commands"])
                self.assertTrue((directory / "native-control.log").exists())

    def test_matrix_records_all_four_runs_and_partial_failure(self):
        for failing in (False, True):
            with self.subTest(failing=failing), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                for name in ("C", "D", "pack"):
                    (root / name).write_bytes(name.encode())
                out = root / "output"
                calls = []

                def execute(binary, *_):
                    calls.append(Path(binary).name)
                    if failing and len(calls) == 3:
                        raise RuntimeError("memory refusal")
                    return run()

                args = [str(root / name) for name in ("C", "D", "pack")]
                args += ["--out", str(out), "--contexts", "16384", "--slots", "6", "--cases", "shared", "--rounds", "1",
                         "--", "--expert-cache", "1000"]
                with mock.patch.object(runner, "idle_devices"), \
                        mock.patch.object(runner, "fixture_seed", return_value=(list(range(8)), {})), \
                        mock.patch.object(runner, "run_configuration", side_effect=execute):
                    status = runner.main(args)
                report = json.loads((out / "report.json").read_text())
                self.assertEqual(status, 1 if failing else 0)
                self.assertEqual(calls, ["C", "D", "D"] if failing else ["C", "D", "D", "C"])
                self.assertEqual(report["runs"][0]["status"], "failed" if failing else "executed")
                self.assertEqual(report["command"], args)

    def test_configuration_persists_results_and_closes_resources_at_every_failure_phase(self):
        wave_failure = runner.run_wave.__globals__["WaveFailure"]
        phases = (None, "monitor start", "engine start", "start snapshot", "warmup", "warm snapshot", "timed wave", "end snapshot", "engine close")
        for defect in phases:
            with self.subTest(defect=defect), tempfile.TemporaryDirectory() as folder:
                directory = Path(folder)
                engine = mock.Mock(batch=2, info={"ready": 1})
                monitor = mock.Mock(errors=[], result=mock.Mock(return_value={"workload": {"joules": None}}))
                if defect == "monitor start":
                    monitor.start.side_effect = RuntimeError(defect)
                if defect == "engine close":
                    engine.close.side_effect = RuntimeError(defect)
                snapshots, waves = [], []

                def take_snapshot(_):
                    name = ("start", "warm", "end")[len(snapshots)]
                    snapshots.append(name)
                    if defect == name + " snapshot":
                        raise RuntimeError(defect)
                    return snapshot()

                def wave(*_):
                    name = ("warmup", "timed wave")[len(waves)]
                    waves.append(name)
                    if defect == name:
                        raise wave_failure([defect], [row(), None])
                    return [row(), row()]

                with mock.patch.object(runner, "idle_devices"), \
                        mock.patch.object(runner, "PowerMonitor", return_value=monitor), \
                        mock.patch.object(runner, "RecordedEngine", side_effect=RuntimeError(defect) if defect == "engine start" else None,
                                          return_value=engine), \
                        mock.patch.object(runner, "residency_snapshot", side_effect=take_snapshot), \
                        mock.patch.object(runner, "run_wave", side_effect=wave):
                    if defect:
                        with self.assertRaises(RuntimeError):
                            runner.run_configuration("engine", FIXED, [[1], [2]], 3, directory, "run", {}, "fixed")
                    else:
                        result = runner.run_configuration("engine", FIXED, [[1], [2]], 3, directory, "run", {}, "fixed")
                        self.assertEqual(snapshots, ["start", "warm", "end"])
                        self.assertTrue(result["residency"]["verified"])
                        self.assertEqual(result["metrics"]["scope"], measure.WAVE_SCOPE)
                        self.assertEqual(monitor.result.call_args.args[-1], {"0:1:0.0"})
                monitor.close.assert_called_once_with()
                if defect not in ("monitor start", "engine start"):
                    engine.close.assert_called_once_with()
                saved = json.loads((directory / "run.result.json").read_text())
                self.assertEqual(saved["status"], "failed" if defect else "executed")
                self.assertEqual(saved["binary"], "engine")
                if defect in ("warmup", "timed wave"):
                    self.assertEqual(saved["partial_requests"][1], None)

    def test_configuration_refuses_unverified_fixed_residency(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            engine, monitor = mock.Mock(batch=1, info={}), mock.Mock(errors=[])
            monitor.result.return_value = {}
            with mock.patch.object(runner, "idle_devices"), mock.patch.object(runner, "PowerMonitor", return_value=monitor), \
                    mock.patch.object(runner, "RecordedEngine", return_value=engine), \
                    mock.patch.object(runner, "residency_snapshot", return_value=snapshot(600)), \
                    mock.patch.object(runner, "run_wave", return_value=[row()]):
                with self.assertRaisesRegex(RuntimeError, "explicit --expert-profile"):
                    runner.run_configuration("engine", FIXED, [[1]], 3, directory, "run", {}, "fixed")
            saved = json.loads((directory / "run.result.json").read_text())
            self.assertEqual(saved["status"], "failed")
            self.assertFalse(saved["residency"]["verified"])
            self.assertIn("requests", saved)

    def test_solo_engine_supports_one_request_but_cannot_claim_parallel_capacity(self):
        for slots in (1, 2):
            with self.subTest(slots=slots), tempfile.TemporaryDirectory() as folder:
                directory = Path(folder)
                engine, monitor = mock.Mock(batch=0, info={}), mock.Mock(errors=[])
                monitor.result.return_value = {}
                with mock.patch.object(runner, "idle_devices"), mock.patch.object(runner, "PowerMonitor", return_value=monitor), \
                        mock.patch.object(runner, "RecordedEngine", return_value=engine), \
                        mock.patch.object(runner, "residency_snapshot", return_value=snapshot()), \
                        mock.patch.object(runner, "run_wave", return_value=[row()]):
                    if slots == 1:
                        self.assertEqual(runner.run_configuration("engine", FIXED, [[1]], 3, directory, "run", {}, "fixed")["status"], "executed")
                    else:
                        with self.assertRaisesRegex(RuntimeError, "fewer slots"):
                            runner.run_configuration("engine", FIXED, [[1]] * 2, 3, directory, "run", {}, "fixed")
                engine.close.assert_called_once_with()
                monitor.close.assert_called_once_with()

    def test_matrix_arguments_are_strict(self):
        self.assertEqual(runner.numbers("1,2,6"), [1, 2, 6])
        for text in ("0", "-1", "1,1"):
            with self.assertRaises(argparse.ArgumentTypeError):
                runner.numbers(text)
        with tempfile.TemporaryDirectory() as folder:
            base = ["C", "D", "pack", "--out", str(Path(folder) / "out")]
            bad = [["--", "--expert-cache", value] for value in ("auto", "0", "-1")]
            bad += [["--", "--expert-cache", "2", flag, value] for flag, value in
                    (("--model", "other"), ("--max-running", "2"), ("--expert-profile-save", "learned.prof"))]
            bad += [["--cases", "shared,shared", "--", "--expert-cache", "2"]]
            for flag in ("--temperature", "--top-k", "--top-p", "--min-p", "--seed"):
                for spelling in ([flag, "1"], [flag + "=1"]):
                    bad.append(["--", "--expert-cache", "2", *spelling])
            for flag, values in (("--temperature", ("-.1", "nan", "inf", "1e39", "1e-100")),
                                 ("--top-k", ("-1", "2147483648", "1.5")),
                                 ("--top-p", ("0", "1.1", "nan", "inf", "1e-100")),
                                 ("--min-p", ("-.1", "1.1", "nan", "inf", "1e-100")),
                                 ("--seed", ("-1", "18446744073709551616", "1.5"))):
                bad += [[flag, value, "--", "--expert-cache", "2"] for value in values]
            for extra in bad:
                with self.subTest(extra=extra), mock.patch("sys.stderr", new_callable=io.StringIO):
                    with self.assertRaises(SystemExit):
                        runner.main(base + extra)
            self.assertFalse((Path(folder) / "out").exists())

    def test_sampling_options_reach_each_run_and_the_report(self):
        defaults = {"temperature": 0, "top_k": 0, "top_p": 1, "min_p": 0, "seed": 1}
        cases = ({}, {"temperature": 1, "top_k": 20, "top_p": .95, "min_p": .05, "seed": 18446744073709551615},
                 {"temperature": 1e-45, "top_k": 2147483647, "top_p": 1e-45, "min_p": 1, "seed": 0})
        for changes in cases:
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                for name in ("C", "D", "pack"):
                    (root / name).write_text(name)
                out = root / "output"
                args = [str(root / name) for name in ("C", "D", "pack")]
                args += ["--out", str(out), "--contexts", "8", "--slots", "1", "--cases", "shared", "--rounds", "1"]
                for key, value in changes.items():
                    args += ["--" + key.replace("_", "-"), str(value)]
                args += ["--", "--expert-cache", "1000"]
                with mock.patch.object(runner, "idle_devices"), \
                        mock.patch.object(runner, "fixture_seed", return_value=(list(range(8)), {})), \
                        mock.patch.object(runner, "run_configuration", side_effect=lambda *a: run()) as execute:
                    self.assertEqual(runner.main(args), 0)
                expected = {**defaults, **changes}
                self.assertEqual(json.loads((out / "report.json").read_text())["sampling"], expected)
                self.assertEqual(execute.call_count, 4)
                for call in execute.call_args_list:
                    self.assertEqual(call.args[6], expected)
                    for key in expected:
                        self.assertNotIn("--" + key.replace("_", "-"), call.args[1])

    def test_sampling_is_forwarded_to_each_generation_request(self):
        class Token(int):
            lp = (-.25, [(i, -.25) for i in range(5)])

        sampling = {"temperature": 1., "top_k": 20, "top_p": .95, "min_p": .05, "seed": 18446744073709551615}
        engine = mock.Mock(last={"reused": 1, "finish": "length"}, generate=mock.Mock(return_value=[Token(1)] * 2))
        runner.run_wave(engine, [[1], [2]], 2, sampling)
        self.assertEqual(engine.generate.call_count, 2)
        for call in engine.generate.call_args_list:
            parameters = call.args[2]
            self.assertEqual({key: parameters[key] for key in sampling}, sampling)
            keys = runner.RecordedEngine.sampling_keys(parameters)
            for word in ("temperature=1.0", "top_k=20", "top_p=0.95", "min_p=0.05", "seed=18446744073709551615"):
                self.assertIn(word, keys.split())

    def test_standalone_help_works_outside_the_checkout(self):
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run([sys.executable, str(PROGRAM / "cooperative_attention_gpu.py"), "--help"],
                                    cwd=folder, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--placement", result.stdout)
        for flag in ("--temperature", "--top-k", "--top-p", "--min-p", "--seed"):
            self.assertIn(flag, result.stdout)


if __name__ == "__main__":
    unittest.main()
