"""Measurement helpers for repeated serving experiments."""
from __future__ import annotations

import bisect
import csv
import hashlib
import math
import subprocess
import threading
import time
from pathlib import Path

from serve.engine.console import norm_bus, parse_cards
from serve.engine.flags import flag_value


WAVE_SCOPE = "warmed serving-wave wall time including restore, admission, protocol/logprob recording and delivery"


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values, fraction):
    if not 0 <= fraction <= 1:
        raise ValueError("percentile fraction is outside [0, 1]")
    ordered = sorted(values)
    if not ordered:
        return None
    at = (len(ordered) - 1) * fraction
    low = int(at)
    return ordered[low] + (ordered[min(low + 1, len(ordered) - 1)] - ordered[low]) * (at - low)


def wave_metrics(rows, elapsed):
    total = sum(len(row["tokens"]) for row in rows)
    gaps = [b - a for row in rows for a, b in zip(row["token_times_s"], row["token_times_s"][1:])]
    accepted = sum(row["metrics"].get("drafts_accepted", 0) for row in rows)
    offered = sum(row["metrics"].get("drafts_offered", 0) for row in rows)
    return {"scope": WAVE_SCOPE, "wall_s": elapsed, "tokens": total, "aggregate_tokens_s": total / elapsed if elapsed > 0 else None,
            "session_tokens_s": [len(row["tokens"]) / row["wall_s"] for row in rows],
            "ttft_s": {str(p): percentile([row["first_token_s"] for row in rows], p) for p in (.5, .95, .99)},
            "delivery_gap_s": {str(p): percentile(gaps, p) for p in (.5, .95, .99)},
            "drafts_accepted": accepted, "drafts_offered": offered,
            "speculative_acceptance": accepted / offered if offered else None,
            "windows": sum(row["metrics"].get("windows", 0) for row in rows),
            "reused_tokens": [row["metrics"].get("reused") for row in rows]}


def profile_provenance(args):
    result = {}
    for flag in ("--expert-profile", "--expert-profile-save"):
        if path := flag_value(args, flag):
            path = Path(path).resolve()
            result[flag] = {"path": str(path), "exists": path.is_file()}
            if path.is_file():
                result[flag].update(bytes=path.stat().st_size, sha256=file_digest(path))
    return result


def residency_snapshot(engine):
    raw = engine.stats_snapshot()
    cards = parse_cards(raw["cards"])
    if (not cards or len(cards) != len(raw["cards"].split(";")) or
            any(not bus or c["expert_slots"] < 0 or c["experts"] < 0 for bus, c in cards.items())):
        raise RuntimeError("STATS did not provide valid per-card expert residency")
    homes, routed = raw["homes"], raw["routed"]
    if (raw["kind"] not in ("experts", "weights") or raw["total"] <= 0 or not homes or
            len(homes) != min(576, raw["total"]) or len(homes) != len(routed) or any(routed) or
            any(h not in (0, 1, 2, 3) for h in homes)):
        raise RuntimeError("STATS did not provide an idle residency map")
    return {"generation": raw["generation"], "kind": raw["kind"], "total": raw["total"], "homes": homes,
            "cards": {bus: {"expert_slots": c["expert_slots"], "expert_mib": c["experts"] >> 20,
                            "kv_mib": None if c["kv"] is None else c["kv"] >> 20} for bus, c in cards.items()},
            "ram_experts_mib": engine.info.get("ram_experts_mib"),
            "map_scope": "one expert per cell" if raw["kind"] == "experts" and len(homes) == raw["total"] else
                         "idle tier buckets; not full per-expert identity",
            "memory_resolution_bytes": 1 << 20}


def residency_signature(snapshot):
    return {"kind": snapshot["kind"], "total": snapshot["total"], "homes": snapshot["homes"],
            "ram_experts_mib": snapshot.get("ram_experts_mib"),
            "cards": {bus: {k: c[k] for k in ("expert_slots", "expert_mib")}
                      for bus, c in snapshot["cards"].items()}}


def controlled_residency(args, snapshots, profiles):
    issues = []
    try:
        if int(flag_value(args, "--expert-cache") or "0") <= 0:
            raise ValueError
    except ValueError:
        issues.append("expert-cache capacity is not a positive fixed number")
    if any(flag_value(args, flag) != "0" for flag in ("--adapt-swaps", "--peer-adapt-swaps")):
        issues.append("expert adaptation is not disabled")
    if flag_value(args, "--expert-profile-save") is not None:
        issues.append("a learned profile can replace the requested profile")
    if set(snapshots) != {"start", "warm", "end"}:
        issues.append("start, warm and end residency evidence is incomplete")
    values = list(snapshots.values())
    signature = residency_signature(values[0]) if values else None
    if any(residency_signature(s) != signature for s in values[1:]):
        issues.append("per-card capacity or idle tier map changed")
    if set(profiles) != {"before", "after"} or profiles.get("before") != profiles.get("after"):
        issues.append("expert-profile provenance changed or is missing")
    profile = profiles.get("before", {}).get("--expert-profile")
    bucketed = any(s["kind"] == "experts" and s["total"] > len(s["homes"]) for s in values)
    if bucketed and (not profile or not profile.get("exists") or not profile.get("sha256")):
        issues.append("bucketed residency needs a stable explicit --expert-profile digest")
    if bucketed and any(not isinstance(s.get("ram_experts_mib"), int) or s["ram_experts_mib"] < 0 for s in values):
        issues.append("bucketed residency needs the engine's reported RAM expert MiB")
    return {"verified": not issues, "issues": issues, "signature": signature, "profile": profile,
            "scope": "fixed inputs, exact card slot counts, reported MiB and idle tier summaries; not a full runtime identity dump"}


def integrate_power(samples, begin, end):
    """Interpolate only inside measured coverage; never extrapolate missing power samples."""
    if end <= begin or len(samples) < 2:
        return None
    samples = sorted(samples)
    times = [row[0] for row in samples]
    if times[0] > begin or times[-1] < end or any(b <= a for a, b in zip(times, times[1:])):
        return None

    def at(t):
        i = max(0, min(len(times) - 2, bisect.bisect_right(times, t) - 1))
        a, b = samples[i], samples[i + 1]
        return a[1] + (b[1] - a[1]) * (t - a[0]) / (b[0] - a[0])

    values = [(begin, at(begin)), *(row for row in samples if begin < row[0] < end), (end, at(end))]
    return sum((b[0] - a[0]) * (a[1] + b[1]) / 2 for a, b in zip(values, values[1:]))


class PowerMonitor:
    def __init__(self, path):
        self.path = Path(path)
        self.samples, self.errors = [], []
        self.process = self.thread = None
        self.log = self.path.open("w", encoding="utf-8")

    def start(self):
        command = ["nvidia-smi", "--query-gpu=uuid,pci.bus_id,power.draw,memory.used,power.limit,clocks.sm,clocks.mem,temperature.gpu",
                   "--format=csv,noheader,nounits", "--loop-ms=100"]
        try:
            self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        except OSError as error:
            self.errors.append(str(error))
            return

        def read():
            try:
                for line in self.process.stdout:
                    now = time.monotonic()
                    self.log.write(f"{now:.9f}," + line)
                    self.log.flush()
                    fields = next(csv.reader([line]))
                    if len(fields) != 8 or not fields[0].strip() or not norm_bus(fields[1]):
                        self.errors.append("unrecognized power sample: " + line.strip())
                        continue
                    values = []
                    for value in fields[2:]:
                        try:
                            number = float(value.strip())
                        except ValueError:
                            number = math.nan
                        values.append(number if math.isfinite(number) and number >= 0 else None)
                    self.samples.append((now, fields[0].strip(), norm_bus(fields[1]), *values))
            except Exception as error:
                self.errors.append(f"power reader failed: {type(error).__name__}: {error}")

        self.thread = threading.Thread(target=read, daemon=True)
        self.thread.start()

    def close(self):
        try:
            if self.process is not None:
                if self.process.poll() is None:
                    try:
                        self.process.terminate()
                    except OSError as error:
                        self.errors.append(f"power monitor terminate: {error}")
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
        except Exception as error:
            self.errors.append(f"power monitor cleanup: {type(error).__name__}: {error}")
        finally:
            if self.thread is not None and self.thread.ident is not None:
                self.thread.join(timeout=5)
                if self.thread.is_alive():
                    self.errors.append("power reader did not stop after the monitor exited")
            if self.process is not None and self.process.stdout is not None:
                try:
                    self.process.stdout.close()
                except Exception as error:
                    self.errors.append(f"power monitor pipe cleanup: {type(error).__name__}: {error}")
            self.log.close()

    def result(self, begin, end, tokens, buses):
        result = {}
        samples = list(self.samples)
        wanted = {norm_bus(bus) for bus in buses}
        for device in sorted({row[1] for row in samples}):
            rows = [row for row in samples if row[1] == device]
            active = [row for row in rows if begin <= row[0] <= end]
            missing_power = sum(row[3] is None for row in active)
            times = [row[0] for row in rows]
            covered = rows[max(0, bisect.bisect_right(times, begin) - 1):bisect.bisect_left(times, end) + 1]
            missing_coverage = sum(row[3] is None for row in covered)
            joules = None if missing_coverage else integrate_power([(row[0], row[3]) for row in covered], begin, end)
            observed_buses = {row[2] for row in rows}
            bus = next(iter(observed_buses)) if len(observed_buses) == 1 else ""
            result[device] = {"pci_bus": bus, "used_by_engine": bus in wanted, "joules": joules,
                              "missing_timed_power_samples": missing_power,
                              "missing_coverage_power_samples": missing_coverage,
                              "peak_observed_device_vram_mib": max((row[4] for row in rows if row[4] is not None), default=None),
                              "power_limit_w": sorted({row[5] for row in rows if row[5] is not None}), "timed_samples": len(active),
                              "sm_clock_mhz": [row[6] for row in active], "memory_clock_mhz": [row[7] for row in active],
                              "temperature_c": [row[8] for row in active]}
        matched = {bus: [device for device, row in result.items() if row["pci_bus"] == bus] for bus in wanted}
        complete = bool(wanted) and "" not in wanted and all(len(devices) == 1 for devices in matched.values())
        selected = [devices[0] for devices in matched.values() if len(devices) == 1]
        complete = complete and all(result[device]["joules"] is not None for device in selected) and not self.errors
        energy = sum(result[device]["joules"] for device in selected) if complete else None
        return {"devices": result, "errors": list(self.errors),
                "workload": {"engine_buses": sorted(wanted), "matched_devices": sorted(selected),
                             "unmatched_or_ambiguous_buses": sorted(bus for bus, devices in matched.items() if len(devices) != 1),
                             "joules": energy, "tokens_per_joule": tokens / energy if energy else None},
                "scope": "device-wide sampled energy on engine-associated PCI buses; memory peak includes startup and warmup"}


def idle_devices():
    command = ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name", "--format=csv,noheader"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError("cannot establish device availability: " + result.stderr.strip())
    if result.stdout.strip():
        raise RuntimeError("existing GPU work must finish before this experiment:\n" + result.stdout.strip())
