"""Isolated memory phases M0-M4 with phase-tagged sampling (platform-neutral rules).

The worker supplies readers and actions through ``MemoryOperations``. This module
fixes the order of synchronization, counter resets and readings at every phase
boundary, applies the sampled-versus-lifetime peak rule and derives the labelled
quantities. Host RSS and allocator figures are kept under separate labels and are
never summed.

Every raw sample is persisted in the sampler log together with the phase
transitions, so that offline verification reconstructs each phase's sampled
maximum and sample count from the stored samples and checks that no sample is
attributed to a phase it was not taken in.
"""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from .efficiency_statistics import MIB

PHASES = ("M0", "M1", "M2", "M3", "M4")
SAMPLED = ("loading", "warmup", "observation")
SAMPLER_INTERVAL_S = 0.001


class PhaseSampler:
    """Background 1 ms sampler writing one ordered log of transitions and samples.

    A reading is taken, tagged and logged under the same lock that phase
    transitions take. A sample is therefore wholly before or wholly after a
    transition, and it carries the phase that was open while it was read. No
    reading is taken while no phase is open (at the boundary reads and resets).
    Log entries are ``["open", phase]``, ``["close", phase]``,
    ``["sample", phase, value]`` and ``["error", phase]``.
    """

    def __init__(self, reader, interval=SAMPLER_INTERVAL_S):
        self._reader = reader
        self._interval = interval
        self._phase = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self.log = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            with self._lock:
                if self._phase is not None:
                    try:
                        value = self._reader()
                    except OSError:
                        self.log.append(["error", self._phase])
                    else:
                        self.log.append(["sample", self._phase, value])
            self._stop.wait(self._interval)

    def start(self):
        self._thread.start()

    def open(self, phase):
        with self._lock:
            if self._phase is not None:
                raise ValueError(f"Phase {self._phase} is still open")
            self._phase = phase
            self.log.append(["open", phase])

    def close(self):
        with self._lock:
            if self._phase is None:
                raise ValueError("No phase is open")
            self.log.append(["close", self._phase])
            self._phase = None

    def stop(self):
        self._stop.set()
        self._thread.join()


def summarize_samples(log):
    """Validate the sampler log and reconstruct each phase's maximum and count."""
    maxima = dict.fromkeys(SAMPLED)
    counts = dict.fromkeys(SAMPLED, 0)
    errors = dict.fromkeys(SAMPLED, 0)
    opened, current = [], None
    if type(log) is not list:
        raise ValueError("Sampler log must be a list")
    for entry in log:
        if type(entry) is not list or not entry:
            raise ValueError("Malformed sampler log entry")
        kind = entry[0]
        if kind == "open":
            if (
                len(entry) != 2
                or current is not None
                or len(opened) == len(SAMPLED)
                or entry[1] != SAMPLED[len(opened)]
            ):
                raise ValueError("Sampler phases opened out of the registered order")
            current = entry[1]
            opened.append(current)
        elif kind == "close":
            if len(entry) != 2 or current is None or entry[1] != current:
                raise ValueError("Sampler phase closed out of order")
            current = None
        elif kind == "sample":
            if len(entry) != 3 or current is None or entry[1] != current:
                raise ValueError("A sample is tagged to a phase that was not open")
            value = entry[2]
            if type(value) is not int or value < 0:
                raise ValueError("Memory samples must be non-negative integer bytes")
            counts[current] += 1
            maxima[current] = (
                value if maxima[current] is None else max(maxima[current], value)
            )
        elif kind == "error":
            if len(entry) != 2 or current is None or entry[1] != current:
                raise ValueError(
                    "A sampler error is tagged to a phase that was not open"
                )
            errors[current] += 1
        else:
            raise ValueError(f"Unknown sampler log entry {kind!r}")
    if current is not None or opened != list(SAMPLED):
        raise ValueError("Sampler log does not open and close every sampled phase")
    return {
        "sampled_maximum": maxima,
        "sample_counts": counts,
        "sampler_errors": errors,
    }


def sampled_maximum(sampled, *bounds):
    """A phase's sampled maximum always includes its two bounding point values."""
    values = [v for v in (sampled, *bounds) if v is not None]
    return max(values) if values else None


def phase_peak(sampled, h_start, h_end):
    """Raise the sampled maximum to H_end only if the lifetime counter rose."""
    if sampled is None:
        return {"peak": None, "lifetime_contributed": False, "status": "unavailable"}
    if h_start is not None and h_end is not None and h_end > h_start:
        return {
            "peak": max(sampled, h_end),
            "lifetime_contributed": True,
            "status": "sampled and lifetime",
        }
    return {
        "peak": sampled,
        "lifetime_contributed": False,
        "status": "sampled only; transients below the earlier high-water mark can be missed",
    }


@dataclass
class MemoryOperations:
    """Worker-supplied callables. ``allocator`` and ``reset_peaks`` may be None (CPU).

    ``observed_batch`` returns the batch output. The output of the 20th observed
    batch stays referenced until the M4 point values have been read, so that M4 is
    captured before any deallocation of the final output.
    """

    inputs: Callable[[], None]
    load: Callable[[], None]
    warmup_batch: Callable[[int], None]
    observed_batch: Callable[[int], object]
    synchronize: Callable[[], None]
    host: Callable[[], dict]
    rss: Callable[[], int]
    reset_hwm: Callable[[], bool]
    system: Callable[[], dict]
    allocator: Callable[[], dict] | None = None
    reset_peaks: Callable[[], None] | None = None
    sampler_interval: float = SAMPLER_INTERVAL_S
    warmup: int = 20
    observed: int = 20


class PairPhaseSampler(PhaseSampler):
    """Windows sampler: one reading holds ``WorkingSetSize`` and ``PrivateUsage``.

    Both values come from one ``GetProcessMemoryInfo`` call, so they belong to the
    same instant and the same phase tag. Log entries are
    ``["sample", phase, working_set, private]``.

    The pause between readings uses ``time.sleep``, which on Windows (Python 3.11
    and later) waits on a high-resolution timer. ``threading.Event.wait`` follows
    the system timer tick (15.6 ms by default), which would make the nominal
    1 ms sampler about 15 times coarser. The nominal interval is 1 ms; no 1 ms
    resolution is guaranteed. Measured on the registered laptop: about
    1.6-1.7 ms between readings during ordinary operation and during PyTorch
    forward passes, and coarser (about 18 ms) while the process runs
    Python-heavy sections that hold the interpreter lock.
    """

    def _run(self):
        while not self._stop.is_set():
            with self._lock:
                if self._phase is not None:
                    try:
                        working_set, private = self._reader()
                    except OSError:
                        self.log.append(["error", self._phase])
                    else:
                        self.log.append(["sample", self._phase, working_set, private])
            time.sleep(self._interval)


PAIR_METRICS = ("working_set", "private")


def summarize_pair_samples(log):
    """Validate a Windows sampler log and reconstruct per-metric maxima and counts."""
    maxima = {m: dict.fromkeys(SAMPLED) for m in PAIR_METRICS}
    counts = dict.fromkeys(SAMPLED, 0)
    errors = dict.fromkeys(SAMPLED, 0)
    single = []
    if type(log) is not list:
        raise ValueError("Sampler log must be a list")
    for entry in log:
        if type(entry) is not list or not entry:
            raise ValueError("Malformed sampler log entry")
        if entry[0] == "sample":
            if len(entry) != 4:
                raise ValueError("A Windows sample holds working set and private bytes")
            values = entry[2:]
            if any(type(v) is not int or v < 0 for v in values):
                raise ValueError("Memory samples must be non-negative integer bytes")
            single.append(["sample", entry[1], 0])
            phase = entry[1]
            for metric, value in zip(PAIR_METRICS, values, strict=True):
                current = maxima[metric].get(phase)
                if phase in maxima[metric]:
                    maxima[metric][phase] = (
                        value if current is None else max(current, value)
                    )
        else:
            single.append(entry)
    # The phase order, tags and error placement follow the single-metric rules.
    ordered = summarize_samples(single)
    counts, errors = ordered["sample_counts"], ordered["sampler_errors"]
    return {
        "sampled_maximum": maxima,
        "sample_counts": counts,
        "sampler_errors": errors,
    }


def run_phases(ops, events=None, *, sampler_type=None, summarize=None):
    """Execute M0-M4 in the frozen order and return raw point and peak readings.

    Each sampled phase is opened immediately before its work and closed after its
    work has been synchronized, before the boundary point values are read and the
    peak counters are reset. The last observed output is released only after M4.
    ``sampler_type`` and ``summarize`` default to the single-metric DGX sampler;
    Windows passes ``PairPhaseSampler`` and ``summarize_pair_samples``.
    """
    sampler_type = sampler_type or PhaseSampler
    summarize = summarize or summarize_samples
    events = events if events is not None else []

    def read(phase):
        ops.synchronize()
        row = {"host": ops.host(), "system": ops.system()}
        if ops.allocator is not None:
            row["allocator"] = ops.allocator()
        events.append(("read", phase))
        return row

    def reset():
        if ops.reset_peaks is not None:
            ops.reset_peaks()
            events.append(("reset_peaks", None))

    def begin(phase):
        sampler.open(phase)
        events.append(("phase", phase))

    def end(phase):
        ops.synchronize()
        sampler.close()
        events.append(("end", phase))

    sampler = sampler_type(ops.rss, ops.sampler_interval)
    points = {"M0": read("M0")}
    ops.inputs()
    points["M1"] = read("M1")
    sampler.start()
    try:
        reset()
        begin("loading")
        ops.load()
        end("loading")
        points["M2"] = read("M2")
        reset()
        begin("warmup")
        for i in range(ops.warmup):
            ops.warmup_batch(i)
            events.append(("warmup", i))
        end("warmup")
        points["M3"] = read("M3")
        reset()
        hwm_reset = ops.reset_hwm()
        events.append(("reset_hwm", hwm_reset))
        observation_start = ops.host()
        begin("observation")
        output = None
        for i in range(ops.observed):
            output = ops.observed_batch(i)
            events.append(("observed", i))
        end("observation")
        # The 20th observed output is still referenced: M4 precedes its release.
        points["M4"] = read("M4")
        del output
        events.append(("release_output", None))
    finally:
        sampler.stop()
    summary = summarize(sampler.log)
    return {
        "points": points,
        "observation_start_host": observation_start,
        "vmhwm_reset_succeeded": hwm_reset,
        "sampler_log": sampler.log,
        **summary,
        "sampler_interval_s": ops.sampler_interval,
        "events": [list(e) for e in events],
    }


def _mib(value):
    return None if value is None else value / MIB


def derive(raw, *, rss_key="rss_bytes", hwm_key="hwm_bytes"):
    """Labelled host and allocator quantities from one phase record.

    Sampled phase maxima and counts are reconstructed from the stored sampler log,
    never taken from stored summaries.
    """
    p = raw["points"]
    sampling = summarize_samples(raw["sampler_log"])
    host = {k: p[k]["host"] for k in PHASES}
    rss = {k: host[k].get(rss_key) for k in PHASES}
    hwm = {k: host[k].get(hwm_key) for k in PHASES}
    loading = phase_peak(
        sampled_maximum(sampling["sampled_maximum"]["loading"], rss["M1"], rss["M2"]),
        hwm["M1"],
        hwm["M2"],
    )
    observation = phase_peak(
        sampled_maximum(
            sampling["sampled_maximum"]["observation"], rss["M3"], rss["M4"]
        ),
        raw["observation_start_host"].get(hwm_key),
        hwm["M4"],
    )
    result = {
        "host_rss": {
            "unit": "bytes",
            "point_values": rss,
            "lifetime_high_water": hwm,
            "sampled_phase_maximum": sampling["sampled_maximum"],
            "sample_counts": sampling["sample_counts"],
            "sampler_errors": sampling["sampler_errors"],
            "loading_phase_peak": loading,
            "observation_phase_peak": observation,
            "vmhwm_reset_succeeded": raw["vmhwm_reset_succeeded"],
            "derived_mib": {
                "model_residency": _diff(rss["M2"], rss["M1"]),
                "loading_transient": _diff(loading["peak"], rss["M1"]),
                "steady_state_increment": _diff(rss["M3"], rss["M2"]),
                "inference_increment": _diff(observation["peak"], rss["M2"]),
            },
        }
    }
    if "allocator" in p["M0"]:
        alloc = {k: p[k]["allocator"] for k in PHASES}
        allocated = {k: alloc[k]["allocated_bytes"] for k in PHASES}
        reserved = {k: alloc[k]["reserved_bytes"] for k in PHASES}
        result["cuda_allocator"] = {
            "unit": "bytes",
            "scope": (
                "PyTorch caching allocator only; excludes the CUDA context, loaded "
                "modules, library-internal and driver allocations. Not total "
                "unified-memory use and never summed with host RSS."
            ),
            "allocated_point_values": allocated,
            "reserved_point_values": reserved,
            "phase_peak_allocated": {
                "loading": alloc["M2"]["max_allocated_bytes"],
                "warmup": alloc["M3"]["max_allocated_bytes"],
                "observation": alloc["M4"]["max_allocated_bytes"],
            },
            "phase_peak_reserved": {
                "loading": alloc["M2"]["max_reserved_bytes"],
                "warmup": alloc["M3"]["max_reserved_bytes"],
                "observation": alloc["M4"]["max_reserved_bytes"],
            },
            "derived_mib": {
                "model_residency": _diff(allocated["M2"], allocated["M1"]),
                "loading_transient": _diff(
                    alloc["M2"]["max_allocated_bytes"], allocated["M1"]
                ),
                "steady_state_increment": _diff(allocated["M3"], allocated["M2"]),
                "inference_increment": _diff(
                    alloc["M4"]["max_allocated_bytes"], allocated["M2"]
                ),
            },
        }
        result["primary_metric"] = {
            "name": "observation-phase peak allocated bytes",
            "bytes": alloc["M4"]["max_allocated_bytes"],
        }
    free = [p[k]["system"].get("free_bytes") for k in ("M0", "M4")]
    result["system_level"] = {
        "label": "system-level observation (torch.cuda.mem_get_info); not process memory",
        "free_bytes": {k: p[k]["system"].get("free_bytes") for k in PHASES},
        "total_bytes": p["M0"]["system"].get("total_bytes"),
        "free_delta_M0_to_M4_mib": _diff(free[0], free[1]),
    }
    return result


WINDOWS_METRICS = {
    "working_set": ("working_set_bytes", "peak_working_set_bytes"),
    "private_commit": ("private_bytes", "peak_pagefile_bytes"),
}


def derive_windows(raw):
    """Windows ``PROCESS_MEMORY_COUNTERS_EX`` quantities (protocol: Windows metrics).

    For each metric the loading and observation phase peaks are the sampled
    maxima, including their two bounding point values, raised to the lifetime
    counter at the phase end only if the counter rose during the phase.
    ``PeakWorkingSetSize`` pairs with working-set samples and
    ``PeakPagefileUsage`` with ``PrivateUsage`` samples. Windows cannot reset the
    lifetime counters. Sampled maxima are reconstructed from the stored log.
    """
    p = raw["points"]
    sampling = summarize_pair_samples(raw["sampler_log"])
    result = {}
    for (name, (point_key, life_key)), sampled_name in zip(
        WINDOWS_METRICS.items(), PAIR_METRICS, strict=True
    ):
        point = {k: p[k]["host"][point_key] for k in PHASES}
        life = {k: p[k]["host"][life_key] for k in PHASES}
        sampled = sampling["sampled_maximum"][sampled_name]
        loading = phase_peak(
            sampled_maximum(sampled["loading"], point["M1"], point["M2"]),
            life["M1"],
            life["M2"],
        )
        observation = phase_peak(
            sampled_maximum(sampled["observation"], point["M3"], point["M4"]),
            raw["observation_start_host"][life_key],
            life["M4"],
        )
        result[name] = {
            "unit": "bytes",
            "point_values": point,
            "lifetime_high_water": life,
            "sampled_phase_maximum": sampled,
            "loading_phase_peak": loading,
            "observation_phase_peak": observation,
            "derived_mib": {
                "model_residency": _diff(point["M2"], point["M1"]),
                "loading_transient": _diff(loading["peak"], point["M1"]),
                "steady_state_increment": _diff(point["M3"], point["M2"]),
                "inference_increment": _diff(observation["peak"], point["M2"]),
            },
        }
    result["sampling"] = {
        "sample_counts": sampling["sample_counts"],
        "sampler_errors": sampling["sampler_errors"],
        "lifetime_counter_reset": "not supported on Windows (never reset)",
        "limitation": "A transient between samples that stays below an earlier "
        "high-water mark can be missed",
    }
    result["baselines"] = {
        k: {m: p[k]["host"][WINDOWS_METRICS[m][0]] for m in WINDOWS_METRICS}
        for k in ("M0", "M1")
    }
    result["system_level"] = {
        "label": "GlobalMemoryStatusEx context; not process memory",
        "M0": p["M0"]["system"],
        "M4": p["M4"]["system"],
    }
    peak = result["working_set"]["observation_phase_peak"]["peak"]
    result["primary_metric"] = {
        "name": "observation-phase peak working set",
        "bytes": peak,
    }
    result["secondary_metric"] = {
        "name": "observation-phase peak private commit",
        "bytes": result["private_commit"]["observation_phase_peak"]["peak"],
    }
    return result


def _diff(after, before):
    if after is None or before is None:
        return None
    return _mib(after - before)


def check_order(events, warmup=20, observed=20):
    """Verify that every reset, phase transition and read occurred at its boundary.

    The exact warm-up and observed batch counts are part of the registered order.
    M4 must be read after the observation phase closes and before the final
    output is released.
    """
    expected = [
        ("read", "M0"),
        ("read", "M1"),
        ("reset_peaks", None),
        ("phase", "loading"),
        ("end", "loading"),
        ("read", "M2"),
        ("reset_peaks", None),
        ("phase", "warmup"),
        *(("warmup", i) for i in range(warmup)),
        ("end", "warmup"),
        ("read", "M3"),
        ("reset_peaks", None),
    ]
    tail = [
        ("phase", "observation"),
        *(("observed", i) for i in range(observed)),
        ("end", "observation"),
        ("read", "M4"),
        ("release_output", None),
    ]
    events = [tuple(e) for e in events]
    has_resets = any(e[0] == "reset_peaks" for e in events)
    if not has_resets:
        expected = [e for e in expected if e[0] != "reset_peaks"]
    head, rest = events[: len(expected)], events[len(expected) :]
    if (
        head != expected
        or len(rest) != len(tail) + 1
        or rest[0][0] != "reset_hwm"
        or len(rest[0]) != 2
        or type(rest[0][1]) is not bool
    ):
        raise ValueError("Memory phase boundaries are out of the registered order")
    if rest[1:] != tail:
        raise ValueError("Memory observation phase differs from the registered order")
