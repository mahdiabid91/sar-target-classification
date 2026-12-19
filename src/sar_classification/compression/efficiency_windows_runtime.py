"""Windows runtime identity contract: four field classes with per-field provenance.

The approved plan stores one expected record per registered configuration (1 and 4
intra-op threads). Preflight, every probe and every worker compare their full
record with the expected record of their own configuration, field by field and
exactly (protocol: runtime identity contract).

* **Immutable identity.** The benchmark-plan runtime projection
  (``benchmark_campaign._runtime`` of the predictive-plan runtime) pins the
  predictive-plan fields; the historical benchmark plan pins hostname, the CPU
  with its stepping (inside the runtime ``cpu`` field), the topology of CPUs 0, 2,
  4 and 6, the ISA capabilities, the power scheme, AC power, the idle threshold,
  ``interop_threads`` = 1 and affinity [0, 2, 4, 6].
* **Authorized per configuration.** ``cpu_threads``, ``thread_environment`` and
  ``cpu_affinity``. The predictive plan's 4 threads and 20-CPU affinity are the
  recorded authorized departure and are never compared with benchmark values.
* **Dependent.** The five thread-dependent ``parallel_info`` lines; each present
  line must report the configured thread count.
* **Worker-specific.** Seed, model, workload, repetition, threads and the reviewed
  revision with its source fingerprint; checked against the plan entry of each
  worker by the aggregate validators, never part of configuration identity.

Every reader is injectable; nothing here executes a kernel or reads a tensor.
"""

from . import efficiency_windows_matrix as windows
from .benchmark_campaign import _runtime
from .dynamic_benchmark import _THREAD_ENVIRONMENT

PREDICTIVE_PLAN = "069add54c5987d9be26768f212e8a07d51c79a6208be1ed2cc670b1847d841a6"
BENCHMARK_PLAN_FILE = "acbccb9cd76b9ad359562c7484719e6f45b52030096fa635b81dd6b4a55f4f05"
DEPENDENT_PREFIXES = (
    "at::get_num_threads() :",
    "omp_get_max_threads() :",
    "mkl_get_max_threads() :",
    "OMP_NUM_THREADS :",
    "MKL_NUM_THREADS :",
)
IMMUTABLE_BENCHMARK_FIELDS = (
    "hostname",
    "cpu_isa",
    "cpu_topology",
    "power",
    "idle_threshold",
    "interop_threads",
    "affinity",
)
AUTHORIZED_FIELDS = ("cpu_threads", "thread_environment", "cpu_affinity")
WORKER_SPECIFIC = (
    "seed",
    "model",
    "workload",
    "repetition",
    "threads",
    "reviewed_revision",
    "measurement_source_sha256",
)


class RuntimeContractError(RuntimeError):
    """Blocking Windows runtime identity failure; never retried."""


def _require(condition, message, error=RuntimeContractError):
    if not condition:
        raise error(message)


def selected_topology(cores):
    """The topology records of the physical cores holding CPUs 0, 2, 4 and 6."""
    wanted = set(windows.AFFINITY)
    return sorted(
        (r for r in cores if set(r["logical_cpus"]) & wanted),
        key=lambda r: r["logical_cpus"],
    )


def provenance(runtime_fields):
    rows = {
        f"runtime.{k}": f"predictive plan {PREDICTIVE_PLAN[:8]}… runtime, through the "
        f"historical benchmark-plan projection"
        for k in runtime_fields
    }
    rows["runtime.parallel_info"] = (
        f"predictive plan {PREDICTIVE_PLAN[:8]}…, parallel_info lines other than the "
        "five dependent lines"
    )
    rows.update(
        {
            "hostname": "historical benchmark plan acbccb9c… (hostname)",
            "cpu_isa": "historical benchmark plan acbccb9c… (cpu_isa; import "
            "condition 3 ISA capabilities)",
            "cpu_topology": "historical benchmark plan acbccb9c… (topology of CPUs "
            "0, 2, 4, 6)",
            "power": "historical benchmark plan acbccb9c… (AC power, Balanced scheme)",
            "idle_threshold": "historical benchmark idle guard (0.9)",
            "interop_threads": "historical benchmark plan acbccb9c… (inter_op_threads)",
            "affinity": "historical benchmark plan acbccb9c… (affinity)",
            "cpu_threads": "authorized per configuration",
            "thread_environment": "authorized per configuration",
            "cpu_affinity": "authorized per configuration",
            "dependent": "dependent on cpu_threads (parallel_info thread lines)",
        }
    )
    return rows


def expected_contract(benchmark_plan, predictive_runtime):
    """Expected records for the two registered configurations, with provenance.

    ``benchmark_plan`` is the verified historical benchmark plan (acbccb9c…) and
    ``predictive_runtime`` the verified predictive-plan runtime (069add54…).
    """
    immutable_runtime = benchmark_plan["runtime"]
    _require(
        _runtime(predictive_runtime) == immutable_runtime,
        "Historical benchmark-plan runtime is not the projection of the "
        "predictive-plan runtime",
        ValueError,
    )
    power = benchmark_plan["power"]
    _require(
        power["ac_online"] is True
        and "381b4222-f694-41f0-9685-ff5bb260df2e" in power["power_policy"]
        and benchmark_plan["affinity"] == list(windows.AFFINITY)
        and benchmark_plan["inter_op_threads"] == windows.INTEROP_THREADS
        and benchmark_plan["intra_op_threads"] == list(windows.THREADS),
        "Historical benchmark plan differs from the registered Windows settings",
        ValueError,
    )
    immutable = {
        "runtime": immutable_runtime,
        "hostname": benchmark_plan["hostname"],
        "cpu_isa": benchmark_plan["cpu_isa"],
        "cpu_topology": selected_topology(benchmark_plan["cpu_topology"]),
        "power": {k: power[k] for k in ("ac_online", "power_policy")},
        "idle_threshold": windows.IDLE["threshold"],
        "interop_threads": windows.INTEROP_THREADS,
        "affinity": list(windows.AFFINITY),
    }
    configurations = {
        str(t): {
            "immutable": immutable,
            "authorized": {
                "cpu_threads": t,
                "thread_environment": dict.fromkeys(_THREAD_ENVIRONMENT, str(t)),
                "cpu_affinity": list(windows.AFFINITY),
            },
            "dependent": dict.fromkeys(DEPENDENT_PREFIXES, str(t)),
        }
        for t in windows.THREADS
    }
    return {
        "configurations": configurations,
        "provenance": provenance(sorted(immutable_runtime)),
        "classes": {
            "immutable": ["runtime", *IMMUTABLE_BENCHMARK_FIELDS],
            "authorized": list(AUTHORIZED_FIELDS),
            "dependent": list(DEPENDENT_PREFIXES),
            "worker_specific": list(WORKER_SPECIFIC),
        },
        "authorized_departure": {
            "predictive_cpu_threads": predictive_runtime.get("cpu_threads"),
            "predictive_cpu_affinity": predictive_runtime.get("cpu_affinity"),
            "predictive_thread_environment": predictive_runtime.get(
                "thread_environment"
            ),
            "note": "Recorded, not compared with benchmark values",
        },
    }


def dependent_lines(parallel_info):
    """Values of the present dependent lines, keyed by their prefix."""
    found = {}
    for line in parallel_info.splitlines():
        stripped = line.strip()
        for prefix in DEPENDENT_PREFIXES:
            if stripped.startswith(prefix):
                found[prefix] = stripped[len(prefix) :].strip()
    return found


def observation(environment, hostname, cpu_isa, topology, power):
    """A worker's or probe's full runtime record, as read in its own process."""
    return {
        "environment": environment,
        "hostname": hostname,
        "cpu_isa": cpu_isa,
        "cpu_topology": selected_topology(topology),
        "power": {k: power.get(k) for k in ("ac_online", "power_policy")},
    }


def compare(record, expected):
    """Field-level differences of one record against one configuration, by class."""
    env = record["environment"]
    immutable, authorized = expected["immutable"], expected["authorized"]
    differences = {}

    def differ(field, klass, wanted, observed):
        if wanted != observed:
            differences[field] = {
                "class": klass,
                "expected": wanted,
                "observed": observed,
            }

    try:
        projected = _runtime(env)
    except (KeyError, TypeError, AttributeError) as exc:
        return {"runtime": {"class": "immutable", "error": repr(exc)}}
    for key in sorted(projected.keys() | immutable["runtime"].keys()):
        differ(
            f"runtime.{key}",
            "immutable",
            immutable["runtime"].get(key),
            projected.get(key),
        )
    for key in ("hostname", "cpu_isa", "cpu_topology", "power"):
        differ(key, "immutable", immutable[key], record.get(key))
    differ(
        "interop_threads",
        "immutable",
        immutable["interop_threads"],
        env.get("interop_threads"),
    )
    differ("affinity", "immutable", immutable["affinity"], env.get("cpu_affinity"))
    for key in AUTHORIZED_FIELDS:
        differ(key, "authorized", authorized[key], env.get(key))
    present = dependent_lines(env.get("parallel_info", ""))
    for prefix, value in present.items():
        differ(f"dependent.{prefix}", "dependent", expected["dependent"][prefix], value)
    return differences


def require_contract(record, contract, threads):
    differences = compare(record, contract["configurations"][str(threads)])
    _require(
        not differences, f"Windows runtime identity contract failed: {differences}"
    )
    return record


def configuration_identity(record):
    """The record without worker-specific fields (it holds none by construction)."""
    return {k: v for k, v in record.items() if k not in WORKER_SPECIFIC}


def power_matches(contract, observed):
    wanted = contract["configurations"]["4"]["immutable"]["power"]
    return all(observed.get(k) == v for k, v in wanted.items())
