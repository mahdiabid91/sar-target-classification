"""Windows schema-4 efficiency campaign: preflight, plan, admission, pilot, continuation.

Command classes (protocol: bounded campaign, pilot gate, retries and resume):

* read-only, never charged: ``preflight``, ``status``, ``verify``, ``verify-backup``;
* bookkeeping under the campaign lock, never charged and launching no worker:
  ``authorize``, ``backup``, ``aggregate`` and the recovery of an interrupted
  admission seal by ``admit``;
* execution-capable, charged before execution: ``self-check`` (oracle probes
  only), ``plan``, ``admit``, ``pilot`` and ``continue``. Each starts with the two
  disposable production-oracle probes at 1 and 4 threads, charged before launch.

Every probe and unit is charged before launch and sealed only after its records
validate. A technical failure is sealed and retried once, at once, in a fresh sibling
attempt directory; blocking failures (runtime contract, source identity, oracle)
stop the campaign pending review. Pre-launch waits (idle and power) are never
charged. Rerunning the same command recovers interrupted attempts and continues.

``continue`` runs seeds 58-61 after the independent authorization and a verified
immutable pilot backup. Once the primary path is complete it evaluates conditions
1-7 and the 36-comparison drift sentinel, publishes the sealed
``l0-branch-decision`` and, under the rerun branch, runs the 60 L0 pairs.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

from .._campaign_artifacts import record_sha256
from .._campaign_lock import campaign_lock, start_trainer
from ..training.corrected_artifacts import require, same_record
from . import dynamic_benchmark as benchmark
from . import efficiency_ledger as ledger
from . import efficiency_matrix as matrix
from . import efficiency_windows_aggregate as aggregate
from . import efficiency_windows_authorization as authorization
from . import efficiency_windows_import as history
from . import efficiency_windows_matrix as windows
from . import efficiency_windows_runtime as contract
from . import efficiency_windows_sources as sources
from .combined_ledger import identity, publish, read
from .efficiency_aggregate import record_names

EXIT_CATEGORIES = {
    3: "runtime_contract",
    4: "self_check",
    5: "source_identity",
    6: "oracle",
}
WORKER = "sar_classification.compression.efficiency_worker"
ISA_CAPS = ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA")
DEFAULT_ROOT = "artifacts/opensarship-efficiency/windows-001"
BACKUPS = Path.home() / "sar_experiment_backups"
DEFAULT_BACKUP_PARENT = BACKUPS / "opensarship-efficiency"
DEFAULT_INPUTS = {
    "fitting": BACKUPS
    / "opensarship-final-fitting/evaluated-snapshot/opensarship-final-fitting",
    "class_aware": BACKUPS / "opensarship-class-aware-pruning",
    "bundle": Path("artifacts/sar_reproduction"),
    "predictive_backup": BACKUPS
    / "opensarship-int8-qualification/windows-five-seed-001",
    "predictive_inventory": BACKUPS
    / "opensarship-int8-qualification/windows-five-seed-001-sha256.csv",
    "predictive_original": Path(
        "artifacts/opensarship-int8-qualification/windows-five-seed-001"
    ),
    "dynamic": BACKUPS / "opensarship-dynamic-int8/seed-0057/attempt-001",
    "combined": BACKUPS
    / "opensarship-combined-compression/windows-five-seed-001-final",
    "historical": BACKUPS / "opensarship-int8-benchmark/windows-five-seed-001",
    "historical_inventory": BACKUPS
    / "opensarship-int8-benchmark/windows-five-seed-001-sha256.csv",
    # Separate byte-identical copy of the pinned benchmark plan (acbccb9c…): the
    # runtime-contract provenance when the historical timing root is unusable.
    "benchmark_plan_copy": Path(
        "artifacts/opensarship-int8-benchmark/windows-five-seed-001/benchmark-plan.json"
    ),
}
ATTESTATION = authorization.ATTESTATION


class Stop(RuntimeError):
    """The invocation stops before launching anything further; resume later."""


class Blocked(RuntimeError):
    """A blocking failure: the platform campaign stops pending review."""


class Incomplete(RuntimeError):
    """A frozen cap is exhausted: the campaign ends as incomplete."""


def _utc(now=None):
    return (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def launch_process(command, log, lock, env):
    with log.open("xb") as out:
        process = start_trainer(command, out, subprocess.STDOUT, lock, env=env)
        return process.wait()


def _git():
    from ..training.runtime import _git_info

    return _git_info()


def _topology():
    from .benchmark_campaign import _topology as read_topology

    return read_topology()


@dataclass
class Host:
    """Every host interaction of the Windows orchestrator; injectable for tests."""

    idle: object = benchmark._idle_fraction
    power: object = benchmark._power
    hostname: object = platform.node
    affinity: object = benchmark.affinity
    topology: object = _topology
    git: object = _git
    launch: object = launch_process
    free_disk: object = ledger.free_disk
    filesystem: object = ledger.filesystem
    now: object = field(default=lambda: datetime.now(timezone.utc))
    environ: dict = field(default_factory=lambda: os.environ)
    system: str = sys.platform
    python: str = sys.executable
    repo: Path = benchmark._REPO
    resolve_sources: object = sources.windows_sources
    contract_source: object = sources.contract_plan_source
    schema3_verify: object = history.schema3_verify
    worker_environment: object = benchmark._worker_environment


# ------------------------------------------------------------------ preflight


def host_preflight(host, runtime_contract):
    """Read-only Windows host checks against the immutable contract fields.

    The full runtime record of each configuration is compared in the disposable
    probes (and every worker), in processes configured for that thread count.
    """
    env = host.environ
    require(host.system == "win32", "The Windows campaign requires Windows")
    require(
        all(env.get(k) is None for k in ISA_CAPS),
        "Unset ONEDNN_MAX_CPU_ISA and DNNL_MAX_CPU_ISA for this campaign",
    )
    available = host.affinity()
    require(
        set(windows.AFFINITY) <= set(available),
        f"Required logical CPUs {list(windows.AFFINITY)} unavailable in {available}",
    )
    immutable = runtime_contract["configurations"][str(windows.REGISTERED_THREADS)][
        "immutable"
    ]
    observed = {
        "hostname": host.hostname(),
        "cpu_topology": contract.selected_topology(host.topology()),
    }
    differences = {
        k: {"expected": immutable[k], "observed": v}
        for k, v in observed.items()
        if v != immutable[k]
    }
    if differences:
        raise contract.RuntimeContractError(
            f"Host differs from the immutable Windows identity: {differences}"
        )
    power = host.power()
    return {
        "available_affinity": available,
        "host": observed,
        "power": power,
        "power_ok": power.get("ac_online") is True
        and contract.power_matches(runtime_contract, power),
    }


def check_roots(root, inputs):
    for name, path in inputs.items():
        require(
            ledger.disjoint(root, path),
            f"Campaign root overlaps a protected input ({name}): {path}",
        )


# ------------------------------------------------------------------ campaign


class Campaign:
    def __init__(self, args, host):
        self.args = args
        self.host = host
        self.root = Path(os.path.abspath(args.root))
        self.inputs = {
            name: Path(os.path.abspath(getattr(args, name)))
            for name in sources.ROOT_NAMES
        }
        check_roots(self.root, self.inputs)
        self.plan = self.plan_sha = None
        self.contract = None
        self.staged = None
        self.lock = None
        self.group_probes = {}

    def load(self):
        path = self.root / "plan.json"
        require(path.exists(), "No published plan")
        self.plan = read(path)
        self.plan_sha = identity(path)["canonical_sha256"]
        self.contract = self.plan["runtime"]
        require(
            self.plan["roots"] == {k: str(v) for k, v in self.inputs.items()}
            and self.plan["output_root"] == str(self.root),
            "Invocation inputs differ from the plan's roots",
        )

    def ensure_preflight(self, report, pre, operator):
        body = {
            "schema_version": matrix.SCHEMA,
            "platform": windows.PLATFORM,
            "reviewed_revision": self.args.reviewed_revision,
            "measurement_source_sha256": benchmark._measurement_source_digest(
                benchmark._REPO
            ),
            "registry_sha256": record_sha256(report),
            "runtime": report["contract"],
            "power": {k: pre["power"].get(k) for k in ("ac_online", "power_policy")},
            "host": pre["host"],
        }
        path = self.root / "preflight.json"
        if path.exists():
            stored = read(path)
            require(
                same_record({k: stored[k] for k in body}, body),
                "Preflight differs from the earlier preflight of this root",
            )
        else:
            publish(path, {**body, "operator": operator, "utc": _utc(self.host.now())})
        self.contract = report["contract"]

    def check_invocation(self, report):
        """Per-invocation identity: sources, revision, source fingerprint, host."""
        git = self.host.git()
        revision = (
            self.plan["reviewed_revision"] if self.plan else self.args.reviewed_revision
        )
        require(
            git.get("commit") == revision and git.get("dirty") is False,
            "Checkout is not the clean reviewed revision",
        )
        require(
            benchmark._measurement_source_digest(benchmark._REPO)
            == (self.plan or read(self.root / "preflight.json"))[
                "measurement_source_sha256"
            ],
            "Measurement source fingerprint differs",
        )
        if self.plan:
            require(
                same_record(report, self.plan["registry"]),
                "Registered sources differ from the plan",
            )
        pre = host_preflight(self.host, self.contract)
        if not pre["power_ok"]:
            raise Stop(
                "AC power is off or the power scheme differs from Balanced; "
                "nothing was charged. Restore mains power and resume."
            )

    # -- pre-launch guard

    def prelaunch(self):
        rows = []
        for _ in range(windows.IDLE["samples"]):
            idle = self.host.idle()
            power = self.host.power()
            row = {
                "utc": ledger.utc_now(),
                "idle_fraction": idle,
                "power": power,
                "satisfied": windows.IDLE["threshold"] <= idle <= 1
                and power.get("ac_online") is True
                and contract.power_matches(self.contract, power),
            }
            rows.append(row)
            if row["satisfied"]:
                return rows
        raise Stop(
            f"Pre-launch idle or power conditions were not met in "
            f"{windows.IDLE['samples']} samples; nothing was charged. Resume later."
        )

    # -- workers

    def command(self, charge, member=None, probe=None):
        command = [
            self.host.python,
            "-m",
            WORKER,
            "--platform",
            windows.PLATFORM,
            "--root",
            str(self.root),
            "--charge",
            str(charge["sequence"]),
            "--cores",
            ",".join(map(str, windows.AFFINITY)),
            "--fitting",
            str(self.inputs["fitting"]),
            "--class-aware",
            str(self.staged),
            "--bundle",
            str(self.inputs["bundle"]),
        ]
        if member is not None:
            command += ["--member", str(member)]
        if probe is not None:
            command += ["--probe", str(probe)]
        return command

    def environment(self, threads):
        env = self.host.worker_environment(threads)
        for key in ISA_CAPS:
            env.pop(key, None)
        return env

    def _launch(self, charge, threads, member=None, probe=None):
        directory = ledger.attempt_dir(self.root, charge)
        log = directory / ("worker.log" if member is None else f"member-{member}.log")
        code = self.host.launch(
            self.command(charge, member, probe),
            log,
            self.lock,
            self.environment(threads),
        )
        if code == 0:
            return None
        name = (
            "diagnostic.json" if member is None else f"member-{member}-diagnostic.json"
        )
        evidence = identity(directory / name) if (directory / name).exists() else None
        category = EXIT_CATEGORIES.get(code, "technical")
        if category == "self_check":  # never produced by a Windows worker
            category = "technical"
        ledger.seal_failure(
            self.root, charge, category, f"worker exit status {code}", evidence
        )
        return category

    # -- probes

    def probe(self, invocation, probe_id, threads, rows, group=None):
        """Charge, launch, validate and seal one disposable oracle probe."""
        try:
            charge = ledger.charge_probe(
                self.root, invocation, self.plan_sha, probe_id, threads, group
            )
        except ledger.CapExceeded as exc:
            raise Incomplete(str(exc)) from exc
        category = self._launch(charge, threads)
        if category is not None:
            if category in ledger.BLOCKING:
                raise Blocked(
                    f"Probe {probe_id} ended with a blocking {category} failure"
                )
            raise Stop(
                f"Probe {probe_id} failed technically; resume in a new invocation"
            )
        path = ledger.attempt_dir(self.root, charge) / "record.json"
        try:
            aggregate.check_probe(read(path), self.contract, charge, self.plan_sha)
        except aggregate.BLOCKING as exc:
            ledger.seal_failure(self.root, charge, exc.category, str(exc))
            raise Blocked(
                f"Probe {probe_id} ended with a blocking {exc.category} failure"
            ) from exc
        except (ValueError, KeyError, OSError, TypeError) as exc:
            ledger.seal_failure(
                self.root, charge, "technical", f"invalid probe record: {exc}"
            )
            raise Stop(
                f"Probe {probe_id} record invalid ({exc}); resume later"
            ) from exc
        pointer = ledger.seal_completion(
            self.root,
            charge,
            {
                "records": {"record.json": identity(path)},
                "prelaunch": [rows],
                "completed_utc": ledger.utc_now(),
            },
        )
        return charge, pointer

    def invocation_probes(self, invocation, rows):
        completions = {}
        for index, threads in enumerate(windows.THREADS):
            series = rows if index == 0 else self.prelaunch()
            _, pointer = self.probe(
                invocation, windows.invocation_probe_id(threads), threads, series
            )
            completions[str(threads)] = pointer
        return completions

    def group_probe(self, invocation, unit):
        group = unit["group"]
        if group not in self.group_probes:
            rows = self.prelaunch()
            charge, _ = self.probe(invocation, group, unit["threads"], rows, group)
            self.group_probes[group] = charge["sequence"]
        return self.group_probes[group]

    # -- invocation

    def start(self, command, operator):
        ledger.scan(self.root, recover=True)
        rows = self.prelaunch()
        self.group_probes = {}
        try:
            invocation = ledger.charge_invocation(
                self.root, command, operator, self.plan_sha, windows.PLATFORM
            )
        except ledger.CapExceeded as exc:
            raise Incomplete(str(exc)) from exc
        probes = self.invocation_probes(invocation, rows)
        reference = self.plan or read(self.root / "preflight.json")
        body = aggregate.manifest(
            self.root,
            invocation,
            self.plan_sha,
            self.contract,
            rows[-1]["power"],
            probes,
            ledger.scan(self.root),
            reference["measurement_source_sha256"],
            _utc(self.host.now()),
        )
        publish(aggregate.manifest_path(self.root, invocation["invocation"]), body)
        return invocation

    # -- units

    def run_unit(self, invocation, uid, phase):
        # One fresh ledger scan per unit decision; it also serves the admission
        # exhaustion check and the probe index (rescanned only after a new probe).
        unit = windows.units()[uid]
        scan = ledger.scan(self.root)
        attempts = scan["units"].get(uid, [])
        state = ledger.unit_state(attempts)
        if state == "completed":
            return "completed"
        if state == "blocked":
            raise Blocked(f"{uid} ended with a blocking failure")
        if unit["kind"] == "admission" and uid in aggregate.admission_exhausted(scan):
            return "exhausted"
        if state == "exhausted":
            raise Incomplete(f"{uid} exhausted its single technical retry")
        if state == "unresolved":
            raise Stop(f"{uid} has an unresolved attempt; rerun to recover it")
        retry_of = attempts[-1]["failure"] if state == "retry" else None
        probe = self.group_probe(invocation, unit) if unit["kind"] == "memory" else None
        probes = aggregate.probe_index(scan)
        if probe is not None and probe not in probes:
            probes = aggregate.probe_index(ledger.scan(self.root))
        observations = [self.prelaunch()]
        try:
            charge = ledger.charge_unit(
                self.root,
                invocation,
                self.plan_sha,
                unit,
                phase,
                retry_of,
                windows.PLATFORM,
            )
        except ledger.CapExceeded as exc:
            raise Incomplete(str(exc)) from exc
        members = range(len(unit["members"])) if unit["kind"] == "timing" else [None]
        for member in members:
            if member:
                try:
                    observations.append(self.prelaunch())
                except Stop as exc:
                    ledger.seal_failure(
                        self.root,
                        charge,
                        "technical",
                        f"pre-launch conditions failed inside a charged block: {exc}",
                    )
                    return "technical"
            category = self._launch(charge, unit["threads"], member, probe)
            if category is not None:
                return category
        directory = ledger.attempt_dir(self.root, charge)
        names = record_names(unit)
        try:
            records = {name: read(directory / name) for name in names}
            aggregate.check_unit(
                records,
                self.plan,
                self.plan_sha,
                charge,
                unit,
                self.root,
                probes,
            )
        except aggregate.BLOCKING as exc:
            ledger.seal_failure(self.root, charge, exc.category, str(exc))
            return exc.category
        except (ValueError, KeyError, OSError, TypeError) as exc:
            ledger.seal_failure(
                self.root, charge, "technical", f"corrupt or invalid record: {exc}"
            )
            return "technical"
        ledger.seal_completion(
            self.root,
            charge,
            {
                "records": {name: identity(directory / name) for name in names},
                "prelaunch": observations,
                "completed_utc": ledger.utc_now(),
            },
        )
        return "completed"

    def run_phase(self, invocation, phase):
        # Completion receipts are immutable: units completed before this call are
        # skipped from one scan instead of one scan each (resume cost).
        scan = ledger.scan(self.root)
        done = {
            uid
            for uid, attempts in scan["units"].items()
            if ledger.unit_state(attempts) == "completed"
        }
        for uid in windows.phase_units(phase):
            if uid in done:
                continue
            while True:
                outcome = self.run_unit(invocation, uid, phase)
                if outcome == "completed":
                    break
                if outcome == "exhausted":
                    # Missing admission evidence after the cap: recorded by the seal.
                    break
                if outcome not in ledger.TECHNICAL:
                    raise Blocked(f"{uid} ended with a blocking {outcome} failure")

    def seal_admission(self):
        path = self.root / "admission.json"
        if path.exists():
            return read(path)
        _, _, scan, _, _, completed = aggregate.collect(self.root)
        body = aggregate.admission_seal_body(self.root, self.plan, scan, completed)
        publish(path, body)
        return body

    # -- L0 branch

    def schema3_evidence(self):
        return schema3_evidence(
            self.host, self.inputs["historical"], self.inputs["historical_inventory"]
        )

    def decide(self, invocation):
        path = self.root / aggregate.DECISION
        if path.exists():
            return read(path)
        _, _, scan, _, _, completed = aggregate.collect(self.root)
        conditions = aggregate.decision_conditions(
            self.plan,
            self.host.repo,
            self.schema3_evidence(),
            scan,
            invocation["invocation"],
        )
        body = aggregate.build_decision(
            self.root, self.plan, self.plan_sha, scan, completed, conditions
        )
        publish(path, body)
        return body


# ------------------------------------------------------------------ commands


def _open(args, host):
    campaign = Campaign(args, host)
    campaign.load()
    return campaign


def _paths(campaign):
    return {k: str(v) for k, v in campaign.inputs.items()}


def _execute(campaign, command, operator, work, guard=None):
    """Lock, verify sources and evidence, start the invocation (charged), run ``work``.

    Everything before ``campaign.start`` is uncharged: source identity, the host
    checks, the full evidence check of every completed unit and probe, the
    journal, admission, the branch decision, authorization, the pilot backup
    receipt and the command's own ``guard``.
    """
    campaign.root.mkdir(parents=True, exist_ok=True)
    with (
        campaign_lock(campaign.root / ledger.LOCK) as lock,
        campaign.host.resolve_sources(_paths(campaign)) as (report, staged, _),
    ):
        campaign.lock, campaign.staged = lock, staged
        if campaign.plan is None:
            pre = host_preflight(campaign.host, report["contract"])
            (campaign.root / "ledger").mkdir(exist_ok=True)
            campaign.ensure_preflight(report, pre, operator)
        campaign.check_invocation(report)
        if campaign.plan is not None:
            evidence = live_evidence(campaign)
            reviewer = (evidence["authorization"] or {}).get("reviewer")
            require(
                reviewer is None or operator.strip().casefold() != reviewer.casefold(),
                "The independent reviewer cannot act as an operator",
            )
        if guard is not None:
            guard(campaign)
        refuse_if_stopped(campaign.root)
        invocation = campaign.start(command, operator)
        return work(campaign, invocation, report)


def live_evidence(campaign):
    """Full verification before any charge; reduced verification never authorizes.

    The branch decision's historical identity, conditions 1, 2, 4 and 5, sentinel
    and schema-3 verify are all rebuilt from the evidence. A decision that
    verifies only with limitations blocks the invocation pending review.
    """
    evidence = aggregate.check_evidence(
        campaign.root,
        repo=campaign.host.repo,
        schema3=campaign.schema3_evidence,
    )
    checked = evidence["decision_verification"]
    if checked is not None and not checked["complete"]:
        raise Blocked(
            "The branch decision verifies only with limitations "
            f"({checked['limitations']}); no invocation is charged"
        )
    return evidence


def refuse_if_stopped(root):
    """A blocked or exhausted campaign charges no further invocation."""
    scan = ledger.scan(root)
    states = {u: ledger.unit_state(a) for u, a in scan["units"].items()}
    units = windows.units()
    blocking = [
        p
        for p in scan.get("probes", [])
        if p["status"] == "failed" and p["category"] in ledger.BLOCKING
    ]
    if "blocked" in states.values() or blocking:
        raise Blocked("A blocking failure awaits review; no invocation is charged")
    if any(
        s == "exhausted" and units[u]["kind"] != "admission" for u, s in states.items()
    ):
        raise Incomplete("A unit exhausted its retry; the campaign is incomplete")


def schema3_evidence(host, historical, inventory):
    """Condition 1 second half: the original schema-3 verify from 04ad82e, offline.

    It replays stored scores and performs no model inference. Missing or corrupt
    historical evidence yields a failed record (a reuse-only failure), never an
    exception. The historical root's plan is read only after it matches its pinned
    SHA-256; the mandatory contract comes independently from the pinned copy.
    """
    historical = Path(historical)
    try:
        plan = history.root_plan(historical)
        roots = history.schema3_roots(plan, historical, inventory)
        return host.schema3_verify(host.repo, roots, host.python)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        return {
            "status": "failed",
            "reason": f"{type(exc).__name__}: {exc}",
            "inference": "none: verify replays stored scores",
        }


def cmd_preflight(args, host):
    """Read-only: metadata-only sources, frozen budget and Windows host checks."""
    windows.check_frozen_budget()
    paths = {k: os.path.abspath(getattr(args, k)) for k in sources.ROOT_NAMES}
    with host.resolve_sources(paths) as (report, _, _):
        sources.check_report(report)
        pre = host_preflight(host, report["contract"])
        result = {
            "registry_sha256": record_sha256(report),
            "sources": sorted(report["sources"]),
            "contract": report["contract"],
            "contract_source": host.contract_source(
                paths["historical"], paths["benchmark_plan_copy"]
            )[1],
            "combined_c2_fp32_agreement": report["combined_c2_fp32_agreement"],
            "host": pre,
            "budget": windows.EXPECTED_WINDOWS_BUDGET,
        }
        if args.import_conditions:
            verify = schema3_evidence(
                host, paths["historical"], paths["historical_inventory"]
            )
            conditions, unavailable = history.evaluate_conditions(
                paths["historical"],
                paths["historical_inventory"],
                report,
                host.repo,
                args.reviewed_revision or host.git().get("commit"),
                verify,
            )
            result["import_conditions"] = {
                "conditions": conditions,
                "unavailable": unavailable,
            }
    return result


def cmd_self_check(args, host):
    campaign = Campaign(args, host)
    if (campaign.root / "plan.json").exists():
        campaign.load()
    _execute(campaign, "self-check", args.operator, lambda *_: None)
    return {"oracle_probes": "passed", "totals": ledger.scan(campaign.root)["totals"]}


def cmd_plan(args, host):
    campaign = Campaign(args, host)
    require(not (campaign.root / "plan.json").exists(), "Plan already published")

    def publish_plan(campaign, invocation, report):
        scan = ledger.scan(campaign.root)
        passed = {
            p["charge"]["threads"]: p
            for p in scan["probes"]
            if p["charge"]["invocation"] == invocation["invocation"]
            and p["charge"]["group"] is None
            and p["status"] == "completed"
        }
        require(
            sorted(passed) == list(windows.THREADS),
            "Plan requires this invocation's two passed oracle probes",
        )
        preflight = read(campaign.root / "preflight.json")
        evidence = campaign.schema3_evidence()
        conditions, unavailable = history.evaluate_conditions(
            campaign.inputs["historical"],
            campaign.inputs["historical_inventory"],
            report,
            campaign.host.repo,
            args.reviewed_revision,
            evidence,
        )
        conditions["3"] = aggregate.condition_three(scan, invocation["invocation"])
        plan = {
            "schema_version": matrix.SCHEMA,
            "platform": windows.PLATFORM,
            "protocol": {
                "path": matrix.PROTOCOL,
                "lf_sha256": matrix.PROTOCOL_SHA256,
                "revision": matrix.PROTOCOL_REVISION,
                "commit": matrix.PROTOCOL_COMMIT,
            },
            "reviewed_revision": args.reviewed_revision,
            "operator": args.operator,
            "created_utc": _utc(host.now()),
            "measurement_source_sha256": preflight["measurement_source_sha256"],
            "preflight": identity(campaign.root / "preflight.json"),
            "pre_plan_probes": {
                str(t): {
                    "charge": passed[t]["charge"]["sequence"],
                    "completion": passed[t]["completion"],
                }
                for t in windows.THREADS
            },
            "published_after_sequence": len(scan["charges"]),
            "registry": report,
            "contract_source": campaign.host.contract_source(
                campaign.inputs["historical"], campaign.inputs["benchmark_plan_copy"]
            )[1],
            "runtime": preflight["runtime"],
            "power": preflight["power"],
            "idle": dict(windows.IDLE),
            "matrix": {
                "order": windows.execution_order(),
                **{p: windows.phase_units(p) for p in windows.PHASES},
            },
            "budget": windows.check_frozen_budget(),
            "memory": {
                "warmup": matrix.MEMORY_WARMUP,
                "observed": matrix.MEMORY_OBSERVED,
                "sampler_interval_s": 0.001,
                "primary_metric": "observation-phase peak working set",
            },
            "import": {
                "root": str(campaign.inputs["historical"]),
                "inventory": str(campaign.inputs["historical_inventory"]),
                "plan_copy": str(campaign.inputs["benchmark_plan_copy"]),
                "revision": history.REVISION,
                "canonical_plan": history.CANONICAL_PLAN,
                "files": history.FILES,
                "file_count": history.FILE_COUNT,
                "total_bytes": history.TOTAL_BYTES,
                "branches": list(windows.BRANCHES),
                "rerun": windows.EXPECTED_WINDOWS_BUDGET["l0_rerun"],
                "rerun_ceilings": windows.activated_budget("rerun")["l0_ceilings"],
                "rerun_order": "after the primary path (the seed-61 memory workers), "
                "hence after the last C2 timing block; historical pair order with "
                "L0-FP32 first in repetitions 1 and 3",
                "sentinel": {
                    "latency": "five-seed mean of seed-level median latency within "
                    "+/-1/20 of the historical mean, per model (24)",
                    "speedup": "five-seed mean C2-DYN-LIN/C2-FP32 latency speedup "
                    "within +/-3/100 of the historical mean (12)",
                    "evaluated": "after all 60 C2 triplet blocks are confirmed",
                },
                "conditions_before_plan": dict(sorted(conditions.items())),
                "unavailable_before_plan": unavailable,
            },
            "roots": {k: str(v) for k, v in campaign.inputs.items()},
            "output_root": str(campaign.root),
        }
        return publish(campaign.root / "plan.json", plan)

    pointer = _execute(campaign, "plan", args.operator, publish_plan)
    return {"plan": pointer}


def _admission_awaits_seal(root):
    if not (root / "plan.json").exists() or (root / "admission.json").exists():
        return False
    scan = ledger.scan(root)
    exhausted = set(aggregate.admission_exhausted(scan))
    return all(
        ledger.unit_state(scan["units"].get(u, [])) == "completed" or u in exhausted
        for u in windows.phase_units("admission")
    )


def _recover_admission(campaign):
    """Publish an interrupted admission seal from the validated replays (uncharged)."""
    with campaign_lock(campaign.root / ledger.LOCK):
        body = aggregate.recover_admission(campaign.root)
        publish(campaign.root / "admission.json", body)
    return body


def _summary(body):
    return {
        k: body[k]
        for k in (
            "status",
            "hard_failures",
            "configuration_specific_failures",
            "missing",
        )
    }


def cmd_admit(args, host):
    campaign = _open(args, host)
    require(not (campaign.root / "admission.json").exists(), "Admission already sealed")
    if _admission_awaits_seal(campaign.root):
        return {"recovered": True, **_summary(_recover_admission(campaign))}

    def work(campaign, invocation, _):
        campaign.run_phase(invocation, "admission")
        return campaign.seal_admission()

    body = _execute(campaign, "admit", args.operator, work)
    return {"recovered": False, **_summary(body)}


def _require_admitted(campaign):
    path = campaign.root / "admission.json"
    require(path.exists(), "Admission is not sealed")
    body = read(path)
    if body["status"] != "complete":
        raise Blocked(f"Admission status is {body['status']}: timing is not permitted")
    return body


def cmd_pilot(args, host):
    campaign = _open(args, host)

    def guard(campaign):
        _require_admitted(campaign)
        require(
            not (campaign.root / "authorization.json").exists(),
            "The pilot has been authorized; use continue",
        )

    _execute(
        campaign, "pilot", args.operator, lambda c, i, _: c.run_phase(i, "pilot"), guard
    )
    return status(campaign.root)


def _pilot_backup(campaign, transfer):
    """Audit the actual pilot copy at its registered location against its receipt."""
    path = campaign.root / "backups" / "pilot.json"
    require(path.exists(), "No verified pilot backup receipt")
    receipt = read(path)
    registered = read(campaign.root / "authorization.json")["backup_parent"]
    require(
        receipt["parent"] == registered,
        "Pilot backup is not at the registered backup location",
    )
    require(
        receipt["transfer_sha256"] == transfer and receipt["verification"]["pilot"],
        "Pilot backup inventory digest differs from the receipt",
    )
    audited = authorization.verify_copy(
        Path(receipt["parent"]) / receipt["destination"], receipt["root_name"], transfer
    )
    require(
        audited["evidence"] == receipt["evidence"],
        "Pilot backup copy differs from its sealed receipt",
    )
    return audited


def cmd_continue(args, host):
    campaign = _open(args, host)

    def guard(campaign):
        _require_admitted(campaign)
        require(
            (campaign.root / "authorization.json").exists(),
            "Continuation requires the independent authorization",
        )
        _pilot_backup(campaign, args.pilot_backup_transfer_sha256)

    def work(campaign, invocation, _):
        campaign.run_phase(invocation, "remaining")
        decision = campaign.decide(invocation)
        if decision["branch"] is None:
            raise Blocked(
                "The sealed L0 branch decision records a fatal platform-runtime "
                "incompatibility"
            )
        if decision["branch"] == "rerun":
            campaign.run_phase(invocation, "l0-rerun")
        return decision

    _execute(campaign, "continue", args.operator, work, guard)
    return status(campaign.root)


# ------------------------------------------------------------------ authorization


def _check_backup_parent(parent, root, plan):
    require(
        ledger.disjoint(parent, root)
        and all(ledger.disjoint(parent, path) for path in plan["roots"].values()),
        "The backup parent overlaps the campaign root or a protected input",
    )


def cmd_authorize(args, host):
    """Independent operational authorization; launches and charges nothing."""
    root = Path(os.path.abspath(args.root))
    parent = Path(os.path.abspath(args.backup_parent))
    require(not (root / "authorization.json").exists(), "Already authorized")
    require(args.attest_no_comparison, "The reviewer attestation is required")
    inputs = authorization.operator_inputs(args.available_hours)
    with campaign_lock(root / ledger.LOCK):
        evidence = aggregate.check_evidence(root)
        _check_backup_parent(parent, root, evidence["plan"])
        require(
            parent.is_dir(), f"The registered backup parent does not exist: {parent}"
        )
        filesystems = {
            name: {
                "path": str(path),
                "device": host.filesystem(path),
                "free_bytes": host.free_disk(path),
            }
            for name, path in (("output", root), ("backup", parent))
        }
        body = authorization.build(
            root,
            evidence["plan_sha256"],
            evidence["scan"],
            evidence["admission"],
            evidence["completed"],
            reviewer=args.reviewer.strip(),
            inputs=inputs,
            filesystems=filesystems,
            backup_parent=str(parent),
            inventory=authorization.root_inventory(root),
            now=host.now(),
        )
        return {
            "authorization": publish(root / "authorization.json", body),
            "capacity": body["capacity"],
        }


# ------------------------------------------------------------------ backups


def schema3_runner(host, root):
    """Rerun the original schema-3 verify for the plan of ``root`` (lazily)."""

    def run():
        plan = read(Path(root) / "plan.json")
        return schema3_evidence(
            host, plan["import"]["root"], plan["import"]["inventory"]
        )

    return run


def verify_backup(location, root_name, transfer, pilot, host=None):
    """Verify a copy backup in place, then re-verify the campaign from the copy.

    With ``host``, the branch decision is fully rebuilt (conditions recomputed
    from the repository and the original schema-3 verify rerun); otherwise the
    result names the verification limitations.
    """
    audited = authorization.verify_copy(location, root_name, transfer)
    copy = Path(audited["copy"])
    return audited, aggregate.verify(
        copy,
        pilot=pilot,
        repo=None if host is None else host.repo,
        schema3=None if host is None else schema3_runner(host, copy),
    )


def cmd_backup(args, host):
    """Copy backup with CSV inventory to the registered parent, verified in place."""
    root = Path(os.path.abspath(args.root))
    parent = Path(os.path.abspath(args.parent))
    kind = args.kind
    receipt = root / "backups" / f"{kind}.json"
    require(not receipt.exists(), f"The {kind} backup already exists")
    with campaign_lock(root / ledger.LOCK):
        evidence = aggregate.check_evidence(root)
        scan = evidence["scan"]
        _check_backup_parent(parent, root, evidence["plan"])
        if kind == "pilot":
            require(evidence["authorization"] is not None, "Authorize first")
            require(
                not any(
                    c.get("phase") in ("remaining", "l0-rerun") for c in scan["charges"]
                ),
                "The pilot backup must precede continuation",
            )
        if evidence["authorization"] is not None:
            require(
                str(parent) == evidence["authorization"]["backup_parent"],
                "Backups go to the registered backup parent of the authorization",
            )
        live = aggregate.verify(
            root,
            pilot=kind == "pilot",
            repo=host.repo,
            schema3=schema3_runner(host, root),
        )
        if kind == "definitive":
            require(
                live["current_aggregate_stored"],
                "Aggregate the final ledger before the definitive backup",
            )
        stamp = host.now().strftime("%Y%m%dT%H%M%SZ")
        made = authorization.copy_backup(root, parent / stamp)
        _, again = verify_backup(
            made["location"],
            made["root_name"],
            made["transfer_sha256"],
            kind == "pilot",
            host,
        )
        require(same_record(again, live), "The backup copy verifies differently")
        body = {
            "schema_version": matrix.SCHEMA,
            "platform": windows.PLATFORM,
            "kind": kind,
            "parent": str(parent),
            "destination": stamp,
            "root_name": made["root_name"],
            "transfer_sha256": made["transfer_sha256"],
            "members": made["members"],
            "bytes": made["bytes"],
            "evidence": made["evidence"],
            "evidence_inventory_sha256": record_sha256(made["evidence"]),
            "verification": {**again, "pilot": kind == "pilot"},
            "ledger_sequence": len(scan["charges"]),
            "utc": _utc(host.now()),
        }
        receipt.parent.mkdir(exist_ok=True)
        publish(receipt, body)
    return {
        "backup": made["location"],
        "inventory": f"{made['root_name']}-sha256.csv",
        "transfer_sha256": made["transfer_sha256"],
        "members": made["members"],
    }


def cmd_verify_backup(args, host):
    audited, verified = verify_backup(
        args.backup,
        args.root_name,
        args.transfer_sha256,
        args.pilot,
        None if args.no_condition_recompute else host,
    )
    return {
        "backup": {k: v for k, v in audited.items() if k != "evidence"},
        "verify": verified,
    }


# ------------------------------------------------------------------ status


def status(root):
    """Read-only progress, totals against ceilings and campaign state."""
    root = Path(root)
    report = {"root": str(root), "platform": windows.PLATFORM, "plan": None}
    if (root / "plan.json").exists():
        report["plan"] = identity(root / "plan.json")
    if not (root / "ledger").exists():
        return report
    scan = ledger.scan(root)
    states = {u: ledger.unit_state(a) for u, a in scan["units"].items()}
    phases = {}
    for phase in windows.PHASES:
        ids = windows.phase_units(phase)
        phases[phase] = {
            "planned": len(ids),
            **{
                s: sum(states.get(u, "pending") == s for u in ids)
                for s in (
                    "completed",
                    "retry",
                    "pending",
                    "unresolved",
                    "blocked",
                    "exhausted",
                )
            },
        }
    admission = (
        read(root / "admission.json")["status"]
        if (root / "admission.json").exists()
        else None
    )
    decision = (
        read(root / aggregate.DECISION)["branch"]
        if (root / aggregate.DECISION).exists()
        else None
    )
    report.update(
        phases=phases,
        totals=scan["totals"],
        ceilings=windows.EXPECTED_WINDOWS_BUDGET["ceilings"],
        probes=[
            (p["charge"]["sequence"], p["charge"]["probe"], p["status"])
            for p in scan["probes"]
        ],
        admission=admission,
        admission_seal_missing=_admission_awaits_seal(root),
        l0_branch=decision,
        authorization=(root / "authorization.json").exists(),
        backups=sorted(p.stem for p in (root / "backups").glob("*.json"))
        if (root / "backups").exists()
        else [],
        blocked=[u for u, s in states.items() if s == "blocked"],
        exhausted=[u for u, s in states.items() if s == "exhausted"],
    )
    return report


def cmd_status(args, host):
    del host
    return status(os.path.abspath(args.root))


def cmd_aggregate(args, host):
    del host
    root = Path(os.path.abspath(args.root))
    with campaign_lock(root / ledger.LOCK):
        ledger.scan(root, recover=True)
        results, pointer = aggregate.aggregate(root)
    return {
        "aggregate": pointer,
        "campaign": results["campaign"],
        "selections": {
            arch: [(p["profile"], p["decision"], p["selected"]) for p in rows]
            for arch, rows in results["selections"].items()
        },
    }


def cmd_verify(args, host):
    root = Path(os.path.abspath(args.root))
    full = not args.no_condition_recompute
    return aggregate.verify(
        root,
        pilot=args.pilot,
        repo=host.repo if full else None,
        schema3=schema3_runner(host, root) if full else None,
    )


# ------------------------------------------------------------------ CLI


COMMANDS = {
    "preflight": cmd_preflight,
    "self-check": cmd_self_check,
    "plan": cmd_plan,
    "admit": cmd_admit,
    "pilot": cmd_pilot,
    "status": cmd_status,
    "authorize": cmd_authorize,
    "backup": cmd_backup,
    "verify-backup": cmd_verify_backup,
    "continue": cmd_continue,
    "aggregate": cmd_aggregate,
    "verify": cmd_verify,
}


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    sub = root.add_subparsers(dest="command", required=True)

    def add(name, *, inputs=False, operator=False):
        p = sub.add_parser(name)
        p.add_argument("--root", default=DEFAULT_ROOT)
        if inputs:
            for key in sources.ROOT_NAMES:
                p.add_argument(
                    f"--{key.replace('_', '-')}",
                    dest=key,
                    default=str(DEFAULT_INPUTS[key]),
                )
        if operator:
            p.add_argument("--operator", required=True)
        return p

    p = add("preflight", inputs=True)
    p.add_argument("--import-conditions", action="store_true")
    p.add_argument("--reviewed-revision")
    for name in ("self-check", "plan"):
        p = add(name, inputs=True, operator=True)
        p.add_argument("--reviewed-revision", required=True)
    add("admit", inputs=True, operator=True)
    add("pilot", inputs=True, operator=True)
    p = add("continue", inputs=True, operator=True)
    p.add_argument("--pilot-backup-transfer-sha256", required=True)
    add("status")
    p = add("authorize")
    p.add_argument("--reviewer", required=True)
    p.add_argument("--available-hours", type=Fraction, required=True)
    p.add_argument("--backup-parent", default=str(DEFAULT_BACKUP_PARENT))
    p.add_argument("--attest-no-comparison", action="store_true")
    p = add("backup")
    p.add_argument("--kind", choices=("pilot", "definitive"), required=True)
    p.add_argument("--parent", default=str(DEFAULT_BACKUP_PARENT))
    p = sub.add_parser("verify-backup")
    p.add_argument("--backup", required=True)
    p.add_argument("--root-name", default=Path(DEFAULT_ROOT).name)
    p.add_argument("--transfer-sha256", required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--no-condition-recompute", action="store_true")
    add("aggregate")
    p = add("verify")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--no-condition-recompute", action="store_true")
    return root


def _json(value):
    if isinstance(value, Fraction):
        return f"{value.numerator}/{value.denominator}"
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def main(argv=None, host=None):
    args = parser().parse_args(argv)
    host = host or Host()
    if not hasattr(args, "reviewed_revision"):
        args.reviewed_revision = None
    try:
        result = COMMANDS[args.command](args, host)
    except (Stop, Blocked, Incomplete, contract.RuntimeContractError) as exc:
        print(json.dumps({"stopped": type(exc).__name__, "reason": str(exc)}))
        return {"stopped": type(exc).__name__, "reason": str(exc)}
    print(json.dumps(result, indent=2, default=_json))
    return result


if __name__ == "__main__":
    sys.exit(1 if "stopped" in main() else 0)
