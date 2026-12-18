"""DGX schema-4 efficiency campaign: preflight, plan, admission, pilot and continuation.

Command classes (protocol: bounded campaign, pilot gate, retries and resume):

* read-only, never charged: ``preflight``, ``status``, ``verify``, ``verify-backup``;
* bookkeeping under the campaign lock, never charged and launching no worker:
  ``authorize``, ``backup``, ``aggregate``;
* execution-capable, charged before execution: ``self-check``, ``plan``, ``admit``,
  ``pilot`` and ``continue``. Each runs one CUDA timer self-check first.

Every unit is charged before launch and sealed only after all of its records
validate. A technical failure is sealed and retried once, at once, in a fresh sibling
attempt directory; blocking failures stop the campaign pending review. Pre-launch
waits (idle, power and GPU state) are never charged. Rerunning the same command
recovers interrupted attempts and continues where the campaign stopped.
"""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

from .._campaign_artifacts import record_sha256
from .._campaign_lock import campaign_lock, start_trainer
from ..training.corrected_artifacts import require, same_record
from . import dynamic_benchmark as benchmark
from . import efficiency_aggregate as aggregate
from . import efficiency_authorization as authorization
from . import efficiency_ledger as ledger
from . import efficiency_matrix as matrix
from . import efficiency_runtime as runtime
from . import efficiency_sources as sources
from .combined_ledger import identity, publish, read

IDLE_SAMPLES = 10
IDLE_THRESHOLD = 0.90
EXIT_CATEGORIES = {3: "runtime_contract", 4: "self_check", 5: "source_identity"}
WORKER = "sar_classification.compression.efficiency_worker"
DEFAULT_ROOT = "/output/opensarship-efficiency/dgx-001"
DEFAULT_BACKUPS = "/backups"
ATTESTATION = authorization.ATTESTATION


class Stop(RuntimeError):
    """The invocation stops before launching anything further; resume later."""


class Blocked(RuntimeError):
    """A blocking failure: the platform campaign stops pending review."""


class Incomplete(RuntimeError):
    """A frozen cap is exhausted: the campaign ends as incomplete."""


def _utc(now=None):
    return (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def launch_process(command, log, lock):
    with log.open("xb") as out:
        process = start_trainer(command, out, subprocess.STDOUT, lock)
        return process.wait()


def _matmul_precision():
    import torch

    return torch.get_float32_matmul_precision()


def _git():
    from ..training.runtime import _git_info

    return _git_info()


@dataclass
class Host:
    """Every host interaction of the orchestrator; injectable for CPU-only tests.

    The orchestrator never initializes CUDA: its own context would appear as a
    compute process to the GPU-state check.
    """

    idle: object = benchmark._idle_fraction
    power: object = benchmark._power
    gpu_state: object = runtime.gpu_state
    gpu_identity: object = runtime.gpu_identity
    topology: object = runtime.read_topology
    dgx_os: object = runtime.dgx_os_version
    cpu_model: object = runtime.cpu_model
    matmul_precision: object = _matmul_precision
    git: object = _git
    launch: object = launch_process
    free_disk: object = ledger.free_disk
    filesystem: object = ledger.filesystem
    now: object = field(default=lambda: datetime.now(timezone.utc))
    environ: dict = field(default_factory=lambda: os.environ)
    resolve_sources: object = sources.dgx_sources


# ------------------------------------------------------------------ preflight


def host_preflight(host, confirm_mains_powered):
    """Read-only DGX topology, GPU, OS, power and environment checks (no CUDA)."""
    env = host.environ
    require(
        env.get("OMP_NUM_THREADS") == str(matrix.DGX_THREADS)
        and env.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
        and env.get("SAR_DGX_IMAGE_ID") == runtime.REGISTERED_IMAGE,
        "Launcher environment differs from the registered DGX configuration",
    )
    selection = runtime.select_cores(host.topology())
    gpu = host.gpu_identity()
    bound = {
        "gpu_uuid": gpu["uuid"],
        "driver_version": gpu["driver_version"],
        "dgx_os_version": host.dgx_os(),
        "cpu_model": host.cpu_model(),
        "pytorch_cuda_alloc_conf": env.get("PYTORCH_CUDA_ALLOC_CONF"),
        "torch_allow_tf32_cublas_override": env.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"),
        "float32_matmul_precision": host.matmul_precision(),
    }
    runtime.check_bound(bound)
    observed = host.power()
    accepted = benchmark._power_for_plan(observed, confirm_mains_powered)
    return {
        "core_selection": selection,
        "bound": bound,
        "gpu": gpu,
        "power": {"observed": observed, "accepted": accepted},
        "gpu_state": host.gpu_state(),
    }


def contract_record(report, pre):
    expected = runtime.expected_record(
        report["registered_runtime"], pre["bound"], pre["core_selection"]["selected"]
    )
    return {
        "expected": expected,
        "provenance": runtime.PROVENANCE,
        "registered": report["registered_runtime"],
        "bound": pre["bound"],
        "core_selection": pre["core_selection"],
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
            "fitting": Path(os.path.abspath(args.snapshot)),
            "class_aware": Path(os.path.abspath(args.class_aware)),
            "bundle": Path(os.path.abspath(args.bundle)),
        }
        check_roots(self.root, self.inputs)
        self.plan = self.plan_sha = None
        self.contract = self.power = None
        self.staged = None
        self.lock = None

    # -- plan and preflight records

    def load(self):
        path = self.root / "plan.json"
        require(path.exists(), "No published plan")
        self.plan = read(path)
        self.plan_sha = identity(path)["canonical_sha256"]
        self.contract, self.power = self.plan["runtime"], self.plan["power"]
        require(
            self.plan["roots"] == {k: str(v) for k, v in self.inputs.items()}
            and self.plan["output_root"] == str(self.root),
            "Invocation inputs differ from the plan's mounts",
        )

    def ensure_preflight(self, report, pre, operator):
        contract = contract_record(report, pre)
        body = {
            "schema_version": matrix.SCHEMA,
            "reviewed_revision": self.args.reviewed_revision,
            "measurement_source_sha256": benchmark._measurement_source_digest(
                benchmark._REPO
            ),
            "registry_sha256": record_sha256(report),
            "runtime": contract,
            "power": pre["power"],
            "gpu": pre["gpu"],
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
        self.contract, self.power = contract, pre["power"]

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
        pre = host_preflight(self.host, self.args.confirm_mains_powered)
        try:
            runtime.verify_selection(
                self.contract["core_selection"], self.host.topology()
            )
        except runtime.SelectionBlocked as exc:
            raise runtime.RuntimeContractError(str(exc)) from exc
        require(
            pre["bound"] == self.contract["bound"],
            "Newly bound runtime fields differ from the plan",
        )

    # -- pre-launch guard

    def prelaunch(self):
        rows = []
        for _ in range(IDLE_SAMPLES):
            idle = self.host.idle()
            power = self.host.power()
            gpu = self.host.gpu_state()
            ok_power = aggregate.power_matches({"power": self.power}, power)
            row = {
                "utc": ledger.utc_now(),
                "idle_fraction": idle,
                "power": power,
                "gpu_state": gpu,
                "satisfied": IDLE_THRESHOLD <= idle <= 1
                and ok_power
                and not gpu["wait"],
            }
            rows.append(row)
            if row["satisfied"]:
                return rows
        raise Stop(
            f"Pre-launch idle, power or GPU-state conditions were not met in "
            f"{IDLE_SAMPLES} samples; nothing was charged. Resume later."
        )

    # -- workers

    def command(self, charge, member=None):
        cores = self.contract["core_selection"]["selected"]
        command = [
            sys.executable,
            "-m",
            WORKER,
            "--root",
            str(self.root),
            "--charge",
            str(charge["sequence"]),
            "--cores",
            ",".join(map(str, cores)),
            "--fitting",
            str(self.inputs["fitting"]),
            "--class-aware",
            str(self.staged),
            "--bundle",
            str(self.inputs["bundle"]),
        ]
        if member is not None:
            command += ["--member", str(member)]
        return command

    def _launch(self, charge, member=None):
        directory = ledger.attempt_dir(self.root, charge)
        log = directory / ("worker.log" if member is None else f"member-{member}.log")
        code = self.host.launch(self.command(charge, member), log, self.lock)
        if code == 0:
            return None
        name = (
            "diagnostic.json" if member is None else f"member-{member}-diagnostic.json"
        )
        evidence = identity(directory / name) if (directory / name).exists() else None
        category = EXIT_CATEGORIES.get(code, "technical")
        ledger.seal_failure(
            self.root, charge, category, f"worker exit status {code}", evidence
        )
        return category

    # -- invocation

    def start(self, command, operator):
        ledger.scan(self.root, recover=True)
        rows = self.prelaunch()
        try:
            invocation = ledger.charge_invocation(
                self.root, command, operator, self.plan_sha
            )
            check = self.self_check(invocation, rows)
        except ledger.CapExceeded as exc:
            raise Incomplete(str(exc)) from exc
        self.publish_manifest(invocation, check, rows[-1]["power"])
        return invocation

    def publish_manifest(self, invocation, self_check, power):
        """Resume manifest: identities and the completed units this run reuses."""
        reference = self.plan or read(self.root / "preflight.json")
        body = aggregate.manifest(
            self.root,
            invocation,
            self.plan_sha,
            self.contract,
            power,
            self_check,
            ledger.scan(self.root),
            reference["measurement_source_sha256"],
            _utc(self.host.now()),
        )
        publish(aggregate.manifest_path(self.root, invocation["invocation"]), body)

    def self_check(self, invocation, rows):
        charge = ledger.charge_self_check(self.root, invocation, self.plan_sha)
        category = self._launch(charge)
        if category is None:
            path = ledger.attempt_dir(self.root, charge) / "record.json"
            try:
                passed = aggregate.check_self_check(read(path), self.contract)
            except aggregate.BLOCKING_EVIDENCE as exc:
                ledger.seal_failure(self.root, charge, exc.category, str(exc))
                raise Blocked(
                    f"CUDA self-check ended with a blocking {exc.category} failure"
                ) from exc
            except (ValueError, KeyError, OSError, TypeError) as exc:
                ledger.seal_failure(
                    self.root, charge, "technical", f"invalid self-check record: {exc}"
                )
                raise Stop(
                    f"CUDA self-check record invalid ({exc}); resume later"
                ) from exc
            if not passed:
                ledger.seal_failure(
                    self.root, charge, "self_check", "requirement failed"
                )
                raise Blocked("CUDA timer self-check failed: timing is blocked")
            return ledger.seal_completion(
                self.root,
                charge,
                {
                    "records": {"record.json": identity(path)},
                    "prelaunch": [rows],
                    "completed_utc": ledger.utc_now(),
                },
            )
        if category in ledger.BLOCKING:
            raise Blocked(f"CUDA self-check ended with a blocking {category} failure")
        raise Stop("CUDA self-check failed technically; resume in a new invocation")

    def run_unit(self, invocation, uid, phase):
        unit = matrix.dgx_units()[uid]
        attempts = ledger.scan(self.root)["units"].get(uid, [])
        state = ledger.unit_state(attempts)
        if state == "completed":
            return "completed"
        if state == "blocked":
            raise Blocked(f"{uid} ended with a blocking failure")
        if state == "exhausted":
            raise Incomplete(f"{uid} exhausted its single technical retry")
        if state == "unresolved":
            raise Stop(f"{uid} has an unresolved attempt; rerun to recover it")
        retry_of = attempts[-1]["failure"] if state == "retry" else None
        observations = [self.prelaunch()]
        try:
            charge = ledger.charge_unit(
                self.root, invocation, self.plan_sha, unit, phase, retry_of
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
            category = self._launch(charge, member)
            if category is not None:
                return category
        directory = ledger.attempt_dir(self.root, charge)
        names = aggregate.record_names(unit)
        try:
            records = {name: read(directory / name) for name in names}
            admission = (
                read(self.root / "admission.json")
                if (self.root / "admission.json").exists()
                else None
            )
            aggregate.check_unit(
                records, self.plan, self.plan_sha, charge, unit, admission
            )
        except aggregate.BLOCKING_EVIDENCE as exc:
            # A contract or identity difference in a record is never retried.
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
        for uid in matrix.phase_units(phase):
            while True:
                outcome = self.run_unit(invocation, uid, phase)
                if outcome == "completed":
                    break
                if outcome not in ledger.TECHNICAL:
                    raise Blocked(f"{uid} ended with a blocking {outcome} failure")

    def seal_admission(self):
        path = self.root / "admission.json"
        if path.exists():
            return read(path)
        _, _, scan, _, completed = aggregate.collect(self.root)
        body = aggregate.admission_seal_body(self.root, self.plan, scan, completed)
        publish(path, body)
        return body


# ------------------------------------------------------------------ commands


def _open(args, host):
    campaign = Campaign(args, host)
    campaign.load()
    return campaign


def _execute(campaign, command, operator, work, guard=None):
    """Lock, verify sources and evidence, start the invocation (charged), run ``work``.

    Everything before ``campaign.start`` is uncharged: source identity, the
    per-invocation runtime checks, the full evidence check of every completed
    unit, the journal, admission, authorization and pilot backup receipt, and the
    command's own ``guard``.
    """
    campaign.root.mkdir(parents=True, exist_ok=True)
    with (
        campaign_lock(campaign.root / ledger.LOCK) as lock,
        campaign.host.resolve_sources(
            campaign.inputs["fitting"],
            campaign.inputs["class_aware"],
            campaign.inputs["bundle"],
        ) as (report, staged, _),
    ):
        campaign.lock, campaign.staged = lock, staged
        if campaign.plan is None:
            pre = host_preflight(campaign.host, campaign.args.confirm_mains_powered)
            (campaign.root / "ledger").mkdir(exist_ok=True)
            campaign.ensure_preflight(report, pre, operator)
        campaign.check_invocation(report)
        if campaign.plan is not None:
            evidence = aggregate.check_evidence(campaign.root)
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


def refuse_if_stopped(root):
    """A blocked or exhausted campaign charges no further invocation."""
    scan = ledger.scan(root)
    states = [ledger.unit_state(a) for a in scan["units"].values()]
    blocking = [
        c
        for c in scan["self_checks"]
        if c["status"] == "failed" and c["category"] in ledger.BLOCKING
    ]
    if "blocked" in states or blocking:
        raise Blocked("A blocking failure awaits review; no invocation is charged")
    if "exhausted" in states:
        raise Incomplete("A unit exhausted its retry; the campaign is incomplete")


def cmd_preflight(args, host):
    """Read-only: metadata-only sources, frozen budget and DGX host checks."""
    matrix.check_frozen_budget()
    with host.resolve_sources(
        os.path.abspath(args.snapshot),
        os.path.abspath(args.class_aware),
        os.path.abspath(args.bundle),
    ) as (report, _, _):
        pre = host_preflight(host, args.confirm_mains_powered)
        contract = contract_record(report, pre)
    return {
        "registry_sha256": record_sha256(report),
        "sources": sorted(report["sources"]),
        "registered_runtime": report["registered_runtime"],
        "expected_runtime": contract["expected"],
        "core_selection": {k: pre["core_selection"][k] for k in ("selected", "rule")},
        "gpu": pre["gpu"],
        "gpu_state": pre["gpu_state"],
        "power": pre["power"],
        "budget": matrix.EXPECTED_DGX_BUDGET,
    }


def cmd_self_check(args, host):
    campaign = Campaign(args, host)
    if (campaign.root / "plan.json").exists():
        campaign.load()
    _execute(campaign, "self-check", args.operator, lambda *_: None)
    return {"self_check": "passed", "totals": ledger.scan(campaign.root)["totals"]}


def cmd_plan(args, host):
    campaign = Campaign(args, host)
    require(not (campaign.root / "plan.json").exists(), "Plan already published")

    def publish_plan(campaign, invocation, report):
        scan = ledger.scan(campaign.root)
        passed = [
            c
            for c in scan["self_checks"]
            if c["charge"]["invocation"] == invocation["invocation"]
            and c["status"] == "completed"
        ]
        require(len(passed) == 1, "Plan requires this invocation's passed self-check")
        preflight = read(campaign.root / "preflight.json")
        plan = {
            "schema_version": matrix.SCHEMA,
            "platform": matrix.DGX_PLATFORM,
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
            "pre_plan_self_check": {
                "charge": passed[0]["charge"]["sequence"],
                "completion": passed[0]["completion"],
            },
            "published_after_sequence": len(scan["charges"]),
            "registry": report,
            "runtime": preflight["runtime"],
            "power": preflight["power"],
            "idle": {
                "threshold": IDLE_THRESHOLD,
                "samples": IDLE_SAMPLES,
                "sample_seconds": 2,
            },
            "matrix": {
                "order": matrix.dgx_execution_order(),
                "admission": matrix.phase_units("admission"),
                "pilot": matrix.phase_units("pilot"),
                "remaining": matrix.phase_units("remaining"),
            },
            "budget": matrix.check_frozen_budget(),
            "self_check": matrix.SELF_CHECK,
            "memory": {
                "warmup": matrix.MEMORY_WARMUP,
                "observed": matrix.MEMORY_OBSERVED,
                "sampler_interval_s": 0.001,
            },
            "roots": {k: str(v) for k, v in campaign.inputs.items()},
            "output_root": str(campaign.root),
        }
        return publish(campaign.root / "plan.json", plan)

    pointer = _execute(campaign, "plan", args.operator, publish_plan)
    return {"plan": pointer}


def _admission_awaits_seal(root):
    """Read-only: every admission replay completed but no seal was published."""
    if not (root / "plan.json").exists() or (root / "admission.json").exists():
        return False
    units = ledger.scan(root)["units"]
    return all(
        ledger.unit_state(units.get(u, [])) == "completed"
        for u in matrix.phase_units("admission")
    )


def _recover_admission(campaign):
    """Publish an interrupted admission seal from the validated replays.

    Bookkeeping only: under the campaign lock, no pre-launch check, invocation,
    self-check or worker launch and no charge of any kind.
    """
    with campaign_lock(campaign.root / ledger.LOCK):
        body = aggregate.recover_admission(campaign.root)
        publish(campaign.root / "admission.json", body)
    return body


def cmd_admit(args, host):
    campaign = _open(args, host)
    require(not (campaign.root / "admission.json").exists(), "Admission already sealed")
    if _admission_awaits_seal(campaign.root):
        body = _recover_admission(campaign)
        return {
            "recovered": True,
            **{k: body[k] for k in ("status", "hard_failures", "profiles")},
        }

    def work(campaign, invocation, _):
        campaign.run_phase(invocation, "admission")
        return campaign.seal_admission()

    body = _execute(campaign, "admit", args.operator, work)
    return {
        "recovered": False,
        **{k: body[k] for k in ("status", "hard_failures", "profiles")},
    }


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
        campaign,
        "pilot",
        args.operator,
        lambda c, i, _: c.run_phase(i, "pilot"),
        guard,
    )
    return status(campaign.root)


def _pilot_backup(campaign, transfer):
    """Audit the actual pilot backup at its registered location against its receipt.

    Runs under the campaign lock after ``check_evidence`` (which binds the receipt
    to the authorization and checks the live pilot evidence) and before anything
    is charged. A missing, incomplete or corrupt backup refuses continuation.
    """
    receipt_path = campaign.root / "backups" / "pilot.json"
    require(receipt_path.exists(), "No verified pilot backup receipt")
    receipt = read(receipt_path)
    registered = read(campaign.root / "authorization.json")["backup_parent"]
    require(
        receipt["parent"] == registered,
        "Pilot backup is not at the registered backup location",
    )
    require(
        receipt["transfer_sha256"] == transfer and receipt["verification"]["pilot"],
        "Pilot backup transfer digest differs from the receipt",
    )
    return ledger.audit_backup(
        Path(receipt["parent"]) / receipt["destination"], receipt, transfer
    )


def cmd_continue(args, host):
    campaign = _open(args, host)

    def guard(campaign):
        _require_admitted(campaign)
        require(
            (campaign.root / "authorization.json").exists(),
            "Continuation requires the independent authorization",
        )
        _pilot_backup(campaign, args.pilot_backup_transfer_sha256)

    _execute(
        campaign,
        "continue",
        args.operator,
        lambda c, i, _: c.run_phase(i, "remaining"),
        guard,
    )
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
    inputs = authorization.operator_inputs(
        args.available_hours, args.access_expiry_utc, args.backup_transfer_hours
    )
    with campaign_lock(root / ledger.LOCK):
        evidence = aggregate.check_evidence(root)
        _check_backup_parent(parent, root, evidence["plan"])
        require(
            parent.is_dir(),
            f"The registered backup parent does not exist: {parent}",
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


def _root_name(files):
    names = {name.split("/", 1)[0] for name in files}
    require(len(names) == 1, "Backup must contain exactly one campaign root")
    return next(iter(names))


def verify_backup(backup, transfer, scratch, pilot):
    from .class_aware_history import inventory

    backup = Path(backup)
    name = _root_name(inventory(backup / "FILES.sha256"))
    extracted = ledger.extract_backup(backup, scratch, transfer, name)
    return aggregate.verify(extracted, pilot=pilot)


def cmd_backup(args, host):
    """Backup to the registered parent, then extract independently under it."""
    from .class_aware_history import inventory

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
                not any(c.get("phase") == "remaining" for c in scan["charges"]),
                "The pilot backup must precede continuation",
            )
        if evidence["authorization"] is not None:
            require(
                str(parent) == evidence["authorization"]["backup_parent"],
                "Backups go to the registered backup parent of the authorization",
            )
        live = aggregate.verify(root, pilot=kind == "pilot")
        if kind == "definitive":
            require(
                live["current_aggregate_stored"],
                "Aggregate the final ledger before the definitive backup",
            )
        stamp = host.now().strftime("%Y%m%dT%H%M%SZ")
        made = ledger.make_backup(root, parent / stamp)
        # The independent extraction uses scratch space under the backup parent,
        # as the authorized capacity projection assumes.
        with TemporaryDirectory(dir=parent, prefix=".verify-") as scratch:
            again = verify_backup(
                made["destination"], made["transfer_sha256"], scratch, kind == "pilot"
            )
        require(same_record(again, live), "Independent extraction verifies differently")
        body = {
            "schema_version": matrix.SCHEMA,
            "kind": kind,
            **{k: v for k, v in made.items() if k != "destination"},
            "parent": str(parent),
            "destination": Path(made["destination"]).name,
            "evidence": inventory(Path(made["destination"]) / "FILES.sha256"),
            "verification": {**again, "pilot": kind == "pilot"},
            "ledger_sequence": len(scan["charges"]),
            "utc": _utc(host.now()),
        }
        receipt.parent.mkdir(exist_ok=True)
        publish(receipt, body)
    return {
        "backup": made["destination"],
        "transfer_sha256": made["transfer_sha256"],
        "members": made["members"],
    }


def cmd_verify_backup(args, host):
    del host
    with TemporaryDirectory(dir=args.scratch) as scratch:
        return verify_backup(args.backup, args.transfer_sha256, scratch, args.pilot)


# ------------------------------------------------------------------ status


def status(root):
    """Read-only progress, totals against ceilings and campaign state."""
    root = Path(root)
    report = {"root": str(root), "plan": None}
    if (root / "plan.json").exists():
        report["plan"] = identity(root / "plan.json")
    if not (root / "ledger").exists():
        return report
    scan = ledger.scan(root)
    states = {u: ledger.unit_state(a) for u, a in scan["units"].items()}
    phases = {}
    for phase in ("admission", "pilot", "remaining"):
        ids = matrix.phase_units(phase)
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
    report.update(
        phases=phases,
        totals=scan["totals"],
        ceilings=matrix.EXPECTED_DGX_BUDGET["ceilings"],
        self_checks=[
            (c["charge"]["sequence"], c["status"]) for c in scan["self_checks"]
        ],
        admission=admission,
        # Read-only hint: an interrupted seal is recovered by rerunning admit.
        admission_seal_missing=admission is None
        and all(states.get(u) == "completed" for u in matrix.phase_units("admission")),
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
    del host
    return aggregate.verify(Path(os.path.abspath(args.root)), pilot=args.pilot)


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
            p.add_argument("--snapshot", default="/fitting")
            p.add_argument("--class-aware", default="/class-aware-archive")
            p.add_argument("--bundle", default="/bundle")
            p.add_argument("--confirm-mains-powered", action="store_true")
        if operator:
            p.add_argument("--operator", required=True)
        return p

    add("preflight", inputs=True)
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
    p.add_argument("--access-expiry-utc", required=True)
    p.add_argument("--backup-transfer-hours", type=Fraction, required=True)
    p.add_argument("--backup-parent", default=DEFAULT_BACKUPS)
    p.add_argument("--attest-no-comparison", action="store_true")
    p = add("backup")
    p.add_argument("--kind", choices=("pilot", "definitive"), required=True)
    p.add_argument("--parent", default=DEFAULT_BACKUPS)
    p = sub.add_parser("verify-backup")
    p.add_argument("--backup", required=True)
    p.add_argument("--transfer-sha256", required=True)
    p.add_argument("--scratch", default=None)
    p.add_argument("--pilot", action="store_true")
    add("aggregate")
    p = add("verify")
    p.add_argument("--pilot", action="store_true")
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
    if args.command in ("plan", "self-check", "admit", "pilot", "continue"):
        for name in ("snapshot", "class_aware", "bundle"):
            setattr(args, name, os.path.abspath(getattr(args, name)))
    if not hasattr(args, "reviewed_revision"):
        args.reviewed_revision = None
    try:
        result = COMMANDS[args.command](args, host)
    except (
        Stop,
        Blocked,
        Incomplete,
        runtime.RuntimeContractError,
        runtime.SelectionBlocked,
    ) as exc:
        print(json.dumps({"stopped": type(exc).__name__, "reason": str(exc)}))
        return {"stopped": type(exc).__name__, "reason": str(exc)}
    print(json.dumps(result, indent=2, default=_json))
    return result


if __name__ == "__main__":
    sys.exit(1 if "stopped" in main() else 0)
