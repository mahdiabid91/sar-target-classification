"""Fresh-process entry for one DGX worker; pins CPU affinity before importing PyTorch.

Only the standard library is imported at module level so that the D12 core set
applies to every thread PyTorch creates. Exit status 0 means a sealed record was
published; 3, 4 and 5 report blocking runtime-contract, self-check and
source-identity failures; anything else is a technical failure. A worker that
cannot pin the selected cores exits 3: ``cpu_affinity`` is a runtime-contract field.
"""

import argparse
import json
import os
import sys
import traceback

# Mirrors efficiency_execution.EXIT_CODES without importing PyTorch.
EXIT_CODES = {"runtime_contract": 3, "self_check": 4, "source_identity": 5}


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--charge", type=int, required=True)
    parser.add_argument("--member", type=int)
    parser.add_argument("--cores", required=True)
    parser.add_argument("--fitting", required=True)
    parser.add_argument("--class-aware", required=True)
    parser.add_argument("--bundle", required=True)
    return parser


def pin(cores_text, setter=None, getter=None):
    """Pin this process to the D12 cores; any failure is a runtime-contract failure."""
    setter = setter or os.sched_setaffinity
    getter = getter or os.sched_getaffinity
    cores = sorted(int(c) for c in cores_text.split(","))
    setter(0, cores)
    if sorted(getter(0)) != cores:
        raise OSError("Worker affinity differs from the D12 selection")
    return cores


def _fail(args, category, exc):
    """Publish a diagnostic beside the attempt (best effort) and exit by category."""
    try:
        from pathlib import Path

        from .combined_ledger import publish, read
        from .efficiency_ledger import attempt_dir, charge_path

        charge = read(charge_path(Path(args.root), args.charge))
        name = "diagnostic.json"
        if args.member is not None:
            name = f"member-{args.member}-{name}"
        publish(
            attempt_dir(Path(args.root), charge) / name,
            {
                "category": category,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": "".join(traceback.format_exception(exc)),
            },
        )
    except Exception:  # noqa: BLE001 - the exit status still reports the class
        print(json.dumps({"category": category}), file=sys.stderr)
    traceback.print_exception(exc)
    sys.exit(EXIT_CODES.get(category, 1))


def main(argv=None, run=None, setter=None, getter=None):
    args = _parser().parse_args(argv)
    try:
        pin(args.cores, setter, getter)
    except Exception as exc:  # noqa: BLE001 - affinity is part of the contract
        _fail(args, "runtime_contract", exc)
    try:
        if run is None:
            from . import efficiency_execution as execution

            run = execution.run
        run(
            args.root,
            args.charge,
            {"fitting": args.fitting, "class_aware": args.class_aware},
            args.bundle,
            args.member,
        )
    except BaseException as exc:  # noqa: BLE001 - every exit is classified
        _fail(args, category(exc), exc)


def category(exc):
    """Typed worker failures carry their class; runtime-contract errors of the
    runtime helpers are blocking even if they escape un-wrapped."""
    if getattr(exc, "category", None):
        return exc.category
    from .efficiency_runtime import RuntimeContractError, SelectionBlocked

    if isinstance(exc, (RuntimeContractError, SelectionBlocked)):
        return "runtime_contract"
    return "technical"


if __name__ == "__main__":
    main()
