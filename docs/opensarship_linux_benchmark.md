# Linux power verification for the dynamic INT8 benchmark

Run the benchmark on the host with its native sysfs visible. Inspect the power
supply directory, including hidden entries, and read the CPU frequency governors.

```bash
ls -la /sys/class/power_supply
for policy in /sys/devices/system/cpu/cpufreq/policy*; do
    printf '%s\n' "$policy"
    cat "$policy/scaling_governor"
done
```

The normal Linux preflight uses a non-battery supply reporting `online=1` and
records the governor for each exposed CPU frequency policy. On a mains-only
desktop or workstation, first verify that the power-supply directory exists,
is readable and has no entries. Verify separately that the host is connected
to mains and will remain mains-powered throughout the run. Then add
`--confirm-mains-powered` to the benchmark command. Use the same flag when
resuming an attested run. A missing or unreadable directory, supply entries
without verified AC, or unavailable governor readings fail preflight even
when the flag is supplied. Windows uses the system AC status and active power
scheme.

An attested run stores `ac_online: null`,
`ac_unavailable_reason: "empty_linux_power_supply_directory"` and
`operator_confirmed_mains_powered: true` in the `power` object of both
`benchmark-plan.json` and `benchmark.json`. The empty directory and governor
values come from sysfs. The power connection comes from the operator. When AC
is verified automatically, the benchmark uses its observed status and the
attestation fields are absent.

The parent checks the power observations before each worker, after each matched
group and before writing the final summary. These checks sample the host at
those points. The existing idle, affinity, actual thread-count and matched-group
checks apply to attested runs.

## Record compatibility

Schema 2 retains its existing record structure. The two attestation fields are
additions to the `power` object for the new path. Readers should interpret a
null AC observation together with its reason and attestation. Earlier schema-2
evidence keeps its original interpretation and fingerprints. Each worker record
binds to the full plan through `measurement_sha256`, and resume compares the
entire plan, including the attestation and governor readings. The benchmark
and measurement-source fingerprints are still exact resume requirements. An
attempt started before this source change requires its matching runner and
dependencies to resume.

## Files for a transferred fitting snapshot

The 90 registered Strategy A fitting artifacts cover C2 and L0 for seeds 57–61.
Keep their registered campaign and run directory layout and exact bytes. The
seed-57 pilot and benchmark resolve only the two seed-57 runs, with nine files
each. Those files include the selected-checkpoint validation predictions. The
completion manifest, publication provenance, study and registered configurations
come from the Git checkout.

The validation workload also requires the separate `--bundle` with the original
`inventory.json`, the registered manifest at
`historical_archive/data/OpenSARShip/metadata/BCC_GRD_min70_torch/valid_split.txt`,
and its 135 TIFFs and 20 referenced scene XMLs in their original bundle paths.
The benchmark uses `pilot.json` and the four compressed archives from a pilot
with the same runtime and input paths. Keep `C2-DYN-LIN.pt`, `L0-DYN-LIN.pt`,
`L0-DYN-LSTM.pt` and `L0-DYN-BOTH.pt` beside `pilot.json`.
