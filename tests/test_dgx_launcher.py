"""Verify the launcher with a stub Docker CLI and a synthetic bundle layout."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dgx_run.sh"
IMAGE_ID = "sha256:" + "a" * 64


def test_launcher_has_lf_line_endings():
    assert b"\r" not in SCRIPT.read_bytes()


@pytest.fixture
def launcher(tmp_path):
    bash = shutil.which("bash")
    git = shutil.which("git")
    if os.name == "nt" and git:
        git_bash = Path(git).resolve().parents[1] / "bin" / "bash.exe"
        if git_bash.is_file():
            bash = str(git_bash)
    if bash is None:
        pytest.skip("Bash is unavailable")

    tools = tmp_path / "stub tools"
    tools.mkdir()
    mock = tools / "docker"
    mock.write_bytes(
        b"#!/usr/bin/env bash\n"
        b"if [[ $1 == image && $2 == inspect && $3 == --format && $4 == '{{.Id}}' ]]; then\n"
        b"  [[ $5 == custom:test && ${STUB_IMAGE_MISSING:-0} == 0 ]] || exit 1\n"
        b'  printf "%s\\n" "$STUB_IMAGE_ID"\n'
        b"elif [[ $1 == run ]]; then\n"
        b'  printf "%s\\n" "$@"\n'
        b"  exit 19\n"
        b"else\n"
        b"  exit 99\n"
        b"fi\n"
    )
    mock.chmod(0o755)
    bundle = tmp_path / "bundle with spaces"
    (bundle / "OpenSARShip").mkdir(parents=True)
    (bundle / "historical_archive").mkdir()
    (bundle / "inventory.json").write_text("{}")
    output, cache_home = tmp_path / "output with spaces", tmp_path / "container home"

    env = {
        **os.environ,
        "PATH": str(tools) + os.pathsep + os.environ["PATH"],
        "SAR_DGX_BUNDLE": bundle.name,
        "SAR_DGX_OUTPUT": output.name,
        "SAR_DGX_HOME": cache_home.name,
        "SAR_DGX_IMAGE": "custom:test",
        "STUB_IMAGE_ID": IMAGE_ID,
    }

    def run(*args, **overrides):
        return subprocess.run(
            [bash, "--noprofile", "--norc", SCRIPT.as_posix(), *args],
            cwd=tmp_path,
            check=False,
            env={**env, **overrides},
            capture_output=True,
            text=True,
            timeout=20,
        )

    return run, output, cache_home


@pytest.mark.parametrize("mode", ["cpu", "gpu"])
def test_launcher_preserves_arguments_image_and_exit_code(launcher, mode):
    run, output, cache_home = launcher
    command = ["python", "-m", "example", "argument with spaces", "", "literal*"]
    result = run(mode, *command)
    assert result.returncode == 19, result.stderr
    args = result.stdout.splitlines()
    assert args[0] == "run"
    for option, value in (
        ("--network", "none"),
        ("--pull", "never"),
        ("--entrypoint", ""),
        ("--workdir", "/workspace"),
    ):
        assert args[args.index(option) + 1] == value
    assert "--rm" in args and "OMP_NUM_THREADS=2" in args
    assert f"SAR_DGX_IMAGE_ID={IMAGE_ID}" in args
    assert any("bundle with spaces,dst=/bundle,readonly" in arg for arg in args)
    assert any("output with spaces,dst=/output" in arg for arg in args)
    if mode == "gpu":
        assert args[args.index("--gpus") + 1] == "all"
        assert args[args.index(IMAGE_ID) + 1 :] == [
            "env",
            "-u",
            "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
            *command,
        ]
    else:
        assert "--gpus" not in args and "NVIDIA_VISIBLE_DEVICES=void" in args
        assert args[args.index(IMAGE_ID) + 1 :] == command
    assert output.is_dir() and (cache_home / ".cache/ruff").is_dir()


def test_launcher_missing_inputs_or_image_create_no_directories(launcher, tmp_path):
    run, output, cache_home = launcher
    missing = tmp_path / "missing"
    result = run("cpu", "python", SAR_DGX_BUNDLE=missing.as_posix())
    assert result.returncode == 1 and "input directory is missing" in result.stderr
    assert not missing.exists()
    result = run("gpu", "python", STUB_IMAGE_MISSING="1")
    assert (
        result.returncode == 1
        and "Could not resolve a local Docker image" in result.stderr
    )
    assert not output.exists() and not cache_home.exists()


def test_fitting_snapshot_is_read_only_and_separate(launcher, tmp_path):
    run, output, _ = launcher
    snapshot = tmp_path / "existing fitting trees"
    snapshot.mkdir()
    result = run("gpu", "python", SAR_DGX_FITTING=snapshot.as_posix())
    assert result.returncode == 19
    assert "existing fitting trees,dst=/fitting,readonly" in result.stdout
    result = run("gpu", "python", SAR_DGX_FITTING=output.as_posix())
    assert result.returncode == 1 and "overlaps fitting" in result.stderr


def test_class_aware_historical_mount_and_output(launcher, tmp_path):
    run, _, _ = launcher
    backups = tmp_path / "archives"
    backups.mkdir()
    options = {"SAR_DGX_ORIGINAL_PRUNING": backups.name}
    assert "dedicated" in run("gpu", "python", **options).stderr
    writable = tmp_path / "opensarship-class-aware-pruning"
    result = run("gpu", "python", SAR_DGX_OUTPUT=writable.name, **options)
    assert (
        result.returncode == 19
        and "archives,dst=/original-pruning,readonly" in result.stdout
    )
    result = run(
        "gpu", "python", SAR_DGX_OUTPUT=f"{backups.name}/{writable.name}", **options
    )
    assert result.returncode == 1 and "overlaps historical pruning" in result.stderr


@pytest.mark.parametrize("args", [(), ("gpu",), ("other", "python")])
def test_launcher_usage_errors(launcher, args):
    run, _, _ = launcher
    result = run(*args)
    assert result.returncode == 2 and "Usage:" in result.stderr


def test_class_aware_archive_mount_is_read_only_and_independent(launcher, tmp_path):
    run, output, _ = launcher
    archive = tmp_path / "class aware archives"
    archive.mkdir()
    result = run("gpu", "python", SAR_DGX_CLASS_AWARE_ARCHIVE=archive.as_posix())
    assert result.returncode == 19, result.stderr
    assert "class aware archives,dst=/class-aware-archive,readonly" in result.stdout
    # Unlike the original pruning mount, no output directory name is required.
    assert "/original-pruning" not in result.stdout
    result = run("gpu", "python", SAR_DGX_CLASS_AWARE_ARCHIVE=output.as_posix())
    assert result.returncode == 1 and "class-aware archive" in result.stderr


def test_host_release_and_backup_mounts(launcher, tmp_path):
    run, output, _ = launcher
    release = tmp_path / "dgx-release"
    release.write_text('DGX_OTA_VERSION="7.3.1"\n')
    backups = tmp_path / "efficiency backups"
    result = run(
        "gpu",
        "python",
        SAR_DGX_HOST_RELEASE_FILE=release.as_posix(),
        SAR_DGX_BACKUPS=backups.as_posix(),
    )
    assert result.returncode == 19, result.stderr
    assert "dgx-release,dst=/host-release/dgx-release,readonly" in result.stdout
    assert "efficiency backups,dst=/backups" in result.stdout
    assert "efficiency backups,dst=/backups,readonly" not in result.stdout
    assert backups.is_dir()
    missing = run("gpu", "python", SAR_DGX_HOST_RELEASE_FILE="absent-release")
    assert missing.returncode == 1 and "release file is missing" in missing.stderr
    inside = run("gpu", "python", SAR_DGX_BACKUPS=f"{output.name}/backups")
    assert inside.returncode == 1 and "Backup mount overlaps" in inside.stderr


def test_launcher_without_new_variables_is_unchanged(launcher):
    run, _, _ = launcher
    result = run("gpu", "python")
    for target in ("/class-aware-archive", "/host-release", "/backups"):
        assert target not in result.stdout
