"""Check a built wheel and source distribution before they are published.

Usage: python scripts/check_distributions.py DIST_DIR [--source TREE] [--rebuilt DIR]

The checker applies a positive policy: an archive may hold only files that the
policy expects, so an extra file is rejected wherever it sits. Names must be
plain relative paths, entries must be regular files or directories, and
duplicate (or case-colliding) names are rejected. Every member must also be
UTF-8 text without NUL bytes, and Python files must parse, whatever their
extension says.

With --source, which must be the top level of a Git checkout (the check fails if
Git cannot enumerate it; there is no fallback), the package and test files must
be exactly the tracked files of that tree and byte-identical to them. Without it, only the
structural policy applies, which cannot tell a tracked file from an untracked
Python file. A wheel's RECORD must also match its contents.

The checker reads archives with the standard library, never extracts them and
never imports or executes the packaged project. It limits member and total
sizes, but it is a release check for archives that this project builds, not a
sandbox: do not treat a pass as proof that an arbitrary archive is safe.
"""

import argparse
import ast
import base64
import csv
import hashlib
import io
import re
import stat
import subprocess
import sys
import tarfile
import zipfile
from email import message_from_bytes
from pathlib import Path

NAME = "sar_target_classification"
LICENCE_FILES = ("LICENSE", "NOTICE")
ENTRY_POINT = "sar-predict = sar_inference.cli:main"
PACKAGES = ("sar_classification", "sar_inference")
EXTRAS = {"analysis", "dev", "test"}
REQUIRED_DEPENDENCIES = {"torch", "torchvision", "numpy", "imageio", "tifffile"}

# Files the sdist copies from the source tree, and files setuptools generates.
SDIST_COPIED = (
    "CITATION.cff", "LICENSE", "MANIFEST.in", "NOTICE", "README.md", "pyproject.toml",
)  # fmt: skip
SDIST_GENERATED = ("PKG-INFO", "setup.cfg")
EGG_INFO = f"src/{NAME}.egg-info"
EGG_INFO_FILES = (
    "PKG-INFO", "SOURCES.txt", "dependency_links.txt", "entry_points.txt",
    "requires.txt", "top_level.txt",
)  # fmt: skip
WHEEL_DIST_INFO = (
    "METADATA", "RECORD", "WHEEL", "entry_points.txt", "top_level.txt",
    "licenses/LICENSE", "licenses/NOTICE",
)  # fmt: skip
SETUP_CFG_LINES = {"[egg_info]", "tag_build =", "tag_date = 0"}

PACKAGE_FILE = re.compile(rf"(?:{'|'.join(PACKAGES)})/(?:[a-z0-9_]+/)*[a-z0-9_]+\.py")
TEST_FILE = re.compile(r"tests/test[a-z0-9_]*\.py")
SAFE_PATH = re.compile(r"[\w+-][\w.+-]*(/[\w+-][\w.+-]*)*", re.ASCII)
MAX_MEMBER_BYTES = 2_000_000
MAX_TOTAL_BYTES = 40_000_000
MAX_MEMBERS = 2_000


def fail(message):
    print(f"FAIL: {message}")
    raise SystemExit(1)


def require(condition, message):
    if not condition:
        fail(message)


def sample(names, limit=5):
    names = sorted(names)
    more = f" (+{len(names) - limit} more)" if len(names) > limit else ""
    return ", ".join(names[:limit]) + more


class Contents:
    """Regular files and directory entries of one archive."""

    def __init__(self, label):
        self.label = label
        self.files = {}
        self.dirs = set()
        self._seen = set()
        self._total = 0

    def add(self, name, is_dir, size, read):
        path = name.removesuffix("/")
        require(SAFE_PATH.fullmatch(path), f"{self.label}: unsafe path {name!r}")
        key = path.casefold()
        require(key not in self._seen, f"{self.label}: duplicate member {name!r}")
        self._seen.add(key)
        require(len(self._seen) <= MAX_MEMBERS, f"{self.label}: too many members")
        if is_dir:
            self.dirs.add(path)
            return
        require(size <= MAX_MEMBER_BYTES, f"{self.label}: large member {name}")
        self._total += size
        require(self._total <= MAX_TOTAL_BYTES, f"{self.label}: archive too large")
        data = read()
        require(len(data) == size, f"{self.label}: size mismatch for {name}")
        check_text(name, data, self.label)
        self.files[path] = data

    def finish(self):
        """Directory entries may only be ancestors of files that are present."""
        ancestors = set()
        for name in self.files:
            parts = name.split("/")
            ancestors.update("/".join(parts[:i]) for i in range(1, len(parts)))
        extra = self.dirs - ancestors
        require(
            not extra, f"{self.label}: unexpected directory entries {sample(extra)}"
        )
        clash = self.dirs & set(self.files)
        require(not clash, f"{self.label}: file and directory share {sample(clash)}")
        return self


def check_text(name, data, label):
    """Every member of these distributions is source or metadata text."""
    require(b"\0" not in data, f"{label}: binary content in {name}")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        fail(f"{label}: {name} is not UTF-8 text")
    if name.endswith(".py"):
        try:
            ast.parse(text)
        except (SyntaxError, ValueError):
            fail(f"{label}: {name} is not valid Python")


def read_wheel(path):
    contents = Contents(f"wheel {path.name}")
    with zipfile.ZipFile(path) as archive:
        require(archive.testzip() is None, f"corrupt member in {path.name}")
        for info in archive.infolist():
            is_dir = info.filename.endswith("/")
            raw_mode = info.external_attr >> 16
            wanted = stat.S_IFDIR if is_dir else stat.S_IFREG
            require(
                stat.S_IFMT(raw_mode) in (0, wanted),
                f"{contents.label}: non-regular entry {info.filename!r}",
            )
            require(
                not stat.S_IMODE(raw_mode) & 0o7000,
                f"{contents.label}: special permission bits on {info.filename!r}",
            )
            require(not info.flag_bits & 0x1, f"{contents.label}: encrypted entry")
            contents.add(
                info.filename, is_dir, info.file_size, lambda i=info: archive.read(i)
            )
    return contents.finish()


def read_sdist(path):
    contents = Contents(f"sdist {path.name}")
    with tarfile.open(path, "r:gz") as archive:
        for info in archive.getmembers():
            require(
                info.isreg() or info.isdir(),
                f"{contents.label}: non-regular entry {info.name!r}",
            )
            require(
                not info.mode & 0o7000,
                f"{contents.label}: special permission bits on {info.name!r}",
            )
            contents.add(
                info.name,
                info.isdir(),
                info.size,
                lambda i=info: archive.extractfile(i).read(),
            )
    return contents.finish()


def git(source, *arguments):
    """Run Git in the source tree; any failure is a failure of the check."""
    try:
        return subprocess.run(
            ["git", "-C", str(source), *arguments], capture_output=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        fail(f"--source {source} is not a Git checkout that Git can enumerate")


def load_source(source):
    """Return the tracked package and test files and the copied metadata."""
    top = git(source, "rev-parse", "--show-toplevel").decode("utf-8").strip()
    require(
        Path(top).resolve() == source.resolve(),
        f"--source {source} is not the top level of a Git checkout",
    )
    listing = git(source, "ls-files", "-z", "--", "src", "tests").decode("utf-8")
    tracked = [name for name in listing.split("\0") if name]
    require(tracked, "--source lists no tracked files under src/ and tests/")
    method = "git ls-files"
    code = {}
    for name in tracked:
        if name.startswith("src/"):
            require(PACKAGE_FILE.fullmatch(name[4:]), f"source: unexpected {name}")
            code[name] = (source / name).read_bytes()
        elif TEST_FILE.fullmatch(name):
            code[name] = (source / name).read_bytes()
    metadata = {name: (source / name).read_bytes() for name in SDIST_COPIED}
    print(f"OK source policy from {method}: {len(code)} package and test files")
    return {"code": code, "metadata": metadata}


def compare_sets(label, found, expected):
    require(
        found == expected,
        f"{label}: unexpected {sample(found - expected) or '-'}; "
        f"missing {sample(expected - found) or '-'}",
    )


def check_metadata(raw, label):
    metadata = message_from_bytes(raw)
    require(metadata["Name"] == NAME.replace("_", "-"), f"{label}: wrong name")
    require(metadata["Requires-Python"] == ">=3.10", f"{label}: Requires-Python")
    require(metadata["License-Expression"] == "MIT", f"{label}: licence expression")
    require(
        sorted(metadata.get_all("License-File")) == sorted(LICENCE_FILES),
        f"{label}: licence files {metadata.get_all('License-File')}",
    )
    require(set(metadata.get_all("Provides-Extra")) == EXTRAS, f"{label}: extras")
    required = {
        line.split(";")[0].split("[")[0].strip().lower()
        for line in metadata.get_all("Requires-Dist")
        if "extra ==" not in line
    }
    require(required == REQUIRED_DEPENDENCIES, f"{label}: dependencies {required}")
    require(metadata["Description-Content-Type"] == "text/markdown", f"{label}: readme")
    return metadata["Version"]


def check_licences(found, source, label):
    for name, data in found.items():
        require(len(data) > 0, f"{label}: empty {name}")
        if source is not None:
            require(data == source["metadata"][name], f"{label}: {name} differs")


def check_record(files, dist_info):
    """The RECORD must describe exactly the other members, with correct hashes."""
    record = f"{dist_info}/RECORD"
    described = {}
    for row in csv.reader(io.StringIO(files[record].decode())):
        require(len(row) == 3, "wheel: malformed RECORD row")
        require(row[0] not in described, f"wheel: RECORD repeats {row[0]}")
        described[row[0]] = row
    require(described.pop(record, None) is not None, "wheel: RECORD omits itself")
    compare_sets("wheel RECORD", set(described), set(files) - {record})
    for name, (_, digest, size) in described.items():
        data = files[name]
        encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
        require(
            digest == f"sha256={encoded.rstrip(b'=').decode()}"
            and size == str(len(data)),
            f"wheel: RECORD does not match {name}",
        )


def check_wheel(contents, source):
    files = contents.files
    infos = {name.split("/")[0] for name in files if ".dist-info/" in name}
    require(len(infos) == 1, "wheel: expected one dist-info directory")
    dist_info = infos.pop()
    version = dist_info.removeprefix(f"{NAME}-").removesuffix(".dist-info")
    require(dist_info == f"{NAME}-{version}.dist-info", "wheel: dist-info name")
    code = {name for name in files if not name.startswith(f"{dist_info}/")}
    for name in code:
        require(PACKAGE_FILE.fullmatch(name), f"wheel: unexpected member {name}")
    for package in PACKAGES:
        require(f"{package}/__init__.py" in code, f"wheel: {package} missing")
    compare_sets(
        "wheel dist-info",
        set(files) - code,
        {f"{dist_info}/{name}" for name in WHEEL_DIST_INFO},
    )
    if source is not None:
        expected = {
            name[4:]: data
            for name, data in source["code"].items()
            if name.startswith("src/")
        }
        compare_sets("wheel package files", code, set(expected))
        for name in sorted(code):
            require(files[name] == expected[name], f"wheel: {name} differs from source")
    check_record(files, dist_info)
    wheel_info = message_from_bytes(files[f"{dist_info}/WHEEL"])
    require(wheel_info["Root-Is-Purelib"] == "true", "wheel: not pure Python")
    require(wheel_info["Tag"] == "py3-none-any", "wheel: unexpected tag")
    found = check_metadata(files[f"{dist_info}/METADATA"], "wheel")
    require(version == found, "wheel: dist-info and METADATA versions differ")
    entry_points = files[f"{dist_info}/entry_points.txt"].decode()
    require(ENTRY_POINT in entry_points, "wheel: sar-predict entry point")
    licences = {n: files[f"{dist_info}/licenses/{n}"] for n in LICENCE_FILES}
    check_licences(licences, source, "wheel")
    return version


def check_sdist(contents, source):
    roots = {name.split("/")[0] for name in contents.files}
    require(len(roots) == 1, f"sdist: multiple roots {roots}")
    root = roots.pop()
    files = {name[len(root) + 1 :]: data for name, data in contents.files.items()}
    fixed = set(SDIST_COPIED) | set(SDIST_GENERATED)
    fixed |= {f"{EGG_INFO}/{name}" for name in EGG_INFO_FILES}
    compare_sets("sdist fixed files", set(files) & fixed, fixed)
    code = {name for name in files if name not in fixed}
    for name in code:
        in_package = name.startswith("src/") and PACKAGE_FILE.fullmatch(name[4:])
        require(
            in_package or TEST_FILE.fullmatch(name), f"sdist: unexpected member {name}"
        )
    for package in PACKAGES:
        require(f"src/{package}/__init__.py" in code, f"sdist: {package} missing")
    if source is not None:
        compare_sets("sdist package and test files", code, set(source["code"]))
        for name in sorted(code):
            require(files[name] == source["code"][name], f"sdist: {name} differs")
        for name in SDIST_COPIED:
            require(files[name] == source["metadata"][name], f"sdist: {name} differs")
    version = check_metadata(files["PKG-INFO"], "sdist")
    require(root == f"{NAME}-{version}", f"sdist: root {root} for version {version}")
    require(files[f"{EGG_INFO}/PKG-INFO"] == files["PKG-INFO"], "sdist: egg-info")
    entry_points = files[f"{EGG_INFO}/entry_points.txt"].decode()
    require(ENTRY_POINT in entry_points, "sdist: sar-predict entry point")
    listed = set(files[f"{EGG_INFO}/SOURCES.txt"].decode().split())
    require(
        listed <= set(files), f"sdist: SOURCES.txt lists {sample(listed - set(files))}"
    )
    lines = {x.strip() for x in files["setup.cfg"].decode().splitlines() if x.strip()}
    require(lines <= SETUP_CFG_LINES, "sdist: unexpected setup.cfg")
    check_licences({name: files[name] for name in LICENCE_FILES}, source, "sdist")
    return version


def single(directory, pattern):
    matches = sorted(directory.glob(pattern))
    require(len(matches) == 1, f"expected one {pattern} in {directory}: {matches}")
    return matches[0]


def only(directory, *allowed):
    present = {path.name for path in directory.iterdir()}
    expected = {path.name for path in allowed}
    require(
        present == expected,
        f"{directory} must hold exactly {sorted(expected)}, found {sorted(present)}",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path, help="directory with the built files")
    parser.add_argument(
        "--source",
        type=Path,
        help="Git checkout whose tracked files and metadata must match exactly",
    )
    parser.add_argument(
        "--rebuilt",
        type=Path,
        help="directory with a wheel built from the sdist; it is checked too and "
        "its files must equal those of the original wheel",
    )
    args = parser.parse_args(argv)

    wheel = single(args.directory, f"{NAME}-*.whl")
    sdist = single(args.directory, f"{NAME}-*.tar.gz")
    only(args.directory, wheel, sdist)
    source = load_source(args.source) if args.source else None
    wheel_contents = read_wheel(wheel)
    versions = {
        check_wheel(wheel_contents, source),
        check_sdist(read_sdist(sdist), source),
    }
    require(len(versions) == 1, f"version mismatch {versions}")
    version = versions.pop()
    require(wheel.name == f"{NAME}-{version}-py3-none-any.whl", "wheel file name")
    require(sdist.name == f"{NAME}-{version}.tar.gz", "sdist file name")
    if args.rebuilt is not None:
        rebuilt = single(args.rebuilt, f"{NAME}-*.whl")
        only(args.rebuilt, rebuilt)
        rebuilt_contents = read_wheel(rebuilt)
        require(check_wheel(rebuilt_contents, source) == version, "rebuilt version")
        require(
            rebuilt_contents.files == wheel_contents.files,
            "the wheel built from the sdist differs from the wheel built from source",
        )
        print("OK the wheel built from the sdist passes and is identical in content")
    print(f"OK {wheel.name}: {len(wheel_contents.files)} files")
    print(f"OK {sdist.name}")
    print(f"OK version {version}, licence files {', '.join(LICENCE_FILES)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
