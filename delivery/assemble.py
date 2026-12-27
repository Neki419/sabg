"""Populate the portable app folder and write a ZIP64 archive."""

import argparse
from importlib.metadata import distributions, version
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent


def copy_uv(wheel, tools):
    with ZipFile(wheel) as archive:
        exe = next(name for name in archive.namelist() if name.endswith("/uv.exe"))
        (tools / "uv.exe").write_bytes(archive.read(exe))
        for name in archive.namelist():
            if ".dist-info/licenses/" in name and not name.endswith("/"):
                destination = tools / "licenses" / "uv" / Path(name).name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(archive.read(name))


def copy_licenses(tools):
    for package in distributions():
        name = package.metadata["Name"]
        for file in package.files or ():
            upper = file.name.upper()
            if ".dist-info" not in file.as_posix() or not upper.startswith(
                ("LICENSE", "COPYING", "NOTICE")
            ):
                continue
            source = package.locate_file(file)
            if source.is_file():
                target = tools / "licenses" / name / file.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)


def stage(args):
    tools = args.distribution / "tools"
    shutil.copytree(
        ROOT / "kit", args.distribution, dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", ".ipynb_checkpoints"),
    )
    if args.variant == "cpu":
        (args.distribution / "Check-GPU.cmd").unlink()
    shutil.copyfile(ROOT / "launcher.py", tools / "launcher.py")
    shutil.copyfile(args.wheel, tools / args.wheel.name)
    copy_uv(args.uv_wheel, tools)
    copy_licenses(tools)
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT.parent, text=True
    ).strip()
    (tools / "runtime-id.txt").write_text(commit[:12] + "\n", encoding="ascii")
    build = (
        f"SABG {version('sabg-analysis')}\n"
        f"Windows x64 / {args.variant}\n"
        f"Python {sys.version.split()[0]}\n"
        f"Commit {commit}\n"
        f"Model revision {args.model_revision}\n\n"
    )
    dependencies = subprocess.check_output([sys.executable, "-m", "pip", "list", "--format=freeze"], text=True)
    (args.distribution / "VERSION.txt").write_text(build + dependencies, encoding="utf-8")


def archive(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", ZIP_DEFLATED, compresslevel=3, allowZip64=True) as zipped:
        for path in sorted(args.distribution.rglob("*")):
            if path.is_file():
                zipped.write(path, Path("SABG") / path.relative_to(args.distribution))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage_args = commands.add_parser("stage")
    stage_args.add_argument("distribution", type=Path)
    stage_args.add_argument("--variant", choices=("cpu", "cuda118"), required=True)
    stage_args.add_argument("--wheel", type=Path, required=True)
    stage_args.add_argument("--uv-wheel", type=Path, required=True)
    stage_args.add_argument("--model-revision", required=True)
    stage_args.set_defaults(run=stage)
    archive_args = commands.add_parser("archive")
    archive_args.add_argument("distribution", type=Path)
    archive_args.add_argument("output", type=Path)
    archive_args.set_defaults(run=archive)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
