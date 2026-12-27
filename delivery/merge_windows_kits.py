"""Combine the prebuilt Windows distributions without extracting their DLLs."""

import argparse
from pathlib import Path, PurePosixPath
import shutil
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


START = """SABG для Windows x64

1. Распакуйте этот ZIP в папку, доступную для записи.
2. Для NVIDIA GeForce GTX 1060 6 ГБ откройте CUDA11.8\\SABG.exe.
   Для расчёта на процессоре откройте CPU\\SABG.exe.
3. Откройте START.pdf и попробуйте учебную серию из папки demo\\images
   внутри выбранной версии. Первый анализ скачивает веса модели, около 168 МиБ.
   Готовый анализ demo\\reference доступен сразу через «Открыть анализ».

GUIDE.pdf описывает метрики и экспорт. В каждой версии есть ноутбуки,
Open-notebooks.cmd для запуска JupyterLab и учебный профиль YAML.
Для первой установки окружения ноутбуков нужен интернет.
В CUDA-версии Check-GPU.cmd проверит запуск анализа на видеокарте.
"""

REQUIRED = {
    "SABG.exe", "START.pdf", "GUIDE.pdf", "Open-notebooks.cmd",
    "_internal/python312.dll", "demo/reference/results.jsonl",
    "demo/images/high/field_01.tif",
    "notebooks/01-cell-and-background.ipynb", "notebooks/02-series-and-review.ipynb",
    "notebooks/03-threshold-sensitivity.ipynb", "tools/uv.exe", "VERSION.txt",
}


def add_kit(destination, source, variant):
    with ZipFile(source) as bundle:
        names = {path.removeprefix("SABG/") for path in bundle.namelist() if path.startswith("SABG/")}
        needed = REQUIRED | ({"Check-GPU.cmd"} if variant == "CUDA11.8" else set())
        if missing := needed - names:
            raise ValueError(f"{variant}: missing {', '.join(sorted(missing))}")
        for item in bundle.infolist():
            if item.is_dir():
                continue
            path = PurePosixPath(item.filename)
            if path.parts[0] != "SABG" or ".." in path.parts or "\\" in item.filename:
                raise ValueError(f"Unexpected path in {source.name}: {item.filename}")
            entry = ZipInfo(
                PurePosixPath("SABG-Windows", variant, *path.parts[1:]).as_posix(), item.date_time
            )
            entry.file_size = item.file_size
            entry.compress_type = ZIP_DEFLATED
            entry._compresslevel = 3
            with bundle.open(item) as stream, destination.open(entry, "w") as out:
                shutil.copyfileobj(stream, out, length=4 * 1024**2)
        if variant == "CPU":
            for name in ("START.pdf", "GUIDE.pdf"):
                destination.writestr(f"SABG-Windows/{name}", bundle.read(f"SABG/{name}"))


def merge(cpu, cuda, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(".zip.tmp")
    with ZipFile(partial, "w", ZIP_DEFLATED, compresslevel=3, allowZip64=True) as kit:
        kit.writestr("SABG-Windows/START-HERE.txt", START.encode("utf-8-sig"))
        add_kit(kit, cpu, "CPU")
        add_kit(kit, cuda, "CUDA11.8")
    with ZipFile(partial) as kit:
        if broken := kit.testzip():
            raise ValueError(f"ZIP CRC check failed for {broken}")
        print(f"Verified {len(kit.namelist())} files")
    partial.replace(output)
    print(f"{output.name}: {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cpu", type=Path)
    parser.add_argument("cuda", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    merge(args.cpu, args.cuda, args.output)
