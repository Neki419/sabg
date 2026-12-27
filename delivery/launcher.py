"""Entry point for the Windows executable and its demo check."""

import argparse
import json
from pathlib import Path
import os
import shutil
import sys
import tempfile
from time import perf_counter
import traceback


MODEL_REVISION = "3650d87eec9ca234fc38dcb654965f777ee89fb2"
SCRIPT = Path(__file__).resolve().parent
ROOT = SCRIPT.parent if SCRIPT.name == "tools" else SCRIPT / "kit"
if getattr(sys, "frozen", False):
    ROOT = Path(sys.executable).parent


def release_config():
    from sabg.gui.app import gui_config

    config = gui_config()
    config.model.revision = MODEL_REVISION
    return config


def verify(device, report):
    """Run a real inference on the requested device and check the GUI and exports."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    result = {"ok": False, "requested_device": device}
    code = 1
    try:
        import torch
        import torchvision
        from PySide6.QtWidgets import QApplication
        from sabg import Analyzer, Review, load_run
        from sabg.gui.app import Window
        from sabg.gui.session import Engine, Session

        torch.set_num_threads(min(4, torch.get_num_threads()))
        config = release_config()
        config.model.device = device
        result.update(
            torch=torch.__version__, torchvision=torchvision.__version__,
            cuda_runtime=torch.version.cuda, cuda_available=torch.cuda.is_available(),
        )
        if torch.version.cuda:
            result["cuda_architectures"] = torch._C._cuda_getArchFlags().split()
            if "sm_60" not in result["cuda_architectures"] and "sm_61" not in result["cuda_architectures"]:
                raise RuntimeError("The distributed PyTorch build lacks Pascal code")
        if device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and CUDA archive.")
            result["gpu"] = torch.cuda.get_device_name()
            result["compute_capability"] = torch.cuda.get_device_capability()
            torch.cuda.reset_peak_memory_stats()

        app = QApplication([])
        app.setStyle("Fusion")
        with tempfile.TemporaryDirectory(prefix="SABG проверка ") as folder:
            root = Path(folder)
            config.output.directory = root / "Результаты"
            config.output.save_overlay = True
            demo = ROOT / "demo"
            sample = root / "Снимки"
            sample.mkdir()
            image_path = sample / "Снимок 01.tif"
            shutil.copyfile(demo / "images/high/field_01.tif", image_path)

            analyzer = Analyzer(config)
            engine = Engine(lambda _: analyzer)
            session = Session(sample, config, engine)
            started = perf_counter()
            measurement = session.check_image(image_path)
            if device == "cuda":
                torch.cuda.synchronize()
                result["peak_cuda_mib"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
            result.update(
                device=measurement.config.model.device, seconds=round(perf_counter() - started, 2),
                cells=measurement.cell_count, mean_drel=measurement.summary["mean_relative_dominance"],
                model_sha256=measurement.model_info["weights_sha256"],
            )
            if result["device"] != device or not measurement.summary["measured_cell_count"]:
                raise RuntimeError("The demo image did not yield measurements on the requested device")
            if not (session.output / "overlays/Снимок 01.tif.png").is_file():
                raise RuntimeError("Failed to export a PNG with a Cyrillic path")

            window = Window(config, engine)
            window.show()
            try:
                window.session = session
                window.work.populate_files(session)
                window.show_work()
                window.work.show_image(measurement.image, measurement, session.review)
                window.controls()
                app.processEvents()
                cell = window.work.current_id
                window.work.toggle.click()
                reloaded = Review(load_run(session.output))
                if reloaded.excluded != {(measurement.image_id, cell)}:
                    raise RuntimeError("Manual review failed to survive reload")
                window.show_report()
                window.report.tabs.setCurrentIndex(5)
                app.processEvents()
                if not window.report.canvas.figure.axes:
                    raise RuntimeError("The report chart failed to render")
                reloaded.export(session.output / "reviewed.xlsx")
                reloaded.toggle(measurement.image_id, cell)
                if reloaded.current.summary != session.run.summary:
                    raise RuntimeError("Restoring a cell did not restore the series summary")
                saved = Session.open(demo / "reference", engine)
                _, reference = saved.read(saved.paths[0])
                if not reference.cell_count:
                    raise RuntimeError("The portable reference run could not be opened")
            finally:
                window.close()
        result["ok"] = True
        code = 0
    except Exception as error:
        result.update(error=str(error), traceback=traceback.format_exc())
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return code


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--verify":
        parser = argparse.ArgumentParser(description="SABG demo and device verification")
        parser.add_argument("--verify", choices=("cpu", "cuda"), required=True)
        parser.add_argument("--report", type=Path, default=Path.home() / "SABG" / "check.json")
        args = parser.parse_args()
        return verify(args.verify, args.report)

    if sys.stdout is None or sys.stderr is None:
        logs = Path.home() / "SABG" / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        stream = (logs / "startup.log").open("a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = stream
        if sys.stderr is None:
            sys.stderr = stream
    try:
        from sabg.gui.app import main as gui_main

        return gui_main(release_config())
    except Exception:
        traceback.print_exc()
        if sys.platform == "win32" and getattr(sys, "frozen", False):
            from ctypes import windll

            path = Path.home() / "SABG" / "logs" / "startup.log"
            windll.user32.MessageBoxW(0, f"Не удалось открыть SABG. Журнал\n{path}", "SABG", 0x10)
        return 1


if __name__ == "__main__":
    sys.exit(main())
