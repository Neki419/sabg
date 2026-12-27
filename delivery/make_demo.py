"""Generate fictional microscopy TIFFs for the examples and installation test."""

import argparse
from pathlib import Path

import cv2
import numpy as np


CELLS = (
    (180, 130, 116, 22, -24),
    (465, 115, 100, 25, 59),
    (754, 162, 124, 26, 13),
    (250, 336, 135, 32, 22),
    (665, 357, 151, 28, -32),
    (180, 505, 87, 24, 8),
    (502, 528, 134, 30, -15),
    (778, 526, 93, 26, 49),
)
HEIGHT, WIDTH = 640, 960


def simulated_field(seed, stain):
    rng = np.random.default_rng(seed)
    xx, yy = np.meshgrid(np.arange(WIDTH, dtype=np.float32), np.arange(HEIGHT, dtype=np.float32))
    light = 159 - 17 * ((xx - WIDTH / 2) / WIDTH)**2 - 25 * ((yy - HEIGHT / 2) / HEIGHT)**2
    fine = rng.normal(0, 0.8, (HEIGHT, WIDTH)).astype(np.float32)
    haze = cv2.GaussianBlur(rng.normal(0, 1, (HEIGHT, WIDTH)).astype(np.float32), (0, 0), 6)
    gray = light + fine + haze * 15
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    for cx, cy, length, width, angle in CELLS:
        cx += rng.integers(-20, 20)
        cy += rng.integers(-20, 20)
        angle = np.deg2rad(angle + rng.uniform(-12, 12))
        dx, dy = xx - cx, yy - cy
        u = np.cos(angle) * dx + np.sin(angle) * dy
        v = -np.sin(angle) * dx + np.cos(angle) * dy
        # A tapered body with asymmetry in the width and a phase-contrast rim.
        taper = np.maximum(0.0, 1 - np.abs(u / length))
        edge = width * taper**0.74 * (1 + 0.18 * np.sin(u / 23))
        distance = edge - np.abs(v + 4 * np.sin(u / 31))
        body = (distance > 0) & (np.abs(u) < length)
        blur = cv2.GaussianBlur(body.astype(np.float32), (0, 0), 1.1)
        rim = cv2.Laplacian(cv2.GaussianBlur(blur, (0, 0), 1.0), cv2.CV_32F)
        nucleus = np.exp(-0.5 * ((u / 28)**2 + (v / 12)**2))
        texture = (1.7 * np.sin(v * 1.45 + 0.020 * u) + 1.5 * np.sin(u / 7)) * blur
        delta = -8 * blur - 65 * rim - 12 * nucleus + texture
        rgb += delta[:, :, None]
        for _ in range(10):
            sx, sy = rng.normal(0, 27), rng.normal(0, 7)
            w = rng.uniform(2, 10)
            intensity = stain * rng.uniform(0.07, 0.30)
            patch = np.exp(-((u - sx)**2 + (v - sy)**2) / (2 * w**2)) * blur * intensity
            rgb += patch[:, :, None] * np.array([-180, 12, 35], dtype=np.float32)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def write_images(directory):
    for group, stain, offset in (("low", 0.5, 101), ("high", 1.4, 201)):
        location = directory / group
        location.mkdir(parents=True, exist_ok=True)
        for i in range(2):
            image = cv2.cvtColor(simulated_field(offset + i, stain), cv2.COLOR_RGB2BGR)
            ok, data = cv2.imencode(".tif", image)
            if not ok:
                raise RuntimeError("Could not encode demo TIFF")
            (location / f"field_{i + 1:02}.tif").write_bytes(data.tobytes())


def write_demo(directory):
    """Run the shipped model and write reference artifacts with portable paths."""
    from launcher import release_config
    from sabg import Analyzer, Review
    from sabg.batch import file_sha256, image_task
    from sabg.export import append_record, prepare_output, write_reports

    images = directory / "images"
    reference = directory / "reference"
    if reference.exists():
        raise FileExistsError(f"Choose a fresh demo directory: {reference}")
    write_images(images)
    config = release_config()
    config.model.device = "cpu"
    config.output.directory = Path("results")
    config.save(directory / "profile.yaml")
    config.output.directory = Path(".")
    analyzer = Analyzer(config)
    prepare_output(
        reference, analyzer.config, source="../images", kind="folder", model_info=analyzer.model_info
    )
    for path in sorted(images.glob("*/*.tif")):
        task = image_task(path, images, analyzer.config.output)
        task.update(image_path="../images/" + task["relative_path"], sha256=file_sha256(path))
        result = analyzer.analyze_image(path, image_id=task["task_id"])
        append_record(reference, task, result=result)
    review = Review(write_reports(reference))
    first = review.original.cells.iloc[0].image_id
    cell = review.original.cells.query("image_id == @first").sort_values("relative_dominance").iloc[-1]
    review.toggle(first, int(cell.cell_id), "Учебный пример исключения клетки")
    review.export(reference / "reviewed.xlsx")
    print(review.original.summary, flush=True)
    print(review.current.summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    write_demo(parser.parse_args().directory)
