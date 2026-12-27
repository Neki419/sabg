"""Execute each notebook from the unpacked kit and require a rendered figure."""

from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient


def check(folder):
    paths = sorted(folder.glob("*.ipynb"))
    if len(paths) != 3:
        raise ValueError(f"Expected 3 notebooks in {folder}, got {len(paths)}")
    for path in paths:
        book = nbformat.read(path, as_version=4)
        nbformat.validate(book)
        client = NotebookClient(book, timeout=160, resources={"metadata": {"path": str(folder)}})
        client.execute()
        displays = [output.get("data", {}) for cell in book.cells for output in cell.get("outputs", ())]
        if not any("image/png" in display for display in displays):
            raise ValueError(f"No rendered figure in {path.name}")
        print(f"{path.name}: all cells ran, figure verified", flush=True)


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
