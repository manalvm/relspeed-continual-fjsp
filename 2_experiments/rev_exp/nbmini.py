"""Writes .ipynb files without the nbformat package."""
import json


def cell(kind, i, source):
    c = dict(cell_type=kind, id=f"c{i:02d}", metadata={}, source=source.splitlines(True))
    return c | (dict(execution_count=None, outputs=[]) if kind == "code" else {})


def write(cells, path):
    nb = dict(cells=[cell(k, i, s) for i, (k, s) in enumerate(cells)], nbformat=4, nbformat_minor=5,
              metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python"), accelerator="GPU",
              kaggle=dict(accelerator="nvidiaTeslaT4", isGpuEnabled=True, isInternetEnabled=False, language="python", sourceType="notebook", dataSources=[])))
    with open(path, "w", encoding="utf8", newline="\n") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
