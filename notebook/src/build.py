"""Assemble src/p*.py (jupytext percent format) into the notebook and execute it.  Usage: python build.py [--no-exec] [parts...]"""
import sys, glob, time, os
from pathlib import Path
import jupytext, nbformat
from nbclient import NotebookClient
here = Path(__file__).resolve().parent; nb_dir = here.parent
args = [a for a in sys.argv[1:] if a.startswith("p") and a[1:].isdigit()]
parts = sorted(glob.glob(str(here / "p*.py"))) if not args else [str(here / f"{a}.py") for a in args]
text = "\n".join(Path(p).read_text(encoding="utf-8") for p in parts)
nb = jupytext.reads(text, fmt="py:percent")
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = nb_dir / ("AB_experiments_notebook.ipynb" if not args else "_partial_test.ipynb")
if "--out" in sys.argv: out = nb_dir / sys.argv[sys.argv.index("--out") + 1]
nbformat.write(nb, out); print("written", out, len(nb.cells), "cells", flush=True)
if "--no-exec" in sys.argv: sys.exit()
os.environ["NB_BATCH"] = "1"
# run the kernel from a local scratch directory: the shared network mount occasionally loses the working directory of a long-running process
import tempfile; kdir = tempfile.mkdtemp(prefix="nbkernel_"); os.environ["MINIPROJECT_DIR"] = str(nb_dir.parent)
t0 = time.time()
client = NotebookClient(nb, timeout=14400, kernel_name="python3", resources={"metadata": {"path": kdir}}, allow_errors=("--keep-going" in sys.argv))
try:
    client.execute()
finally:
    nbformat.write(nb, out); print(f"executed in {time.time()-t0:.0f}s -> {out}", flush=True)
