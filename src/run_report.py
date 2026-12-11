"""
Runs ise541_forecasting.py cell by cell and saves every printed output and every figure
into the folder report_outputs/ so they can be used in the written report.

How to run (Terminal, in this folder):
    python run_report.py
"""
import os, re, sys, io, traceback, contextlib

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
OUT = os.path.join(HERE, "report_outputs")
os.makedirs(OUT, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

state = {"cell": 0, "fig": 0, "saved": []}


def save_open_figures(*args, **kwargs):
    for num in plt.get_fignums():
        fig = plt.figure(num)
        state["fig"] += 1
        name = f"fig{state['fig']:02d}_cell{state['cell']:02d}.png"
        fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight")
        state["saved"].append(name)
        print(f"[figure saved: {name}]")
    plt.close("all")


plt.show = save_open_figures


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


src = open(os.path.join(HERE, "ise541_forecasting.py"), encoding="utf-8").read()
# remove notebook-only lines such as "%pip install ..."
src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("%"))
cells = re.split(r"(?m)^#\s*%%.*$", src)

ns = {"__name__": "__main__"}
log = open(os.path.join(OUT, "log.txt"), "w", encoding="utf-8")

for k, code in enumerate(cells):
    if not code.strip():
        continue
    state["cell"] = k
    title = next((l.strip() for l in code.splitlines() if l.strip()), "")
    header = f"\n\n########## CELL {k:02d}: {title[:80]} ##########\n"
    log.write(header)
    sys.__stdout__.write(header)
    tee = Tee(sys.__stdout__, log)
    with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
        try:
            exec(compile(code, f"cell{k:02d}", "exec"), ns)
            save_open_figures()
        except Exception:
            print("!!!!! ERROR IN THIS CELL !!!!!")
            traceback.print_exc()
            save_open_figures()
    log.flush()

log.close()
print(f"\nDone. {len(state['saved'])} figures + log.txt saved in: {OUT}")
