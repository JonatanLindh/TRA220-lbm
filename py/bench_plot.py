"""Plot a bench-<jobid>.csv from bench_vera.sh: one figure for 2D, one for 3D.

Usage: python bench_plot.py bench-<jobid>.csv [limit_seconds]
Writes bench-<jobid>-2d.png and bench-<jobid>-3d.png next to the CSV.
"""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

COLORS = {"numpy": "#2a78d6", "cupy": "#eb6834", "oxide": "#1baf7a"}  # categorical slots 1-3
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
TITLES = {
    "2D": "2D isentropic vortex (D2Q9, f64): max it {its}, mod it 50 (VTK off)",
    "3D": "3D Taylor-Green vortex (D3Q19, f64): max it {its}, mod it t_c/2 (VTK off)",
}

path = Path(sys.argv[1])
limit = sys.argv[2] if len(sys.argv) > 2 else "100"
rows = list(csv.DictReader(path.open()))

for dim in ("2D", "3D"):
    sel = [r for r in rows if r["dim"] == dim]
    if not sel:
        continue
    its = sel[0]["iterations"]
    gpu = sel[0]["gpu"]
    fig, ax = plt.subplots(figsize=(8, 5))
    ok_vals = [float(r["seconds"]) for r in sel if r["status"] == "ok"]
    cap = float(limit)
    for backend, color in COLORS.items():
        pts = [r for r in sel if r["backend"] == backend]
        good = [(int(r["size"]), float(r["seconds"])) for r in pts if r["status"] == "ok"]
        dnf = [int(r["size"]) for r in pts if r["status"].startswith("dnf")]
        if good:
            xs, ys = zip(*good)
            ax.plot(xs, ys, "-o", color=color, lw=2, ms=6, mec="white", mew=1.5, label=backend)
            ax.annotate(backend, (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                        color=INK, va="center", fontsize=10)
        if dnf:
            ax.plot(dnf, [cap] * len(dnf), "x", color=color, ms=8, mew=2)
        err = [int(r["size"]) for r in pts if r["status"] == "error"]
        if err:
            ax.plot(err, [cap] * len(err), "D", mfc="white", color=color, ms=7, mew=2)
    if any(r["status"].startswith("dnf") for r in sel):
        ax.plot([], [], "x", color=MUTED, ms=8, mew=2, label=f"dnf in {limit}s")
    if any(r["status"] == "error" for r in sel):
        ax.plot([], [], "D", mfc="white", color=MUTED, ms=7, mew=2, label="error (out of memory)")
    ax.axhline(cap, color=MUTED, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    sizes = sorted({int(r["size"]) for r in sel})
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.minorticks_off()
    ax.set_xlim(sizes[0] / 1.15, sizes[-1] * 1.35)
    ax.set_ylim(min(ok_vals) / 1.8, cap * 1.8)
    ax.set_xlabel(f"grid size per dimension ({'N×N' if dim == '2D' else 'N×N×N'})", color=MUTED)
    ax.set_ylabel("wall time (s)", color=MUTED)
    ax.set_title(f"{TITLES[dim].format(its=its)}\n{limit} s cap per run, {gpu.replace('NVIDIA ', '')}",
                 color=INK, fontsize=11, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=5, labelcolor=INK)
    fig.tight_layout()
    out = path.with_name(f"{path.stem}-{dim.lower()}.png")
    fig.savefig(out, dpi=150)
    print(out)
