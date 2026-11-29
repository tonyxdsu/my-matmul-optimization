#!/usr/bin/env python3
"""Draws same_block.gif: v3's kernel and the partial v4 kernel working on the same 6 x 32 block of C.

    python3 docs/v4/same_block.py

One frame is one vector FMA (8 multiply-adds) in each kernel, so both finish their 96 FMAs together.
What differs is the memory traffic around the FMAs: v3 loads and stores a vector of C for every one,
while v4 loads the block into 24 registers before the k loop and stores it after. The v4 band uses the
names from multiplyBlock (accCArr, AVec, BVec, rV, rH) and its loop order.

The look (palette, frame capture, GIF writer) is docs/guide/gifkit.py; the grids and the code panel
are the ones from docs/v1/alternatives.py.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "guide"))
sys.path.insert(0, str(HERE.parent / "v1"))

import gifkit  # noqa: E402
from alternatives import Cells, Code, shade  # noqa: E402
from gifkit import COLORS, Canvas, blend  # noqa: E402

gifkit.OUT = HERE

ROWS, VECS, LANES, DEPTH = 6, 4, 8, 4       # regVBlockSize, regHBlockSize, doubles per zmm, k block
WIDTH = VECS * LANES                        # 32 columns of C
TOTAL = ROWS * VECS * DEPTH                 # vector FMAs each kernel does on the block
CELL, GAP = 0.13, 0.05
X_CODE, X_A, X_B = 0.25, 2.62, 3.42
GROUP = LANES * CELL + GAP                  # distance between two runs of 8 columns


def run(row, vec):
    """The 8 cells of one zmm register: row `row`, columns 8 * vec to 8 * vec + 7."""
    return [(row, vec * LANES + lane) for lane in range(LANES)]


def same_block():
    cv = Canvas(8.0, 8.1, "The same block of C, two kernels",
                f"Both do the same {TOTAL} vector FMAs on a {ROWS} x {WIDTH} block of C over a k block of {DEPTH}. v3 loads "
                f"and stores C around\nevery one. v4 loads the block into {ROWS * VECS} registers once, updates them for "
                "every k, and stores them once.")
    read_bar, write_bar = COLORS["trail"], blend(COLORS["surface"], COLORS["write"], 0.5)

    def wide(top, label, note):
        """A ROWS-or-DEPTH x 32 grid at X_B with its bold label and a muted note beside it."""
        rows = DEPTH if label == "B" else ROWS
        grid = Cells(cv, X_B, top, rows, WIDTH, CELL, group=LANES, gap=GAP)
        cv.text(X_B, top + 0.14, label, size=10, color="ink", ha="left", fontweight="bold")
        cv.text(X_B + 0.12 + 0.105 * len(label), top + 0.135, note, size=7.3, color="muted", ha="left")
        return grid

    def a_grid(top):
        grid = Cells(cv, X_A, top, ROWS, DEPTH, CELL)
        cv.text(X_A + DEPTH * CELL / 2, top + 0.14, "A", size=10, color="ink", fontweight="bold")
        return grid

    def ticks(bottom):
        return [cv.text(X_B + g * GROUP + LANES * CELL / 2, bottom - 0.13, f"j = {g * LANES}..{(g + 1) * LANES - 1}",
                        size=7.3, color="muted") for g in range(VECS)]

    def mark(tick_texts, active):
        for g, tick in enumerate(tick_texts):
            tick.set_color(COLORS["ink"] if g == active else COLORS["muted"])

    # ---- v3 band -------------------------------------------------------------------------------
    cv.text(0.25, 6.95, "v3: C goes through memory", size=10.5, color="ink", ha="left", fontweight="bold")
    v3_stat = cv.text(7.75, 6.95, "", size=8.3, color="ink2", ha="right")
    v3_code = Code(cv, X_CODE, 6.40, ["for i", "  for k", "    for j, 8 at a time",
                                      "      CiPtr[j] += Aik * BkPtr[j]"], 1.45, size=7)
    cv.text(X_CODE, 5.52, "that one line is, per 8 columns:\nload B, load C, FMA, store C", size=7.3, color="muted",
            ha="left", linespacing=1.5)
    v3_b = wide(6.45, "B", "one vector of B per FMA")
    v3_c = wide(5.53, "C", "in memory: one vector loaded and stored around every FMA")
    v3_a = a_grid(5.53)
    v3_ticks = ticks(5.53 - ROWS * CELL)
    cv.ax.plot([0.25, 7.75], [4.40, 4.40], color=COLORS["edge"], linewidth=1)

    # ---- v4 band -------------------------------------------------------------------------------
    cv.text(0.25, 4.14, "v4: C stays in registers", size=10.5, color="ink", ha="left", fontweight="bold")
    v4_stat = cv.text(7.75, 4.14, "", size=8.3, color="ink2", ha="right")
    v4_code = Code(cv, X_CODE, 3.59,
                   ["for i += 6, for j += 32", "  accCArr[24] = load C", "  for k", "    AVec[rV] = A[i+rV][k]",
                    "    for rH", "      BVec = B[k][j+8*rH..]", "      for rV", "        accCArr[rV][rH] +=",
                    "          AVec[rV] * BVec", "  store accCArr to C"], 1.62, size=7)
    v4_b = wide(3.64, "B", "one vector of B feeds 6 FMAs, one per row of the block")
    v4_r = wide(2.72, "accCArr", "24 zmm registers: each run of 8 cells is one, kept for the whole k loop")
    v4_m = wide(1.54, "C", "in memory: loaded once before the k loop, stored once after it")
    v4_a = a_grid(2.72)
    v4_ticks = ticks(1.54 - ROWS * CELL)

    # The register budget, under the v4 code: 32 zmm names and what each one holds.
    budget = [COLORS["write"]] * (ROWS * VECS) + [COLORS["read"]] * ROWS + [blend(COLORS["read"], COLORS["ink"], 0.45)]
    budget += [COLORS["cell"]] * (32 - len(budget))
    box = 0.115
    for n, colour in enumerate(budget):
        cv.rect(X_CODE + (n % 16) * (box + 0.012), 1.36 - (n // 16) * (box + 0.012), box, box, face=colour)
    cv.text(X_CODE, 1.62, "the 32 zmm registers", size=7.3, color="ink2", ha="left")
    cv.text(X_CODE, 1.02, "24 accCArr   6 AVec   1 BVec   1 free", size=7.3, color="muted", ha="left")

    def draw_v3(done):
        """v3 after `done` FMAs; the FMA numbered done - 1 is the one in flight."""
        if done == 0:
            v3_code.show({}, {})
            v3_a.paint(), v3_b.paint(), v3_c.paint()
            mark(v3_ticks, None)
        else:
            f = min(done, TOTAL) - 1
            i, k, g = f // (DEPTH * VECS), f // VECS % DEPTH, f % VECS
            live = done <= TOTAL
            v3_code.show({3: write_bar} if live else {},
                         {0: f"i = {i}", 1: f"k = {k}", 2: f"j = {g * LANES}..{g * LANES + LANES - 1}"} if live else {})
            faces = {(r, c): shade(1) for r in range(i) for c in range(WIDTH)}
            for vec in range(VECS):
                updates = k + (1 if vec <= g else 0)
                if updates:
                    faces.update({cell: shade(updates / DEPTH) for cell in run(i, vec)})
            if live:
                v3_a.paint({**{(i, c): COLORS["trail"] for c in range(DEPTH)}, (i, k): COLORS["read"]})
                v3_b.paint({**{(k, c): COLORS["trail"] for c in range(WIDTH)},
                            **{(k, c): COLORS["read"] for _, c in run(0, g)}})
                v3_c.paint(faces, outline=set(run(i, g)))
            else:
                v3_a.paint(), v3_b.paint(), v3_c.paint(faces)
            mark(v3_ticks, g if live else None)
        n = min(done, TOTAL)
        v3_stat.set_text(f"{n} FMAs     loads: {n} of B, {n} of C     stores of C: {n}")

    def draw_v4(done, phase):
        """v4 after `done` FMAs. phase: 'load' before the k loop, 'fma' inside it, 'store' after it."""
        plain = {cell: shade(0) for r in range(ROWS) for vec in range(VECS) for cell in run(r, vec)}
        if phase == "load":
            v4_code.show({1: read_bar}, {0: "i = 0, j = 0"})
            v4_a.paint(), v4_b.paint()
            v4_r.paint(plain, outline=set(plain))
            v4_m.paint({cell: COLORS["read"] for cell in plain})
            mark(v4_ticks, None)
            b_loads, stores = 0, 0
        elif phase == "store":
            v4_code.show({9: write_bar}, {0: "i = 0, j = 0"})
            full = {cell: shade(1) for cell in plain}
            v4_a.paint(), v4_b.paint()
            v4_r.paint(full)
            v4_m.paint(full, outline=set(full))
            mark(v4_ticks, None)
            b_loads, stores = DEPTH * VECS, ROWS * VECS
        else:
            f = done - 1
            k, rh, rv = f // (ROWS * VECS), f % (ROWS * VECS) // ROWS, f % ROWS
            active = {7: read_bar, 8: read_bar}
            if rv == 0:
                active[5] = read_bar                       # a new vector of B is loaded
                if rh == 0:
                    active[3] = read_bar                   # and, at the start of a k step, the 6 values of A
            v4_code.show(active, {0: "i = 0, j = 0", 2: f"k = {k}", 3: "rV = 0..5", 4: f"rH = {rh}", 6: f"rV = {rv}"})
            v4_a.paint({**{(r, k): COLORS["trail"] for r in range(ROWS)}, (rv, k): COLORS["read"]})
            v4_b.paint({**{(k, c): COLORS["trail"] for c in range(rh * LANES)},
                        **{(k, c): COLORS["read"] for _, c in run(0, rh)}})
            faces = {}
            for r in range(ROWS):
                for vec in range(VECS):
                    updates = k + (1 if vec * ROWS + r <= rh * ROWS + rv else 0)
                    faces.update({cell: shade(updates / DEPTH) for cell in run(r, vec)})
            v4_r.paint(faces, outline=set(run(rv, rh)))
            v4_m.paint()
            mark(v4_ticks, rh)
            b_loads, stores = k * VECS + rh + 1, 0
        v4_stat.set_text(f"{done} FMAs     loads: {b_loads} of B, {ROWS * VECS} of C     stores of C: {stores}")

    draw_v3(0), draw_v4(0, "load")
    cv.snap("before the k loop: v4 loads its block of C, 24 vectors", "v3 has nothing to load up front", 2600)
    for done in range(1, TOTAL + 1):
        draw_v3(done), draw_v4(done, "fma")
        cv.snap("one frame = one vector FMA in each kernel", f"{done} of {TOTAL}", 130)
    draw_v3(TOTAL + 1), draw_v4(TOTAL, "store")
    cv.snap("after the k loop: v4 stores its block of C, 24 vectors", f"v3 stored {TOTAL} times on the way", 4000)
    cv.save("same_block")


if __name__ == "__main__":
    same_block()
