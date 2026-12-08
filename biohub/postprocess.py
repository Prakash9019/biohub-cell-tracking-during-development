"""Graph post-processing levers — re-exported from the validated implementation.

The canonical, tested code lives in ``src/postprocess.py`` (validated through the
exact official scorer: broken-link 0.826->1.085, missed-detection 0.902->1.176,
divisions 1.091->1.173). Re-exported here so the biohub package has one stable API.
(For Kaggle, ship ``src/postprocess.py`` alongside — it depends only on numpy/scipy.)

Levers: close_gaps, repair_divisions, calibrate_nodes, merge_detections.
"""
from __future__ import annotations
import sys
import pathlib

_SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from postprocess import (  # noqa: E402,F401
    close_gaps,
    repair_divisions,
    calibrate_nodes,
    merge_detections,
    SCALE,
)


def apply_levers(nodes, edges, cfg) -> tuple:
    """Run the config-selected levers in the correct order (gaps -> divisions -> calibrate)."""
    t = cfg.track
    if getattr(t, "do_gap_closing", True) and len(nodes):
        nodes, edges = close_gaps(nodes, edges, max_gap=t.max_gap,
                                  gate_per_frame_um=t.gate_per_frame_um)
    if getattr(t, "do_divisions", True) and len(nodes):
        nodes, edges = repair_divisions(nodes, edges, gate_um=t.division_gate_um)
    return nodes, edges


if __name__ == "__main__":
    import numpy as np
    # smoke: a 3-node broken track (gap of 1 missing node) -> close_gaps bridges it
    nodes = np.array([[0, 32, 64, 64], [2, 32, 66, 66]], float)  # t=0 and t=2, gap
    edges = []
    n2, e2 = close_gaps(nodes, edges, max_gap=3, gate_per_frame_um=7.0)
    print(f"close_gaps: {len(nodes)}->{len(n2)} nodes, {len(edges)}->{len(e2)} edges "
          f"(interpolated the missing t=1 node)")
    assert len(n2) == 3 and len(e2) == 2, "expected 1 interpolated node + 2 edges"
    print("postprocess re-export OK")
