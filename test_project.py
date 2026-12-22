from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
from maintenance import evaluate, features


def test_saved_walkthrough():
    book = nbformat.read("analysis.ipynb", as_version=4)
    nbformat.validate(book)
    outputs = []
    for cell in book.cells:
        if cell.cell_type == "code":
            compile(cell.source, "analysis.ipynb", "exec")
            assert cell.execution_count
            outputs.extend(cell.outputs)
    assert all(o.output_type != "error" for o in outputs)
    assert any("image/png" in o.get("data", {}) for o in outputs)
    assert any(Path("reports").glob("*.png"))


def test_no_diagnostic_leakage():
    raw = pd.read_csv("data/ai4i2020.csv")
    assert len(raw) == 10000 and raw["Machine failure"].sum() == 339
    safe = raw.drop(
        columns=[
            "UDI",
            "Product ID",
            "Machine failure",
            "TWF",
            "HDF",
            "PWF",
            "OSF",
            "RNF",
        ]
    )
    pd.testing.assert_frame_equal(features(raw), features(safe))
    x = features(raw)
    assert np.allclose(x["Power watts"], x.Speed * x.Torque * np.pi / 30)


def test_cost_includes_inspections_and_residual_loss():
    row = evaluate([1, 1, 0], [0.2, 0.1, 0.9], 0.2)
    assert (row["found"], row["missed"], row["false_alarms"]) == (1, 1, 1)
    assert row["cost"] == 2 * 25 + 1000 + 400
    assert evaluate([0], [0], 0.5)["cost"] == 0


def test_saved_policies():
    d = pd.read_csv("reports/policies.csv")
    assert (d.found + d.missed == 39).all()
    assert (d.found + d.false_alarms == d.alerts).all()
    assert np.allclose(d.cost, d.alerts * 25 + 1000 * (39 - 0.6 * d.found))


def test_scenarios_can_reverse_the_decision():
    s = pd.read_csv("reports/scenarios.csv")
    assert s.saving_vs_no_checks.min() < 0 < s.saving_vs_no_checks.max()
    assert np.allclose(
        s.expected_cost, 86 * s.inspection + 1000 * (39 - 29 * s.preventable_fraction)
    )
