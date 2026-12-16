"""Parity check: the application must reproduce the notebook's probabilities.

notebook_reference.json is written by the Colab cell in colab_parity_cell.py.
It holds the raw and calibrated pneumonia probability that the notebook produced
for three test images, which are saved alongside it in parity_images/.
"""
import io
import json

import pytest

from conftest import PARITY_DIR, PARITY_REF, save_result

DECIMALS = 3
TOL = 0.5 * 10 ** -DECIMALS  # values must agree to three decimal places


def load_reference():
    if not PARITY_REF.exists():
        pytest.skip("notebook_reference.json not found. Run colab_parity_cell.py in Colab first.")
    with open(PARITY_REF) as f:
        return json.load(f)


def test_reference_has_three_images():
    ref = load_reference()
    assert len(ref) >= 3, "The parity check needs at least three images"


def test_app_matches_notebook(client):
    ref = load_reference()
    rows = []
    for item in ref:
        path = PARITY_DIR / item["file"]
        assert path.exists(), f"Missing parity image {path.name}"
        resp = client.post("/api/predict",
                           data={"file": (io.BytesIO(path.read_bytes()), path.name)},
                           content_type="multipart/form-data")
        assert resp.status_code == 200, resp.get_json()
        out = resp.get_json()
        row = {
            "file": item["file"],
            "true_label": item.get("true_label"),
            "notebook_raw": round(item["prob_pneumonia_raw"], 4),
            "app_raw": round(out["prob_pneumonia_raw"], 4),
            "notebook_calibrated": round(item["prob_pneumonia_calibrated"], 4),
            "app_calibrated": round(out["prob_pneumonia_calibrated"], 4),
            "abs_diff_raw": abs(item["prob_pneumonia_raw"] - out["prob_pneumonia_raw"]),
            "abs_diff_calibrated": abs(item["prob_pneumonia_calibrated"] - out["prob_pneumonia_calibrated"]),
            "app_label": out["label"],
        }
        rows.append(row)

    save_result("parity_results.json", rows)
    print("\nParity results")
    for r in rows:
        print(f"  {r['file']:<35} notebook={r['notebook_raw']:.4f} app={r['app_raw']:.4f} "
              f"diff={r['abs_diff_raw']:.2e}")

    for r in rows:
        assert r["abs_diff_raw"] < TOL, f"{r['file']} raw probability differs by {r['abs_diff_raw']}"
        assert r["abs_diff_calibrated"] < TOL, f"{r['file']} calibrated probability differs"
