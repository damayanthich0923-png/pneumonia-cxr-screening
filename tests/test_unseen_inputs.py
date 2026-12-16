"""Unseen inputs: chest X-rays that are not from either training or external dataset.

Put at least three PNG or JPEG images into tests/unseen_images/ (for example from
Wikimedia Commons or Radiopaedia, noting the source and licence in the report).
"""
import io

import pytest

from conftest import UNSEEN_DIR, save_result

EXTS = {".png", ".jpg", ".jpeg"}


def unseen_files():
    if not UNSEEN_DIR.exists():
        return []
    return sorted(p for p in UNSEEN_DIR.iterdir() if p.suffix.lower() in EXTS)


def test_at_least_three_unseen_images():
    files = unseen_files()
    if not files:
        pytest.skip("Add at least three images to tests/unseen_images/")
    assert len(files) >= 3


def test_unseen_images_get_valid_predictions(client):
    files = unseen_files()
    if not files:
        pytest.skip("Add at least three images to tests/unseen_images/")
    rows = []
    for p in files:
        resp = client.post("/api/predict",
                           data={"file": (io.BytesIO(p.read_bytes()), p.name)},
                           content_type="multipart/form-data")
        assert resp.status_code == 200, resp.get_json()
        out = resp.get_json()
        assert out["label"] in ("NORMAL", "PNEUMONIA")
        assert 0.0 <= out["prob_pneumonia_calibrated"] <= 1.0
        assert 0.0 <= out["confidence"] <= 1.0
        rows.append({"file": p.name, "label": out["label"],
                     "confidence": round(out["confidence"], 3),
                     "prob_pneumonia_calibrated": round(out["prob_pneumonia_calibrated"], 3),
                     "prob_pneumonia_raw": round(out["prob_pneumonia_raw"], 3)})
    save_result("unseen_results.json", rows)
    print("\nUnseen input results")
    for r in rows:
        print(f"  {r['file']:<35} {r['label']:<10} confidence={r['confidence']:.3f} "
              f"p_pneumonia={r['prob_pneumonia_calibrated']:.3f}")
