"""Invalid inputs must produce a clear message and a 4xx status, never a crash (500)."""
import io

import pytest

from conftest import save_result

CASES = [
    # (case name, file bytes, filename)
    ("wrong_type_txt", b"this is not an x-ray", "notes.txt"),
    ("wrong_type_pdf", b"%PDF-1.4 fake pdf content", "report.pdf"),
    ("empty_png", b"", "empty.png"),
    ("corrupted_jpeg", b"\xff\xd8\xff\xe0 not really a jpeg" * 10, "broken.jpg"),
    ("no_extension", b"\x89PNG", "xray"),
]

collected = []


@pytest.mark.parametrize("name,data,filename", CASES, ids=[c[0] for c in CASES])
def test_invalid_file_api(client, name, data, filename):
    resp = client.post("/api/predict",
                       data={"file": (io.BytesIO(data), filename)},
                       content_type="multipart/form-data")
    body = resp.get_json()
    collected.append({"case": name, "endpoint": "/api/predict",
                      "status": resp.status_code, "message": body.get("error")})
    assert resp.status_code == 400
    assert "error" in body and len(body["error"]) > 10


@pytest.mark.parametrize("name,data,filename", CASES, ids=[c[0] for c in CASES])
def test_invalid_file_web_page(client, name, data, filename):
    """The browser route shows the message on the page instead of crashing."""
    resp = client.post("/predict",
                       data={"file": (io.BytesIO(data), filename)},
                       content_type="multipart/form-data")
    assert resp.status_code == 400
    assert b'class="error"' in resp.data


def test_no_file_field(client):
    resp = client.post("/api/predict", data={}, content_type="multipart/form-data")
    collected.append({"case": "no_file_field", "endpoint": "/api/predict",
                      "status": resp.status_code, "message": resp.get_json().get("error")})
    assert resp.status_code == 400


def test_empty_filename(client):
    resp = client.post("/api/predict", data={"file": (io.BytesIO(b""), "")},
                       content_type="multipart/form-data")
    collected.append({"case": "no_file_selected", "endpoint": "/api/predict",
                      "status": resp.status_code, "message": resp.get_json().get("error")})
    assert resp.status_code == 400


def test_oversized_file(client):
    big = b"0" * (13 * 1024 * 1024)
    resp = client.post("/api/predict", data={"file": (io.BytesIO(big), "huge.png")},
                       content_type="multipart/form-data")
    collected.append({"case": "oversized_13MB", "endpoint": "/api/predict",
                      "status": resp.status_code, "message": resp.get_json().get("error")})
    assert resp.status_code == 413


def test_zz_save_invalid_results():
    save_result("invalid_input_results.json", collected)
    print("\nInvalid input results")
    for c in collected:
        print(f"  {c['case']:<18} HTTP {c['status']}  {c['message']}")
