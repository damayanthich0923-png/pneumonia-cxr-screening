"""Basic checks that the application starts and the artefacts load correctly."""
import io

from PIL import Image


def test_home_page_loads(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"not a medical device" in resp.data


def test_config_matches_export(classifier):
    cfg = classifier.config
    assert cfg["architecture"] == "resnet50"
    assert cfg["img_size"] == 224
    assert classifier.classes == ["NORMAL", "PNEUMONIA"]
    assert abs(classifier.threshold - 0.1132) < 1e-6
    assert abs(classifier.temperature - 1.2367) < 1e-6


def test_valid_image_returns_result_page(client):
    buf = io.BytesIO()
    Image.new("L", (512, 512), color=100).save(buf, format="PNG")
    resp = client.post("/predict", data={"file": (io.BytesIO(buf.getvalue()), "grey.png")},
                       content_type="multipart/form-data")
    assert resp.status_code == 200
    assert b"Confidence" in resp.data
    assert b"not a medical device" in resp.data


def test_prediction_is_deterministic(classifier):
    img = Image.new("RGB", (300, 300), color=(90, 90, 90))
    a = classifier.predict_image(img)["prob_pneumonia_raw"]
    b = classifier.predict_image(img)["prob_pneumonia_raw"]
    assert a == b
