"""Flask front end for the pneumonia chest X-ray classifier.

Routes only handle HTTP. All model work happens in inference.py.
"""
import base64

from flask import Flask, jsonify, render_template, request

from inference import InvalidInputError, PneumoniaClassifier

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

# Load the model once at start-up, not on every request
classifier = PneumoniaClassifier()

PURPOSE = ("This is a research prototype trained on paediatric chest X-rays. "
           "It is not a medical device and must not be used to diagnose or treat anyone. "
           "Performance drops on adult X-rays and on images from other hospitals.")


def _read_upload():
    if "file" not in request.files:
        raise InvalidInputError("No file was sent. Please choose a chest X-ray image.")
    f = request.files["file"]
    if not f.filename:
        raise InvalidInputError("No file was selected. Please choose a chest X-ray image.")
    return f.read(), f.filename


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", purpose=PURPOSE)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data, filename = _read_upload()
        result = classifier.predict_bytes(data, filename)
    except InvalidInputError as e:
        return render_template("index.html", purpose=PURPOSE, error=str(e)), 400
    image_b64 = base64.b64encode(data).decode("ascii")
    return render_template("result.html", purpose=PURPOSE, result=result,
                           filename=filename, image_b64=image_b64)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON endpoint used by the automated tests."""
    try:
        data, filename = _read_upload()
        result = classifier.predict_bytes(data, filename)
    except InvalidInputError as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(result)


@app.errorhandler(413)
def too_large(_):
    msg = "The file is too large. Please upload an image under 10 MB."
    if request.path.startswith("/api/"):
        return jsonify({"error": msg}), 413
    return render_template("index.html", purpose=PURPOSE, error=msg), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
