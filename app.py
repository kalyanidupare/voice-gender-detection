# -------------------------------
# IMPORTS
# -------------------------------
import os
from pathlib import Path
import uuid

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

# -------------------------------
# PATH CONFIGURATION
# -------------------------------
BASE_DIR = Path(__file__).resolve().parent

UPLOAD_FOLDER = BASE_DIR / "uploads"
TEMPLATE_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

MODEL_PATH = str(BASE_DIR / "model.h5")

ALLOWED_EXTENSIONS = {".wav"}

# -------------------------------
# LOAD MODEL (FIXED ONCE ONLY)
# -------------------------------
model = None

def load_model_once():
    global model

    if model is None:
        import tensorflow as tf
        from tensorflow.keras.utils import custom_object_scope # pyright: ignore[reportMissingImports]

        print("🔄 Loading model with compatibility fix...")

        try:
            # 🔥 Ignore unsupported arguments like quantization_config
            with custom_object_scope({}):
                model = tf.keras.models.load_model(
                    MODEL_PATH,
                    compile=False,
                    safe_mode=False
                )

            print("✅ Model loaded successfully")

        except Exception as e:
            print("❌ Model load failed:", e)
            raise Exception("Model incompatible with current TensorFlow")

    return model


# -------------------------------
# FLASK APP
# -------------------------------
def create_app():
    app = Flask(
        __name__,
        template_folder=str(TEMPLATE_DIR),
        static_folder=str(STATIC_DIR)
    )

    app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    # -------------------------------
    # ROUTES
    # -------------------------------
    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/predict", methods=["POST"])
    def predict():
        try:
            if "file" not in request.files:
                return jsonify({"error": "No file uploaded"}), 400

            file = request.files["file"]

            if file.filename == "":
                return jsonify({"error": "Empty file"}), 400

            ext = os.path.splitext(file.filename)[1].lower()
            if ext not in ALLOWED_EXTENSIONS:
                return jsonify({"error": "Only .wav files allowed"}), 400

            # Save file
            filename = f"{uuid.uuid4().hex}.wav"
            file_path = Path(app.config["UPLOAD_FOLDER"]) / filename
            file.save(file_path)

            # Load model ONCE
            model = load_model_once()

            # Import prediction function
            from predict import predict

            # Predict
            gender, confidence = predict(str(file_path), model)

            # Delete file
            file_path.unlink()

            return jsonify({
                "gender": gender,
                "confidence": float(confidence)
            })

        except Exception as e:
            print("❌ ERROR:", str(e))
            return jsonify({"error": str(e)}), 500

    return app


# -------------------------------
# RUN APP
# -------------------------------
if __name__ == "__main__":
    app = create_app()
    app.run(debug=True)