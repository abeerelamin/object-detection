import os
from PIL import Image
from flask import Flask, render_template, request
from ultralytics import YOLO
from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join("static", "uploads")
RESULT_FOLDER = os.path.join("static", "results")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

MODEL_PATH = "best.pt"
model = YOLO(MODEL_PATH)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return render_template("index.html", error="No image file uploaded.")

    file = request.files["image"]

    if file.filename == "":
        return render_template("index.html", error="No file selected.")

    if not allowed_file(file.filename):
        return render_template("index.html", error="Unsupported file type.")

    filename = secure_filename(file.filename)
    input_path = os.path.join(UPLOAD_FOLDER, filename)

    file.save(input_path)

    try:
        # Resize image to reduce memory usage
        img = Image.open(input_path).convert("RGB")
        img.thumbnail((640, 640))
        img.save(input_path, format="JPEG", quality=85)

        results = model.predict(
            source=input_path,
            save=False,
            imgsz=640,
            conf=0.25,
            device="cpu",
            verbose=False
        )

        result = results[0]
        plotted = result.plot()

        output_filename = f"result_{os.path.splitext(filename)[0]}.jpg"
        output_path = os.path.join(RESULT_FOLDER, output_filename)

        Image.fromarray(plotted[..., ::-1]).save(output_path)

        return render_template(
            "index.html",
            uploaded_image=f"uploads/{filename}",
            result_image=f"results/{output_filename}"
        )

    except Exception as e:
        return render_template("index.html", error=f"Prediction failed: {str(e)}")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)