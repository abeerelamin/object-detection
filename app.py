import os
import cv2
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

    filename = secure_filename(file.filename)
    input_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(input_path)

    try:
        results = model.predict(source=input_path, save=False, conf=0.25)
        result = results[0]
        plotted = result.plot()

        output_filename = f"result_{filename}"
        output_path = os.path.join(RESULT_FOLDER, output_filename)
        cv2.imwrite(output_path, plotted)

        return render_template(
            "index.html",
            uploaded_image=f"uploads/{filename}",
            result_image=f"results/{output_filename}"
        )

    except Exception as e:
        return render_template("index.html", error=f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)