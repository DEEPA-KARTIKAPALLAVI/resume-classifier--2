from flask import Flask, render_template, request
import joblib
import numpy as np
import pytesseract
from pdf2image import convert_from_path
from PIL import Image
import os

# Path to tesseract (required for Windows)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

app = Flask(__name__)

# --- Load model, vectorizer, and label encoder ---
MODEL_PATH = "../model/logreg_resume_model.joblib"
VEC_PATH = "../model/tfidf_vectorizer.joblib"
LE_PATH = "../model/label_encoder.joblib"

model = joblib.load(MODEL_PATH)
vec = joblib.load(VEC_PATH)
le = joblib.load(LE_PATH)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    resume_text = ""

    # 1️⃣ Check for uploaded file
    if "resume_file" in request.files:
        file = request.files["resume_file"]
        if file and file.filename != "":
            file_path = "uploaded_" + file.filename
            file.save(file_path)

            # --- If it's a PDF, convert pages to images first ---
            if file.filename.lower().endswith(".pdf"):
                pages = convert_from_path(file_path)
                text = ""
                for page in pages:
                    text += pytesseract.image_to_string(page)
                resume_text = text
            # --- If it's an image (JPG/PNG) ---
            elif file.filename.lower().endswith((".jpg", ".jpeg", ".png")):
                image = Image.open(file_path)
                resume_text = pytesseract.image_to_string(image)

            os.remove(file_path)  # cleanup temporary file

    # 2️⃣ If no file, use pasted text
    if not resume_text.strip():
        resume_text = request.form.get("resume_text", "")

    if not resume_text.strip():
        return render_template("index.html", prediction_text="Please upload or paste a resume!")

    # 3️⃣ Vectorize and predict
    X = vec.transform([resume_text])
    pred_idx = model.predict(X)[0]
    label = le.inverse_transform([pred_idx])[0]

    # 4️⃣ Top probabilities
    probs = None
    try:
        probs = model.predict_proba(X)[0]
    except Exception:
        pass

    if probs is not None:
        top_idx = probs.argsort()[::-1][:5]
        top_labels = [(le.inverse_transform([i])[0], float(probs[i]))
                      for i in top_idx]
    else:
        top_labels = []

    return render_template("index.html", prediction_text=label, top_labels=top_labels)


if __name__ == "__main__":
    app.run(debug=True)
