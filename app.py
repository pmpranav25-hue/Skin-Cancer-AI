
from flask import Flask, render_template, request
import os
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

app = Flask(__name__)

# ----------------------------
# Upload Folder
# ----------------------------
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ----------------------------
# Load AI Model
# ----------------------------
MODEL_PATH = "best_skin_cancer_model.keras"
model = load_model(MODEL_PATH)

# ----------------------------
# Class Names
# ----------------------------
class_names = [
    "Actinic Keratosis",
    "Basal Cell Carcinoma",
    "Melanoma",
    "Melanocytic Nevus"
]

# ----------------------------
# Home Page
# ----------------------------
@app.route("/")
def home():
    return render_template("index.html")

# ----------------------------
# Prediction
# ----------------------------
@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return "No image uploaded"

    file = request.files["image"]

    if file.filename == "":
        return "No selected file"

    # Save uploaded image
    filename = file.filename
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    # Load image
    img = image.load_img(filepath, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    # Predict
    prediction = model.predict(img_array, verbose=0)

    index = np.argmax(prediction)
    disease = class_names[index]
    confidence = round(float(np.max(prediction)) * 100, 2)

    return render_template(
        "result.html",
        image=filename,
        prediction=disease,
        confidence=confidence
    )

# ----------------------------
# Run Flask
# ----------------------------
if __name__ == "__main__":
    app.run(debug=True)
