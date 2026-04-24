from flask import Flask, render_template, request
import pickle
import string
import os

import pdfplumber
import docx
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
import cv2
from PIL import Image

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load model
with open("../model/model.pkl", "rb") as f:
    model = pickle.load(f)

# Load vectorizer
with open("../model/vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)


def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text


# -------- TEXT EXTRACTION FUNCTIONS --------

def extract_pdf_text(path):
    text = ""
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text += page.extract_text()
    return text


def extract_docx_text(path):
    doc = docx.Document(path)
    text = ""
    for para in doc.paragraphs:
        text += para.text
    return text


def extract_txt_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def extract_image_text(path):
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    text = pytesseract.image_to_string(gray)
    return text


# -------- PREDICTION FUNCTION --------

def predict_document(text):
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    prediction = model.predict(vectorized)

    if prediction[0] == 1:
        return "Legal Document"
    else:
        return "Non-Legal Document"


# -------- ROUTE --------

@app.route("/", methods=["GET", "POST"])
def home():

    result = None

    if request.method == "POST":

        # Text input
        user_text = request.form.get("document_text")

        if user_text and user_text.strip() != "":
            result = predict_document(user_text)

        # File upload
        if "file" in request.files:

            file = request.files["file"]

            if file.filename != "":

                path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
                file.save(path)

                ext = file.filename.split(".")[-1].lower()

                extracted_text = ""

                if ext == "pdf":
                    extracted_text = extract_pdf_text(path)

                elif ext == "docx":
                    extracted_text = extract_docx_text(path)

                elif ext == "txt":
                    extracted_text = extract_txt_text(path)

                elif ext in ["jpg", "png", "jpeg"]:
                    extracted_text = extract_image_text(path)

                if extracted_text != "":
                    result = predict_document(extracted_text)

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)