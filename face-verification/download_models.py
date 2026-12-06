"""Download the face recognition model that FaceRecognition.ipynb needs.

The face detection model is already in model/. The recognition model (SFace, about 37 MB)
is not stored in this repository. Run this once from this folder:

    python download_models.py
"""
import os
import urllib.request

URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
TARGET = os.path.join("model", "face_recognizer_fast.onnx")

os.makedirs("model", exist_ok=True)
if os.path.exists(TARGET):
    print(TARGET, "already exists")
else:
    print("Downloading", URL)
    urllib.request.urlretrieve(URL, TARGET)
    print("Saved", TARGET, os.path.getsize(TARGET), "bytes")
