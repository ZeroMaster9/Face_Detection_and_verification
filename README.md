# Face Detection and Verification

A graduation project: a face verification system in Python that detects a face with OpenCV (YuNet), recognizes the person (SFace) and uses that to authenticate a user or approve a payment. An attendance mode logs recognized people in an SQLite database.

## Files

All project files are in the `FVS By Ahmed Ramie` folder.

| Path | What it is |
| --- | --- |
| `FaceRecognition.ipynb` | Main notebook: face recognition class, database class, user authentication, payment authentication and webcam attendance |
| `download_models.py` | Downloads the SFace recognition model, which is not stored in the repository |
| `images/` | 77 face images used as the registered people (the file name is the person's name) |
| `model/face_detection_yunet_2023mar.onnx` | YuNet face detection model |
| `main.ipynb`, `2.ipynb` | Dataset cleaning and a VGG16 experiment (see "Cannot run" below) |
| `Ahmed 217380.doc` | Project report |

## Run it

```bash
pip install opencv-python numpy pandas matplotlib
cd "FVS By Ahmed Ramie"
python download_models.py
```

Put a photo of a face next to the notebook as `testimage.png`, open `FaceRecognition.ipynb` from that folder and run the cells in order. Do not run the "Number of Images per Person" cell on images you want to keep: it deletes files whose names end in a number (duplicates of the same person).

The attendance cell opens your webcam (`cv2.VideoCapture(0)`).

## Tested

Run on a machine without a webcam, with Python 3.10 and OpenCV 5.1, using the downloaded SFace model:

- The notebook's classes and cells ran with no errors.
- All 77 registered images produced face features.
- Using `Bill Gates.png` as the test image gave "Access granted to Bill Gates". `images/Brad Pitt.png` was recognized as Brad Pitt. An all-black image gave "Unknown".
- The attendance database code wrote and read back a row.

Not tested: the live webcam attendance cell, since there is no camera there.

## Cannot run

`main.ipynb` and `2.ipynb` read a `Dataset` folder of `.jpg` images that is not in this repository, and need extra packages (`imgaug`, TensorFlow). They cannot run as is.

## Fixed

- The recognition model file `model/face_recognizer_fast.onnx` was missing, so the notebook stopped at the first cell that creates the recognizer. `download_models.py` fetches it.
- A missing `testimage.png` made every check end in "Access denied" without saying why. The notebook now stops with a clear message.

## Author

Ahmed Ramie

## License

MIT. See `LICENSE`.
