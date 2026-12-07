# Face Detection and Verification

A graduation project: a face verification system in Python that detects a face with OpenCV (YuNet), recognizes the person (SFace) and uses that to authenticate a user or approve a payment. An attendance mode logs recognized people in an SQLite database.

**Live demo:** [facedetectionandverification.streamlit.app](https://facedetectionandverification-4uidejer9ymba5jqvkszhr.streamlit.app/). Upload a photo and see the closest of the 77 registered faces.

## Files

All project files are in the `face-verification` folder.

| Path | What it is |
| --- | --- |
| `FaceRecognition.ipynb` | Main notebook: face recognition class, database class, user authentication, payment authentication and webcam attendance |
| `download_models.py` | Downloads the SFace recognition model, which is not stored in the repository |
| `images/` | 77 face images used as the registered people (the file name is the person's name) |
| `model/face_detection_yunet_2023mar.onnx` | YuNet face detection model |
| `prepare_dataset.py` | Downloads a small slice of the public LFW face dataset into `Dataset/<person>/<photo>.jpg` |
| `app.py` | Streamlit page: upload a photo and see the closest registered face, with its distance |
| `requirements.txt` | The three packages `app.py` needs |
| `main.ipynb` | Dataset cleaning (duplicates, outliers), augmentation and a first model |
| `2.ipynb` | Face verification with a VGG16 cell and an InceptionResNetV2 cell |

## Run it

```bash
pip install opencv-python numpy pandas matplotlib
cd "face-verification"
python download_models.py
```

`images/ZeroMaster9.png` is a copy of one of the sample faces, used as the demo identity for the authentication cells. It is not a photo of the account owner.

Put a photo of a face next to the notebook as `testimage.png`, open `FaceRecognition.ipynb` from that folder and run the cells in order. Do not run the "Number of Images per Person" cell on images you want to keep: it deletes files whose names end in a number (duplicates of the same person).

The attendance cell opens your webcam (`cv2.VideoCapture(0)`).

## Demo app (Streamlit)

`app.py` at the repository root is a small web page: upload a photo, YuNet finds the face, SFace turns it into numbers, and the numbers are compared with the 77 registered faces in `face-verification/images`. The page shows the closest registered face and the distance to it (1 minus the cosine similarity). Above a distance of 0.637, which is a similarity of 0.363, it reports Unknown instead.

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the SFace model (about 37 MB) into `face-verification/model/`, because that file is not stored in the repository. The models load and the 77 faces are measured once per server process, which takes about two seconds; after that a photo is answered in about 0.01 seconds.

It is already running at [facedetectionandverification.streamlit.app](https://facedetectionandverification-4uidejer9ymba5jqvkszhr.streamlit.app/).

To deploy it on Streamlit Community Cloud: create an app from this repository, set `app.py` as the entry point, and use the default Python version. No secrets or extra settings are needed.

`images/ZeroMaster9.png` is a byte-identical copy of `images/Bill Gates.png`, so the app skips it and compares against 77 distinct faces.

## What you get

Requires Python 3.10 or later and OpenCV (SFace model from `download_models.py`). A webcam is only needed for the live attendance cell.

- All 77 registered images produce face features.
- With `Bill Gates.png` as the test image the notebook prints "Access granted to Bill Gates". `images/Brad Pitt.png` is recognised as Brad Pitt. An all-black image gives "Unknown".
- The attendance database code writes and reads back a row.

## Dataset notebooks (`main.ipynb`, `2.ipynb`)

Requires TensorFlow 2.x, scikit-learn, pillow, cryptography, pandas, seaborn, matplotlib and opencv-python.

```bash
cd "face-verification"
python prepare_dataset.py
```

This creates `Dataset/` with 5 people and 60 photos each (300 jpgs). To use your own faces, put one folder per person in `Dataset/` with `.jpg` photos instead. Then run the notebook cells in order.

- `main.ipynb` cleans the dataset (it found 0 duplicates and 0 outliers on the LFW slice), augments it and trains a classifier.
- `2.ipynb` verifies one target person (`TARGET_PERSON`, default Colin Powell). The backbone is frozen and its features are computed once; a small dense head (512/256 units) is trained on those features with augmented copies and class weights. Each cell scores a held-out photo between 0 and 1 and accepts it above 0.5.

Results of one full run of `2.ipynb` on 60 held-out photos (12 of Colin Powell, 48 of other people). Training is not seeded, so numbers change a little between runs.

| Backbone | Accuracy (always "no" = 0.800) | Precision | Recall | AUC | Mean score, Colin Powell | Mean score, others |
| --- | --- | --- | --- | --- | --- | --- |
| VGG16 | 0.883 | 1.000 | 0.417 | 0.991 | 0.417 | 0.000 |
| InceptionResNetV2 | 0.833 | 0.625 | 0.417 | 0.793 | 0.421 | 0.108 |

Earlier runs of the same cells gave VGG16 accuracy 0.933 and AUC 0.986 (mean score 0.772 for Colin Powell, 0.021 for others) and InceptionResNetV2 accuracy 0.900 and AUC 0.880. With only 12 photos of the target, expect this spread.

The GUI part of `2.ipynb` only opens when a display is available.

## Notes on the code

- The recognition model file `model/face_recognizer_fast.onnx` was missing, so the notebook stopped at the first cell that creates the recognizer. `download_models.py` fetches it.
- A missing `testimage.png` made every check end in "Access denied" without saying why. The notebook now stops with a clear message.

## License

MIT. See `LICENSE`.
