# Face Detection and Verification

A face recognition system for attendance. A camera frame goes in, faces are detected with OpenCV (YuNet), each face is compared with the people enrolled in the system (SFace), and a match is recorded as present with the time. It is meant as a replacement for fingerprint attendance in a company or a university: nothing to touch, nothing to lose, and a person can be recognised from a few metres away.

**Live demo:** [facedetectionandverification-4uidejer9ymba5jqvkszhr.streamlit.app](https://facedetectionandverification-4uidejer9ymba5jqvkszhr.streamlit.app/). Enrol a face, capture a frame, and watch the attendance list fill up.

## What it does

- Detects every face in a frame, not just one, so a queue of people can be marked in a single capture.
- Turns each face into an embedding and compares it with the enrolled people. A face that matches nobody is reported as Unknown and not recorded.
- Records attendance as name, date and time, then shows who is present and who is still missing.
- The notebooks in `face-verification/` also demonstrate the same recognition used to approve a payment, and an earlier comparison of VGG16 and InceptionResNetV2 for verifying one person.

## How attendance is recorded

1. **Enrol.** A name and one photo. The photo is turned into an embedding and kept for the session.
2. **Capture.** A frame from the browser camera, or an uploaded photo, is passed to YuNet.
3. **Match.** Every detected face is compared with the enrolled embeddings by cosine similarity. OpenCV's recommended threshold for SFace is 0.363; below it the face is Unknown.
4. **Log.** The first time an enrolled person appears in a session, their name and the time are written to today's list. Seeing them again the same session does not add a second row.
5. **Report.** The page shows today's attendance, how many of the enrolled people are present, and who is missing.

The demo keeps the roster and the attendance list in the browser session. Nothing is written to a database and no biometric data is stored on the server.

## Stack

- **OpenCV**: YuNet (`face_detection_yunet_2023mar.onnx`) for detection, SFace (`face_recognizer_fast.onnx`) for the embeddings.
- **Streamlit** for the demo page.
- **Python**: numpy for the embeddings and the comparison.
- The notebooks add pandas, matplotlib and SQLite for the attendance example, and TensorFlow for the VGG16 and InceptionResNetV2 cells.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the SFace model (about 37 MB) into `face-verification/model/`, because that file is not stored in the repository. The models load and the six sample faces are measured once per server process, which takes about two seconds.

To deploy it on Streamlit Community Cloud: create an app from this repository, set `app.py` as the entry point, and use the default Python version. No secrets or extra settings are needed.

The six faces the demo starts with come from `face-verification/images/`: Bill Gates, Brad Pitt, Emma Thompson, Tom Cruise, Natalie Portman and Roger Federer. Upload one of those images as a frame and it is marked present, which makes the demo easy to try.

## Files

| Path | What it is |
| --- | --- |
| `app.py` | Attendance demo: enrol a face, capture a frame, see today's attendance |
| `requirements.txt` | The three packages the demo needs |
| `FaceRecognition.ipynb` | Notebook version: recognition class, database class, user authentication, payment approval and webcam attendance |
| `download_models.py` | Downloads the SFace model, which is not stored in the repository |
| `images/` | 77 face images used as sample people (the file name is the person's name) |
| `model/face_detection_yunet_2023mar.onnx` | YuNet face detection model |
| `prepare_dataset.py` | Downloads a small slice of the public LFW face dataset into `Dataset/<person>/<photo>.jpg` |
| `main.ipynb` | Dataset cleaning (duplicates, outliers), augmentation and a first model |
| `2.ipynb` | Face verification with a VGG16 cell and an InceptionResNetV2 cell |

## The notebook version

```bash
pip install opencv-python numpy pandas matplotlib
cd "face-verification"
python download_models.py
```

`images/ZeroMaster9.png` is a copy of one of the sample faces, used as the demo identity for the authentication cells. It is not a photo of the account owner.

Put a photo of a face next to the notebook as `testimage.png`, open `FaceRecognition.ipynb` from that folder and run the cells in order. Do not run the "Number of Images per Person" cell on images you want to keep: it deletes files whose names end in a number (duplicates of the same person).

The attendance cell in the notebook opens your webcam (`cv2.VideoCapture(0)`) and writes to a local SQLite database, which is the part the Streamlit demo replaces with a session-only list.

- All 77 registered images produce face features.
- With `Bill Gates.png` as the test image the notebook prints "Access granted to Bill Gates". `images/Brad Pitt.png` is recognised as Brad Pitt. An all-black image gives "Unknown".
- The attendance database code writes and reads back a row.

## What this is not

The demo is the pipeline, not a product:

- No liveness check, so a printed photo held up to the camera would pass. A real system needs anti-spoofing.
- No consent flow, no encryption at rest, no audit trail, no administrator roles, no fallback for the person the model cannot match.
- Attendance lives in the session and disappears when it ends. A real deployment needs a database with a retention policy.
- The sample faces are LFW portraits. A photo taken at an angle, in poor light, or with the face small will often come back Unknown even for an enrolled person.
- The face set has look-alikes, so the similarity score is shown instead of hidden. A match is evidence of similarity, not proof of identity.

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

- The recognition model file `model/face_recognizer_fast.onnx` is not in the repository, so `download_models.py` fetches it, and the demo page fetches it on first run.
- A missing `testimage.png` made every check end in "Access denied" without saying why. The notebook now stops with a clear message.
- The demo compares against the people enrolled in the session, so the threshold and the roster are visible in the page instead of buried in a class.

## License

MIT. See `LICENSE`.
