# Face Detection and Verification

A graduation project: a face verification system in Python that detects a face with OpenCV, recognizes the person, and uses that to authenticate a user or approve a payment. Users are kept in an SQLite database.

## What is inside

All project files are in the `FVS By ZeroMaster9` folder.

| Path | What it is |
| --- | --- |
| `FaceRecognition.ipynb` | Main notebook: face recognition class, database class, user authentication and payment authentication |
| `main.ipynb`, `2.ipynb` | Additional notebooks and experiments |
| `images/` | Sample face images used as the known faces |
| `model/face_detection_yunet_2023mar.onnx` | YuNet face detection model used by OpenCV |
| `ZeroMaster9 .doc` | Project report |

## Requirements

- Python 3.8 or later
- Jupyter Notebook or JupyterLab
- `opencv-python`, `numpy`, `pandas`, `matplotlib`

`2.ipynb` also uses `tensorflow`, `scikit-learn`, `seaborn`, `cryptography` and `Pillow`.

## Run it

1. Clone the repository and install the packages above with `pip install`.
2. Open `FVS By ZeroMaster9/FaceRecognition.ipynb` from inside that folder, so the `images` and `model` paths resolve.
3. Run the cells in order.

## Author

ZeroMaster9
