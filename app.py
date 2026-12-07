"""Face match demo: upload a photo and see the closest face in the registered set.

Same models as FaceRecognition.ipynb: YuNet finds the face, SFace turns it into an
embedding, and the embedding is compared with the 77 registered faces in
face-verification/images. OpenCV only, no TensorFlow.

Run locally:

    pip install -r requirements.txt
    streamlit run app.py
"""

from pathlib import Path
import urllib.request

import cv2
import numpy as np
import streamlit as st

REPO_DIR = Path(__file__).resolve().parent
IMAGES_DIR = REPO_DIR / "face-verification" / "images"
MODEL_DIR = REPO_DIR / "face-verification" / "model"
DETECTOR_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_PATH = MODEL_DIR / "face_recognizer_fast.onnx"
RECOGNIZER_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_recognition_sface/face_recognition_sface_2021dec.onnx"
)

# OpenCV's recommended cosine threshold for SFace. A similarity below this is
# treated as Unknown rather than as the closest person.
SIMILARITY_THRESHOLD = 0.363
# YuNet score threshold. Lower than the notebook's 0.87 so phone photos still work.
DETECTION_THRESHOLD = 0.7
MAX_SIDE = 1000  # images larger than this are scaled down before detection


def ensure_recognizer_model() -> None:
    """Download the SFace model the first time it is needed."""
    if RECOGNIZER_PATH.exists():
        return
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(RECOGNIZER_URL, RECOGNIZER_PATH)


def to_bgr(image: np.ndarray) -> np.ndarray:
    """Make sure the image has three colour channels."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def shrink(image: np.ndarray) -> np.ndarray:
    """Scale big photos down so detection stays fast."""
    height, width = image.shape[:2]
    if max(height, width) <= MAX_SIDE:
        return image
    scale = MAX_SIDE / max(height, width)
    return cv2.resize(image, (0, 0), fx=scale, fy=scale)


def decode_upload(data: bytes) -> np.ndarray | None:
    """Turn uploaded bytes into a BGR image, or None if it is not an image."""
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    return image


def detect_faces(detector, image: np.ndarray) -> np.ndarray:
    """Return the faces YuNet found, as an array of rows."""
    height, width = image.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    if faces is None:
        return np.empty((0, 15), dtype=np.float32)
    return faces


def face_embedding(recognizer, image: np.ndarray, face) -> np.ndarray:
    """Align the face and return its 128-number embedding."""
    aligned = recognizer.alignCrop(image, face)
    feature = recognizer.feature(aligned)
    return feature.flatten()


def largest_face(faces: np.ndarray):
    """Pick the biggest face in the photo."""
    areas = faces[:, 2] * faces[:, 3]
    return faces[int(np.argmax(areas))]


def registered_face_paths() -> list[Path]:
    """The registered images, one per person.

    images/ZeroMaster9.png is a byte-identical copy of images/Bill Gates.png, so it
    is skipped and the set stays at 77 distinct faces.
    """
    return [
        path
        for path in sorted(IMAGES_DIR.glob("*.png"))
        if path.name != "ZeroMaster9.png"
    ]


@st.cache_resource(show_spinner=False)
def load_models():
    """Load YuNet and SFace once per server process."""
    ensure_recognizer_model()
    detector = cv2.FaceDetectorYN_create(str(DETECTOR_PATH), "", (0, 0))
    detector.setScoreThreshold(DETECTION_THRESHOLD)
    recognizer = cv2.FaceRecognizerSF_create(str(RECOGNIZER_PATH), "")
    return detector, recognizer


@st.cache_resource(show_spinner=False)
def load_registered_faces():
    """Compute the embeddings of the registered faces once per server process."""
    detector, recognizer = load_models()
    names: list[str] = []
    embeddings: list[np.ndarray] = []
    skipped: list[str] = []
    for path in registered_face_paths():
        image = cv2.imread(str(path))
        if image is None:
            skipped.append(path.name)
            continue
        image = shrink(to_bgr(image))
        faces = detect_faces(detector, image)
        if len(faces) == 0:
            skipped.append(path.name)
            continue
        names.append(path.stem)
        embeddings.append(face_embedding(recognizer, image, largest_face(faces)))
    matrix = np.vstack(embeddings) if embeddings else np.empty((0, 128), dtype=np.float32)
    return names, matrix, skipped


def match_face(embedding: np.ndarray, names: list[str], matrix: np.ndarray):
    """Compare one embedding with every registered face, best first."""
    if len(names) == 0:
        return []
    # SFace embeddings are not unit length, so normalise before the dot product.
    query = embedding / (np.linalg.norm(embedding) + 1e-10)
    library = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-10)
    similarities = library @ query
    order = np.argsort(-similarities)
    return [(names[i], float(similarities[i])) for i in order]


def draw_box(image: np.ndarray, face) -> np.ndarray:
    """Draw the detected face box on a copy of the image."""
    output = image.copy()
    x, y, w, h = [int(v) for v in face[:4]]
    cv2.rectangle(output, (x, y), (x + w, y + h), (0, 200, 0), 3)
    return cv2.cvtColor(output, cv2.COLOR_BGR2RGB)


def main() -> None:
    st.set_page_config(page_title="Face match demo", page_icon="🙂")
    st.title("Face match demo")
    st.write(
        "Upload a photo. YuNet finds the face, SFace turns it into a set of numbers, "
        "and those numbers are compared with the 77 registered faces in "
        "`face-verification/images`. The page shows the closest registered face and "
        "how close it is."
    )
    st.caption(
        "A close match is not proof of identity. The distance is 1 minus the cosine "
        f"similarity between the two faces; above {1 - SIMILARITY_THRESHOLD:.3f} the "
        "face is reported as Unknown."
    )

    with st.spinner("Loading models and computing the 77 registered faces..."):
        detector, recognizer = load_models()
        names, matrix, skipped = load_registered_faces()
    if skipped:
        st.caption("Skipped, no face found: " + ", ".join(skipped))

    uploaded = st.file_uploader("Photo", type=["jpg", "jpeg", "png", "webp", "bmp"])
    if uploaded is None:
        st.info(f"{len(names)} registered faces are ready. Upload a photo to compare.")
        return

    image = decode_upload(uploaded.getvalue())
    if image is None:
        st.error("That file is not an image this page can read.")
        return

    image = shrink(to_bgr(image))
    faces = detect_faces(detector, image)
    if len(faces) == 0:
        st.warning(
            "No face found in this photo. Use a photo where the face is large, "
            "front-facing and not too dark."
        )
        return

    face = largest_face(faces)
    if len(faces) > 1:
        st.caption(f"{len(faces)} faces in the photo, using the largest one.")

    st.image(draw_box(image, face), caption="Detected face", width=340)

    results = match_face(face_embedding(recognizer, image, face), names, matrix)
    if not results:
        st.error("No registered faces to compare against.")
        return

    best_name, best_similarity = results[0]
    distance = 1 - best_similarity
    is_match = best_similarity >= SIMILARITY_THRESHOLD

    st.subheader(f"Closest of the {len(names)} registered faces")
    name_col, distance_col, similarity_col = st.columns(3)
    name_col.metric("Closest face", best_name)
    distance_col.metric("Distance", f"{distance:.3f}")
    similarity_col.metric("Similarity", f"{best_similarity:.3f}")
    if is_match:
        st.success(
            f"{best_name} is the closest registered face. A close score is a similarity, "
            "not a confirmation of identity."
        )
    else:
        st.error("Unknown. No registered face is close enough to this one.")

    st.write("Closest five:")
    st.table(
        [
            {
                "Registered face": name,
                "Distance": f"{1 - similarity:.3f}",
                "Similarity": f"{similarity:.3f}",
            }
            for name, similarity in results[:5]
        ]
    )


if __name__ == "__main__":
    main()
