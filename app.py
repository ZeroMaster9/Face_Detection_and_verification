"""Face attendance demo: enrol a face, then mark attendance from a camera frame.

A small demo of the pipeline behind the project: YuNet finds faces, SFace turns each
face into an embedding, and a face that matches an enrolled person is written to
today's attendance list with a timestamp.

Everything lives in this browser session. Nothing is written to disk and no
biometric data is stored anywhere.

Run locally:

    pip install -r requirements.txt
    streamlit run app.py
"""

from datetime import datetime
from pathlib import Path
import hashlib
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

# OpenCV's recommended cosine threshold for SFace. Below this a face is Unknown.
SIMILARITY_THRESHOLD = 0.363
DETECTION_THRESHOLD = 0.7
MAX_SIDE = 1000

# A few faces from the repository so the demo has a roster on first open.
SAMPLE_ROSTER = [
    "Bill Gates",
    "Brad Pitt",
    "Emma Thompson",
    "Tom Cruise",
    "Natalie Portman",
    "Roger Federer",
]


def ensure_recognizer_model() -> None:
    """Download the SFace model the first time it is needed."""
    if RECOGNIZER_PATH.exists():
        return
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(RECOGNIZER_URL, RECOGNIZER_PATH)


def to_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def shrink(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    if max(height, width) <= MAX_SIDE:
        return image
    scale = MAX_SIDE / max(height, width)
    return cv2.resize(image, (0, 0), fx=scale, fy=scale)


def decode_bytes(data: bytes) -> np.ndarray | None:
    buffer = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def prepare(image: np.ndarray) -> np.ndarray:
    """Colour channels sorted out and the image scaled down."""
    return shrink(to_bgr(image))


def detect_faces(detector, image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    if faces is None:
        return np.empty((0, 15), dtype=np.float32)
    return faces


def face_embedding(recognizer, image: np.ndarray, face) -> np.ndarray:
    aligned = recognizer.alignCrop(image, face)
    return recognizer.feature(aligned).flatten()


def largest_face(faces: np.ndarray):
    areas = faces[:, 2] * faces[:, 3]
    return faces[int(np.argmax(areas))]


def match_embedding(embedding: np.ndarray, roster: dict[str, np.ndarray]):
    """Best match in the roster, or (None, score) when nothing clears the threshold."""
    if not roster:
        return None, 0.0
    query = embedding / (np.linalg.norm(embedding) + 1e-10)
    names = list(roster)
    library = np.vstack([roster[n] for n in names])
    library = library / (np.linalg.norm(library, axis=1, keepdims=True) + 1e-10)
    scores = library @ query
    best = int(np.argmax(scores))
    score = float(scores[best])
    if score < SIMILARITY_THRESHOLD:
        return None, score
    return names[best], score


@st.cache_resource(show_spinner=False)
def load_models():
    """Load YuNet and SFace once per server process."""
    ensure_recognizer_model()
    detector = cv2.FaceDetectorYN_create(str(DETECTOR_PATH), "", (0, 0))
    detector.setScoreThreshold(DETECTION_THRESHOLD)
    recognizer = cv2.FaceRecognizerSF_create(str(RECOGNIZER_PATH), "")
    return detector, recognizer


@st.cache_resource(show_spinner=False)
def sample_embeddings(names: tuple[str, ...]):
    """Embeddings of the sample faces, computed once per server process."""
    detector, recognizer = load_models()
    out: dict[str, np.ndarray] = {}
    for name in names:
        path = IMAGES_DIR / f"{name}.png"
        image = cv2.imread(str(path))
        if image is None:
            continue
        image = prepare(image)
        faces = detect_faces(detector, image)
        if len(faces) == 0:
            continue
        out[name] = face_embedding(recognizer, image, largest_face(faces))
    return out


def init_session() -> None:
    if "roster" not in st.session_state:
        st.session_state.roster = dict(sample_embeddings(tuple(SAMPLE_ROSTER)))
    if "attendance" not in st.session_state:
        st.session_state.attendance = {}
    if "last_frame" not in st.session_state:
        st.session_state.last_frame = None


def reset_roster() -> None:
    st.session_state.roster = dict(sample_embeddings(tuple(SAMPLE_ROSTER)))
    st.session_state.attendance = {}
    st.session_state.last_frame = None


def enrol(name: str, image: np.ndarray) -> str:
    """Add one person to the roster. Returns a message for the page."""
    detector, recognizer = load_models()
    image = prepare(image)
    faces = detect_faces(detector, image)
    if len(faces) == 0:
        return "No face found in that photo. Use a clear, front-facing photo."
    embedding = face_embedding(recognizer, image, largest_face(faces))
    st.session_state.roster[name] = embedding
    return f"{name} is enrolled."


def process_frame(image: np.ndarray):
    """Detect and match every face in the frame, and log the ones that are enrolled."""
    detector, recognizer = load_models()
    image = prepare(image)
    faces = detect_faces(detector, image)
    if len(faces) == 0:
        return image, [], 0

    results = []
    for face in faces:
        embedding = face_embedding(recognizer, image, face)
        name, score = match_embedding(embedding, st.session_state.roster)
        results.append({"name": name, "score": score, "box": [int(v) for v in face[:4]]})
        if name is not None and name not in st.session_state.attendance:
            st.session_state.attendance[name] = datetime.now()
    return image, results, len(faces)


def draw_results(image: np.ndarray, results: list[dict]) -> np.ndarray:
    output = image.copy()
    for item in results:
        x, y, w, h = item["box"]
        known = item["name"] is not None
        colour = (0, 170, 0) if known else (0, 0, 200)
        cv2.rectangle(output, (x, y), (x + w, y + h), colour, 3)
        label = f"{item['name']} {item['score']:.2f}" if known else "Unknown"
        font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        (text_w, text_h), _ = cv2.getTextSize(label, font, scale, thickness)
        top = y - text_h - 10 if y - text_h - 10 > 0 else min(y + h + 4, output.shape[0] - text_h - 8)
        cv2.rectangle(output, (x, top), (x + text_w + 8, top + text_h + 8), colour, -1)
        cv2.putText(output, label, (x + 4, top + text_h + 2), font, scale, (255, 255, 255), thickness)
    return cv2.cvtColor(output, cv2.COLOR_BGR2RGB)


def frame_from_input(uploaded, camera):
    """Turn whichever input the user gave us into an image, and say which one it was."""
    if camera is not None:
        data = camera.getvalue()
        return decode_bytes(data), "camera"
    if uploaded is not None:
        return decode_bytes(uploaded.getvalue()), "upload"
    return None, None


def main() -> None:
    st.set_page_config(page_title="Face attendance demo", page_icon="🪪", layout="wide")
    init_session()

    st.title("Face attendance demo")
    st.write(
        "Enrol a face, then mark attendance from a camera frame. YuNet finds the faces, "
        "SFace compares each one with the people enrolled below, and a match is written "
        "to today's list with the time. Faces that are not enrolled are reported as Unknown."
    )
    st.warning(
        "This is a demo of the pipeline, not a production attendance system. The roster "
        "and the attendance list live in this browser session only: nothing is written to "
        "a database and no biometric data is stored on the server. A real deployment needs "
        "consent, encryption at rest, an audit trail and a human fallback."
    )

    with st.sidebar:
        st.header("Session")
        st.caption(f"{len(st.session_state.roster)} people enrolled, "
                   f"{len(st.session_state.attendance)} marked present today.")
        if st.button("Clear attendance"):
            st.session_state.attendance = {}
            st.session_state.last_frame = None
            st.rerun()
        if st.button("Reset roster to the sample faces"):
            reset_roster()
            st.rerun()

    left, right = st.columns(2)

    with left:
        st.subheader("1. Enrol a face")
        st.caption("Name and one photo. The photo is turned into an embedding for this session.")
        name = st.text_input("Name", key="enrol_name")
        enrol_tab_camera, enrol_tab_upload = st.tabs(["Camera", "Upload a photo"])
        with enrol_tab_camera:
            enrol_camera = st.camera_input("Take a photo", key="enrol_camera")
        with enrol_tab_upload:
            enrol_upload = st.file_uploader(
                "Photo", type=["jpg", "jpeg", "png", "webp", "bmp"], key="enrol_file"
            )
        if st.button("Enrol", type="primary"):
            image, _ = frame_from_input(enrol_upload, enrol_camera)
            if not name.strip():
                st.error("Give the person a name first.")
            elif image is None:
                st.error("Add a photo or take one with the camera.")
            else:
                st.success(enrol(name.strip(), image))
                st.rerun()

        st.write("**Enrolled now**")
        st.caption(", ".join(sorted(st.session_state.roster)) or "Nobody yet.")

    with right:
        st.subheader("2. Mark attendance")
        st.caption("Capture a frame from the camera, or upload one. Every enrolled face in "
                   "the frame is logged once.")
        mark_tab_camera, mark_tab_upload = st.tabs(["Camera", "Upload a frame"])
        with mark_tab_camera:
            mark_camera = st.camera_input("Take a photo", key="mark_camera")
        with mark_tab_upload:
            mark_upload = st.file_uploader(
                "Frame", type=["jpg", "jpeg", "png", "webp", "bmp"], key="mark_file"
            )
        image, source = frame_from_input(mark_upload, mark_camera)

        if image is not None:
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            if digest != st.session_state.last_frame:
                st.session_state.last_frame = digest
                prepared, results, face_count = process_frame(image)
                st.session_state["last_results"] = (prepared, results, face_count)
            if "last_results" in st.session_state:
                prepared, results, face_count = st.session_state["last_results"]
                if face_count == 0:
                    st.warning("No face in this frame. Move closer and face the camera.")
                else:
                    st.image(draw_results(prepared, results), caption=f"{face_count} face(s) in the frame", width=380)
                    for item in results:
                        if item["name"] is None:
                            st.error(f"Unknown face (best similarity {item['score']:.3f}). Not logged.")
                        else:
                            st.success(f"{item['name']} marked present (similarity {item['score']:.3f}).")

    st.divider()
    st.subheader("3. Today")
    today = datetime.now().strftime("%Y-%m-%d")
    attendance = st.session_state.attendance
    roster_names = sorted(st.session_state.roster)

    if attendance:
        rows = [
            {"Name": person, "Status": "Present", "Time": when.strftime("%H:%M:%S")}
            for person, when in sorted(attendance.items(), key=lambda kv: kv[1])
        ]
        st.dataframe(rows, width="stretch", hide_index=True)
    else:
        st.info("Nobody marked present yet today.")

    present = set(attendance)
    missing = [n for n in roster_names if n not in present]
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Enrolled", len(roster_names))
    col_b.metric("Present today", len(present))
    col_c.metric("Missing", len(missing))
    if missing:
        st.write("**Not marked yet:** " + ", ".join(missing))
    elif roster_names:
        st.write("**Everyone enrolled is marked present.**")
    st.caption(f"Date {today}. Attendance is not saved anywhere; it is gone when the session ends.")


if __name__ == "__main__":
    main()
