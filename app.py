import os
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
YOLO_CONFIG_DIR = APP_DIR / ".ultralytics"
YOLO_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_DIR))

try:
    from ultralytics import YOLO
except ModuleNotFoundError:
    st.error(
        "Missing dependency: ultralytics. This project should be run from a "
        "Python 3.11 virtual environment with the packages in requirements.txt installed."
    )
    st.code(
        "python3.11 -m venv .venv\n"
        "source .venv/bin/activate\n"
        "python -m pip install --upgrade pip\n"
        "python -m pip install -r requirements.txt\n"
        "streamlit run app.py"
    )
    st.stop()

# ------------------ LOAD MODEL ------------------
MODEL_PATH = APP_DIR / "best.pt"


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return YOLO(str(MODEL_PATH))


try:
    model = load_model()
except Exception as exc:
    st.error(f"Unable to load the YOLO model: {exc}")
    st.stop()

# Carnivore list
carnivores = ["Lion", "Tiger", "Leopard", "Cheetah", "Fox"]

# ------------------ SESSION STATE ------------------
if "result_img" not in st.session_state:
    st.session_state.result_img = None

if "carnivore_count" not in st.session_state:
    st.session_state.carnivore_count = 0

if "total_count" not in st.session_state:
    st.session_state.total_count = 0

# ------------------ DETECTION FUNCTION ------------------
def detect_animals(image):

    results = model(image)[0]

    carnivore_count = 0
    total_animals = 0

    for box in results.boxes:

        total_animals += 1

        cls = int(box.cls[0])
        label = results.names[cls]

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        if label in carnivores:
            color = (0, 0, 255)   # RED
            carnivore_count += 1
        else:
            color = (0, 255, 0)   # GREEN

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            image,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    return image, carnivore_count, total_animals


# ------------------ UI ------------------
st.title("Animal Detection System")
st.write("Detect animals, classify species, and highlight carnivores")

# Sidebar
st.sidebar.header("Settings")
st.sidebar.write("Model: YOLOv8")

# ------------------ IMAGE UPLOAD ------------------
st.header("Upload Image")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    st.image(image, caption="Uploaded Image", channels="BGR")

    if st.button("Run Detection", type="primary"):

        with st.spinner("Processing..."):

            try:
                result_img, carn_count, total_count = detect_animals(image.copy())

                st.session_state.result_img = result_img
                st.session_state.carnivore_count = carn_count
                st.session_state.total_count = total_count

            except Exception as e:
                st.error(f"Error: {e}")

# ------------------ RESULT DISPLAY ------------------
if st.session_state.result_img is not None:

    st.subheader("Detection Result")

    st.image(st.session_state.result_img, channels="BGR")

    st.metric("Total Animals Detected", st.session_state.total_count)
    st.metric("Carnivores Detected", st.session_state.carnivore_count)

    if st.session_state.carnivore_count > 0:
        st.warning(f"{st.session_state.carnivore_count} carnivore(s) detected!")
    else:
        st.success("No carnivores detected")

# ------------------ FOOTER ------------------
st.markdown("*Animal Detection System | YOLOv8 + Carnivore Highlighting*")
