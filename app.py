import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Near-Miss Safety Monitor", page_icon="🦺", layout="wide")
st.title("🦺 AI-Powered Construction Site Safety Monitoring")
st.caption("Prototype interface — connect the trained PPE weights to enable project-specific detection.")

@st.cache_resource
def load_models():
    ppe_path = os.getenv("PPE_MODEL_PATH", "weights/best.pt")
    if not Path(ppe_path).exists():
        return None, None, ppe_path
    ppe = YOLO(ppe_path)
    coco = YOLO(os.getenv("COCO_MODEL", "yolov8m.pt"))
    return ppe, coco, ppe_path

ppe_model, coco_model, ppe_path = load_models()

with st.sidebar:
    st.header("Model status")
    if ppe_model is None:
        st.error("PPE model weights not found.")
        st.code("weights/best.pt")
        st.caption("Place your trained best.pt file in weights/ or set PPE_MODEL_PATH.")
    else:
        st.success("PPE model loaded")
    st.info("Distance and TTC estimates require camera calibration. Treat alerts as prototype outputs, not certified safety decisions.")

tab_img, tab_vid, tab_about = st.tabs(["Image analysis", "Video analysis", "About"])

def infer_frame(frame_bgr, conf):
    results = ppe_model.predict(frame_bgr, conf=conf, imgsz=960, verbose=False)[0]
    annotated = results.plot()
    names = results.names
    counts = {}
    for box in results.boxes:
        label = names[int(box.cls)]
        counts[label] = counts.get(label, 0) + 1
    return annotated, counts

with tab_img:
    uploaded = st.file_uploader("Upload a construction-site image", type=["jpg", "jpeg", "png", "webp"])
    conf = st.slider("Detection confidence", 0.05, 0.95, 0.25, 0.05, key="img_conf")
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        st.image(image, caption="Original image", use_container_width=True)
        if st.button("Analyze image", type="primary"):
            if ppe_model is None:
                st.error(f"Add the trained PPE weights first. Expected path: {ppe_path}")
            else:
                with st.spinner("Running object detection..."):
                    annotated, counts = infer_frame(frame, conf)
                left, right = st.columns([2, 1])
                with left:
                    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Annotated result", use_container_width=True)
                with right:
                    st.subheader("Detection counts")
                    if counts:
                        for label, count in sorted(counts.items()):
                            st.metric(label, count)
                    else:
                        st.write("No detections at the selected confidence.")

with tab_vid:
    video = st.file_uploader("Upload a short video", type=["mp4", "mov", "avi", "mkv"], key="video")
    vconf = st.slider("Detection confidence", 0.05, 0.95, 0.25, 0.05, key="vid_conf")
    max_seconds = st.number_input("Maximum processing duration (seconds)", 1, 60, 10)
    if video and st.button("Process video", type="primary"):
        if ppe_model is None:
            st.error(f"Add the trained PPE weights first. Expected path: {ppe_path}")
        else:
            suffix = Path(video.name).suffix or ".mp4"
            with tempfile.TemporaryDirectory() as tmp:
                input_path = os.path.join(tmp, "input" + suffix)
                output_path = os.path.join(tmp, "annotated.mp4")
                Path(input_path).write_bytes(video.getvalue())
                cap = cv2.VideoCapture(input_path)
                fps = cap.get(cv2.CAP_PROP_FPS) or 25
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                limit = int(fps * max_seconds)
                processed = 0
                progress = st.progress(0)
                status = st.empty()
                try:
                    while processed < limit:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        annotated, _ = infer_frame(frame, vconf)
                        writer.write(annotated)
                        processed += 1
                        progress.progress(min(processed / max(limit, 1), 1.0))
                        status.write(f"Processed {processed} frames")
                finally:
                    cap.release()
                    writer.release()
                if processed:
                    st.video(Path(output_path).read_bytes())
                    st.download_button("Download annotated video", Path(output_path).read_bytes(),
                                       file_name="near_miss_annotated.mp4", mime="video/mp4")
                    st.caption(f"Processed {processed} frames. This starter currently displays model detections only; the full tracking/TTC/risk-event pipeline still needs to be connected.")
                else:
                    st.warning("No readable frames found in this video.")

with tab_about:
    st.markdown("""
    **Current implementation status**
    - Image and short-video upload interface.
    - YOLO inference using the project's trained PPE model when its weights are supplied.
    - Annotated output and detection counts.
    - Full near-miss tracking, equipment association, restricted zones, fire/smoke alerts, and event CSV export are not yet wired into this starter UI.

    **Important:** model weights and datasets were not included in the supplied source ZIP. The project notebook was originally structured for Kaggle paths. Before deployment, configure the model files and adapt inference for the hosting platform.
    """)
