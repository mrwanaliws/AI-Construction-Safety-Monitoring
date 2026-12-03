
from pathlib import Path
import streamlit as st
import cv2

from pipeline import (
    load_models,
    process_video_v2,
    analyze_image,
)

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="AI Construction Safety",
    page_icon="🏗️",
    layout="wide",
)

st.title("🏗️ AI-Powered Construction Site Safety Monitoring")
st.caption("PPE Detection | Person Tracking | Near-Miss Detection | Fire & Smoke")

# =========================
# FOLDERS
# =========================

Path("uploads").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)
Path("events").mkdir(exist_ok=True)

# =========================
# LOAD MODELS
# =========================

@st.cache_resource
def get_models():
    return load_models()

# =========================
# SIDEBAR
# =========================

st.sidebar.title("Safety Monitoring")
page = st.sidebar.radio(
    "Choose Analysis",
    ["Image Analysis", "Video Analysis"],
)

# =========================
# IMAGE ANALYSIS
# =========================

if page == "Image Analysis":

    st.header("🖼️ Construction Site Image Analysis")
    st.write("Upload an image to detect workers, PPE violations, machinery and fire/smoke.")

    uploaded_image = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png"],
        key="image_upload",
    )

    if uploaded_image is not None:

        st.image(
            uploaded_image,
            caption="Uploaded Image",
            use_container_width=True,
        )

        if st.button("Analyze Image", type="primary"):

            image_path = Path("uploads") / uploaded_image.name

            with open(image_path, "wb") as file:
                file.write(uploaded_image.getbuffer())

            try:
                with st.spinner("Loading AI models..."):
                    ppe_model, coco_model, fire_model = get_models()

                with st.spinner("Analyzing image..."):
                    result = analyze_image(
                        image_path,
                        ppe_model=ppe_model,
                        coco_model=coco_model,
                        fire_model=fire_model,
                    )

                st.success("Image analysis completed!")

                st.subheader("Detection Results")

                annotated = cv2.cvtColor(
                    result["annotated_image"],
                    cv2.COLOR_BGR2RGB,
                )

                st.image(
                    annotated,
                    caption="AI Detection Output",
                    use_container_width=True,
                )

                # Person results
                st.subheader("👷 Worker PPE Status")

                rows = []

                for index, person in enumerate(result["persons"], start=1):
                    ppe = person.get("ppe", {})

                    rows.append({
                        "Person": index,
                        "Hardhat": ppe.get("Hardhat", {}).get("status", "unknown"),
                        "Safety Vest": ppe.get("Vest", {}).get("status", "unknown"),
                        "Mask": ppe.get("Mask", {}).get("status", "unknown"),
                    })

                st.dataframe(rows, use_container_width=True)

                # Equipment
                st.subheader("🚜 Machinery & Vehicles")

                st.write(
                    f"Detected objects: {len(result['objects'])}"
                )

                if result["objects"]:
                    st.dataframe(
                        [
                            {
                                "Object": obj["name"],
                                "Confidence": round(obj["conf"], 3),
                            }
                            for obj in result["objects"]
                        ],
                        use_container_width=True,
                    )

                # Fire and smoke
                st.subheader("🔥 Fire & Smoke")

                fire_items = result["fire_detections"]

                if fire_items:
                    st.warning("Fire or smoke detections found.")

                    st.dataframe([
                        {
                            "Class": item["name"],
                            "Confidence": round(item["conf"], 3),
                        }
                        for item in fire_items
                    ])
                elif fire_model is None:
                    st.info("Fire/smoke model is not installed.")
                else:
                    st.success("No fire or smoke detections in this image.")

            except Exception as error:
                st.error(f"Image analysis failed: {error}")


# =========================
# VIDEO ANALYSIS
# =========================

elif page == "Video Analysis":

    st.header("🎥 Construction Site Video Analysis")
    st.write("Upload a video to run PPE detection, tracking and risk analysis.")

    uploaded_video = st.file_uploader(
        "Upload Video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload",
    )

    max_seconds = st.number_input(
        "Maximum processing duration in seconds (0 = full video)",
        min_value=0,
        value=0,
        step=5,
    )

    if uploaded_video is not None:

        st.video(uploaded_video)

        if st.button("Analyze Video", type="primary"):

            video_path = Path("uploads") / uploaded_video.name
            output_path = Path("outputs") / "processed_video.mp4"

            with open(video_path, "wb") as file:
                file.write(uploaded_video.getbuffer())

            try:
                with st.spinner("Loading AI models..."):
                    ppe_model, coco_model, fire_model = get_models()

                progress = st.progress(0)

                def update_progress(value):
                    progress.progress(
                        min(int(value * 100), 100)
                    )

                with st.spinner("Processing video... Please wait."):

                    person_summary, object_summary, risk_engine, events = (
                        process_video_v2(
                            path=video_path,
                            out_path=output_path,
                            max_sec=max_seconds,
                            zones=[],
                            events_dir="events",
                            ppe_model=ppe_model,
                            coco_model=coco_model,
                            fire_model=fire_model,
                            progress_callback=update_progress,
                        )
                    )

                st.success("Video processing completed!")

                st.subheader("🎬 Processed Video")

                st.video(str(output_path))

                with open(output_path, "rb") as file:
                    st.download_button(
                        "Download Processed Video",
                        data=file.read(),
                        file_name="processed_video.mp4",
                        mime="video/mp4",
                    )

                st.divider()

                st.subheader("👷 Person Tracking Summary")
                st.dataframe(
                    person_summary,
                    use_container_width=True,
                )

                st.subheader("🚜 Object Tracking Summary")
                st.dataframe(
                    object_summary,
                    use_container_width=True,
                )

                st.subheader("⚠️ Risk Events")
                st.dataframe(
                    events,
                    use_container_width=True,
                )

                if not events.empty:
                    st.warning(
                        f"Detected {len(events)} risk events."
                    )
                else:
                    st.success("No qualifying risk events were recorded.")

                st.download_button(
                    "Download Risk Events CSV",
                    data=events.to_csv(index=False).encode("utf-8"),
                    file_name="risk_events.csv",
                    mime="text/csv",
                )

                st.download_button(
                    "Download Person Summary CSV",
                    data=person_summary.to_csv(index=False).encode("utf-8"),
                    file_name="person_summary.csv",
                    mime="text/csv",
                )

            except Exception as error:
                st.error(f"Video processing failed: {error}")

# =========================
# FOOTER
# =========================

st.sidebar.divider()
st.sidebar.caption("DEPI Graduation Project")
st.sidebar.caption("AI Construction Site Safety Monitoring")
