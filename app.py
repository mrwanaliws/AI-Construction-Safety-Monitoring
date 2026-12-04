
from pathlib import Path
import tempfile
import os

import cv2
import pandas as pd
import streamlit as st
from PIL import Image

import pipeline


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Construction Safety Monitoring & Nearmiss Detection",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. UI DESIGN
# ============================================================


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Montserrat:wght@600;700;800&family=Inter:wght@400;500;600&family=Cairo:wght@400;500;600;700&display=swap');

/* ===== Design tokens ===== */
:root {
    --bg:            #0B0E14;   /* page background */
    --bg-2:          #0F131B;   /* sidebar / header */
    --surface:       #141922;   /* cards */
    --surface-2:     #F25C05;   /* inputs / hover */
    --border:        #F25C05;
    --text:          #E6E9EF;   /* main text */
    --text-strong:   #FFFFFF;   /* titles / values */
    --text-muted:    #F25C05;   /* labels / captions */
    --accent:        #F25C05;   /* orange (change to #F5B50A for amber) */
    --accent-hover:  #FF7A2B;
    --accent-soft:   rgba(242, 92, 5, 0.12);
    --ok:            #22C55E;
    --warn:          #F59E0B;
    --danger:        #EF4444;
    --radius:        14px;
    --shadow:        0 8px 24px rgba(0, 0, 0, 0.35);
}

/* ===== Base ===== */
html, body, .stApp, [data-testid="stAppViewContainer"] {
    font-family: 'Inter', 'Cairo', sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
}

[data-testid="stHeader"] { background: transparent; }

.stApp p, .stApp li, .stApp label, .stApp span, .stMarkdown {
    color: var(--text);
}

h1, h2, h3, h4 {
    font-family: 'Montserrat', 'Cairo', sans-serif;
    color: var(--text-strong);
    font-weight: 700;
    letter-spacing: 0.01em;
}

/* ===== Sidebar ===== */
[data-testid="stSidebar"] {
    background: var(--bg-2);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text); }

/* ===== Titles ===== */
.main-title {
    font-family: 'Montserrat', 'Cairo', sans-serif;
    font-size: 34px;
    font-weight: 800;
    color: var(--text-strong);
    margin-bottom: 6px;
}

.subtitle {
    color: var(--text-muted);
    font-size: 15px;
    margin-bottom: 26px;
}

.section-title {
    font-family: 'Montserrat', 'Cairo', sans-serif;
    font-size: 20px;
    font-weight: 700;
    color: var(--text-strong);
    margin: 26px 0 14px;
    border-left: 3px solid var(--accent);
    padding-left: 12px;
}

/* ===== Cards ===== */
.info-card {
    background: var(--surface);
    padding: 22px;
    border-radius: var(--radius);
    border: 1px solid var(--border);
    margin-bottom: 14px;
    box-shadow: var(--shadow);
}

.info-label {
    color: var(--text-muted) !important;
    font-size: 13px;
    font-weight: 500;
}

.info-value {
    color: var(--text-strong) !important;
    font-family: 'Montserrat', 'Cairo', sans-serif;
    font-size: 28px;
    font-weight: 700;
}

.info-card h1, .info-card h2, .info-card h3, .info-card h4,
.info-card p, .info-card span, .info-card strong {
    color: var(--text-strong) !important;
}

/* ===== Metrics ===== */
[data-testid="stMetric"] {
    background: var(--surface);
    padding: 16px 18px;
    border-radius: var(--radius);
    border: 1px solid var(--border);
    box-shadow: var(--shadow);
}
[data-testid="stMetricLabel"],
[data-testid="stMetric"] label { color: var(--text-muted) !important; }
[data-testid="stMetricValue"],
[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: var(--text-strong) !important;
    font-weight: 700;
}

/* ===== Status ===== */
.status-safe    { color: var(--ok) !important;     font-weight: 600; }
.status-warning { color: var(--warn) !important;   font-weight: 600; }
.status-danger  { color: var(--danger) !important; font-weight: 600; }

/* ===== Buttons ===== */
div.stButton > button {
    background: var(--accent);
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    min-height: 44px;
    transition: background 0.15s ease;
}
div.stButton > button:hover {
    background: var(--accent-hover);
    color: #FFFFFF;
    border: none;
}
div.stButton > button:focus-visible {
    outline: 2px solid #FFFFFF;
    outline-offset: 2px;
}

/* ===== Inputs ===== */
[data-baseweb="input"], [data-baseweb="select"] > div, textarea,
[data-testid="stNumberInput"] input, [data-testid="stTextInput"] input {background: var(--surface-2) !important;
    border-radius: 10px !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
}
[data-baseweb="popover"] ul, [data-baseweb="menu"] {
    background: var(--surface-2) !important;
    color: var(--text) !important;
}

/* ===== File uploader ===== */
[data-testid="stFileUploader"] {
    background: var(--accent-soft);
    border: 1px dashed var(--accent);
    border-radius: var(--radius);
    padding: 12px;
}
[data-testid="stFileUploader"] section { background: transparent; }
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span { color: var(--text-muted) !important; }

/* ===== Progress bar ===== */
[data-testid="stProgressBar"] > div { background: var(--surface-2); }
[data-testid="stProgressBar"] > div > div { background: var(--accent); }

/* ===== Tabs ===== */
button[data-baseweb="tab"] { color: var(--text-muted); font-weight: 500; }
button[data-baseweb="tab"][aria-selected="true"] { color: var(--text-strong); }
[data-baseweb="tab-highlight"] { background: var(--accent) !important; }
[data-baseweb="tab-border"] { background: var(--border) !important; }

/* ===== Expander / Alerts ===== */
[data-testid="stExpander"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
}
[data-testid="stAlert"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
}

/* ===== Tables ===== */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: var(--radius);
}

/* ===== Divider ===== */
hr { border-color: var(--border) !important; }

/* ===== Captions & footer ===== */
.stCaption, [data-testid="stCaptionContainer"] { color: var(--text-muted) !important; }

.footer {
    text-align: center;
    color: var(--text-muted);
    font-size: 12px;
    padding: 24px;
}
/* ===== Animations ===== */

/* 1) ظهور الصفحة مرة واحدة عند التحميل */
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(12px); }
    to   { opacity: 1; transform: translateY(0); }
}
.block-container {
    animation: fadeUp 0.5s ease-out both;
}

/* 2) الكروت: رفع خفيف وتوهج عند الوقوف عليها */
.info-card, [data-testid="stMetric"], [data-testid="stExpander"] {
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}
.info-card:hover, [data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    border-color: var(--accent);
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.45), 0 0 0 1px var(--accent-soft);
}

/* 3) الأزرار: ضغطة وارتفاع خفيف */
div.stButton > button {
    transition: background 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease;
}
div.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(242, 92, 5, 0.35);
}
div.stButton > button:active {
    transform: translateY(0) scale(0.98);
}

/* 4) صندوق الرفع: توهج عند الوقوف عليه */
[data-testid="stFileUploader"] {
    transition: background 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="stFileUploader"]:hover {
    background: rgba(242, 92, 5, 0.18);
    box-shadow: 0 0 0 3px var(--accent-soft);
}

/* 5) شريط التقدم: حركة لمعان وهو بيشتغل */
@keyframes shimmer {
    0%   { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}
[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, var(--accent) 0%, #FF9A5A 50%, var(--accent) 100%);
    background-size: 200% 100%;
    animation: shimmer 1.8s linear infinite;
}

/* 6) حالة الخطر: نبض هادي للفت الانتباه */
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50%      { opacity: 0.55; }
}
.status-danger {
    animation: pulse 1.6s ease-in-out infinite;
}

/* 7) احترام إعدادات "تقليل الحركة" في النظام */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
</style>
}
""", unsafe_allow_html=True)



# ============================================================
# 3. MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner="Loading AI models...")
def get_models():
    return pipeline.load_models()


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def metric_card(title, value, icon):
    st.markdown(f"""
    <div class="info-card">
        <div class="info-label">{icon} {title}</div>
        <div class="info-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def dataframe_download(df, filename, label):
    if df is None:
        return

    csv_data = df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        label=label,
        data=csv_data,
        file_name=filename,
        mime="text/csv",
        use_container_width=True,
    )


def get_zone_from_sidebar():
    st.sidebar.markdown("---")
    st.sidebar.subheader("Restricted Zone Settings")

    enable_zone = st.sidebar.checkbox(
        "Enable restricted zone",
        value=False,
    )

    if not enable_zone:
        return []

    st.sidebar.caption(
        "Define a rectangular restricted area using normalized coordinates."
    )

    x1 = st.sidebar.number_input(
        "Left X",
        min_value=0.0,
        max_value=1.0,
        value=0.10,
        step=0.05,
    )

    y1 = st.sidebar.number_input(
        "Top Y",
        min_value=0.0,
        max_value=1.0,
        value=0.10,
        step=0.05,
    )

    x2 = st.sidebar.number_input(
        "Right X",
        min_value=0.0,
        max_value=1.0,
        value=0.50,
        step=0.05,
    )

    y2 = st.sidebar.number_input(
        "Bottom Y",
        min_value=0.0,
        max_value=1.0,
        value=0.50,
        step=0.05,
    )

    if x1 >= x2 or y1 >= y2:
        st.sidebar.error(
            "Right X must exceed Left X, and Bottom Y must exceed Top Y."
        )
        return []

    return [[
        (x1, y1),
        (x2, y1),
        (x2, y2),
        (x1, y2),
    ]]


def show_ppe_summary(persons):
    st.markdown("### PPE Inspection")

    if not persons:
        st.info("No persons detected.")
        return

    rows = []

    for index, person in enumerate(persons, start=1):
        ppe = person.get("ppe", {})

        rows.append({
            "Person": index,
            "Hardhat": ppe.get("Hardhat", {}).get(
                "status", "unknown"
            ).upper(),
            "Safety Vest": ppe.get("Vest", {}).get(
                "status", "unknown"
            ).upper(),
            "Mask": ppe.get("Mask", {}).get(
                "status", "unknown"
            ).upper(),
        })

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
    )


def show_video_summaries(
    person_summary,
    object_summary,
    events_df,
):
    st.markdown("### Video Analysis Reports")

    tab1, tab2, tab3 = st.tabs([
        "Safety Events",
        "Person Tracking",
        "Object Tracking",
    ])

    with tab1:
        st.markdown("#### Near-Miss and Risk Events")

        if events_df.empty:
            st.success("No qualifying risk events were recorded.")
        else:
            st.dataframe(
                events_df,
                use_container_width=True,
                hide_index=True,
            )

        dataframe_download(
            events_df,
            "safety_events.csv",
            "Download Safety Events CSV",
        )

    with tab2:
        st.markdown("#### Person Tracking Summary")

        if person_summary.empty:
            st.info("No tracked persons found.")
        else:
            st.dataframe(
                person_summary,
                use_container_width=True,
                hide_index=True,
            )

        dataframe_download(
            person_summary,
            "person_summary.csv",
            "Download Person Summary CSV",
        )

    with tab3:
        st.markdown("#### Object Tracking Summary")

        if object_summary.empty:
            st.info("No tracked objects found.")
        else:
            st.dataframe(
                object_summary,
                use_container_width=True,
                hide_index=True,
            )

        dataframe_download(
            object_summary,
            "object_summary.csv",
            "Download Object Summary CSV",
        )


# ============================================================
# 5. SIDEBAR
# ============================================================

st.sidebar.title("🏗️ Safety Monitor")

st.sidebar.caption(
    "AI-Powered Construction Site Safety Monitoring"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Image Analysis",
        "Video Analysis",
        "Project Information",
    ],
)

st.sidebar.markdown("---")
st.sidebar.subheader("AI Configuration")

ppe_conf = st.sidebar.slider(
    "PPE Confidence",
    min_value=0.10,
    max_value=0.90,
    value=0.25,
    step=0.05,
)

coco_conf = st.sidebar.slider(
    "Person & Object Confidence",
    min_value=0.10,
    max_value=0.90,
    value=0.30,
    step=0.05,
)

fire_conf = st.sidebar.slider(
    "Fire & Smoke Confidence",
    min_value=0.10,
    max_value=0.90,
    value=0.40,
    step=0.05,
)

imgsz = st.sidebar.selectbox(
    "Inference Image Size",
    [640, 768, 960, 1280],
    index=2,
)

pipeline.CFG["pred_conf"] = ppe_conf
pipeline.CFG["coco_conf"] = coco_conf
pipeline.CFG["fire_conf"] = fire_conf
pipeline.CFG["imgsz"] = imgsz

zones = get_zone_from_sidebar()


# ============================================================
# 6. HEADER
# ============================================================

st.markdown(
    '<div class="main-title">AI Construction Safety Monitoring</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent PPE Detection, Risk Assessment & Near-Miss Monitoring'
    '</div>',
    unsafe_allow_html=True,
)


# ============================================================
# 7. LOAD MODELS
# ============================================================

try:
    ppe_model, coco_model, fire_model = get_models()

    models_ready = True

except Exception as exc:
    models_ready = False
    ppe_model = None
    coco_model = None
    fire_model = None

    st.error(f"Model loading failed: {exc}")

    st.warning(
        "Check weights/best.pt and the availability of yolov8m.pt. "
        "The optional fire model can be omitted."
    )


# ============================================================
# 8. DASHBOARD
# ============================================================

if page == "Dashboard":

    st.markdown(
        '<div class="section-title">System Overview</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        metric_card(
            "PPE Detection",
            "Active" if models_ready else "Offline",
            "🦺",
        )

    with col2:
        metric_card(
            "Risk Assessment",
            "Available" if models_ready else "Offline",
            "⚠️",
        )

    with col3:
        metric_card(
            "Fire Detection",
            "Enabled" if fire_model is not None else "Optional",
            "🔥",
        )

    st.markdown("---")

    st.markdown("### Monitoring Capabilities")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class="info-card">
            <h4>🦺 PPE Detection</h4>
            <p>Hardhat, Safety Vest and Mask detection.</p>
            <p>Missing PPE identification and person association.</p>
        </div>

        <div class="info-card">
            <h4>👷 Person Tracking</h4>
            <p>Person tracking using a lightweight IoU tracker.</p>
            <p>Movement and tracking summaries.</p>
        </div>

        <div class="info-card">
            <h4>🚧 Restricted Zones</h4>
            <p>Detect people entering configured restricted areas.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
            <h4>⚠️ Risk Assessment</h4>
            <p>SAFE, LOW, MEDIUM and HIGH risk classification.</p>
            <p>Approximate distance and Time-to-Collision estimation.</p>
        </div>

        <div class="info-card">
            <h4>🚜 Object Detection</h4>
            <p>Detection and tracking of relevant vehicles and machinery.</p>
        </div>

        <div class="info-card">
            <h4>🔥 Fire & Smoke Detection</h4>
            <p>Optional fire and smoke model integration.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.info(
        "Choose Image Analysis or Video Analysis from the sidebar "
        "to start monitoring."
    )


# ============================================================
# 9. IMAGE ANALYSIS
# ============================================================

elif page == "Image Analysis":

    st.markdown("## Image Safety Analysis")

    st.write(
        "Upload a construction site image to detect people, PPE, "
        "vehicles, machinery and optional fire/smoke."
    )

    uploaded_image = st.file_uploader(
        "Upload Image",
        type=["jpg", "jpeg", "png", "bmp"],
        key="image_upload",
    )

    if uploaded_image is not None:

        image = Image.open(uploaded_image).convert("RGB")

        st.image(
            image,
            caption="Uploaded Construction Site Image",
            use_container_width=True,
        )

        if st.button(
            "Run AI Image Analysis",
            type="primary",
            use_container_width=True,
            disabled=not models_ready,
        ):

            with st.spinner("Analyzing image..."):

                try:
                    with tempfile.NamedTemporaryFile(
                        suffix=".jpg",
                        delete=False,
                    ) as temp_file:

                        temp_path = temp_file.name
                        image.save(temp_path, format="JPEG")

                    try:
                        result = pipeline.analyze_image(
                            temp_path,
                            ppe_model=ppe_model,
                            coco_model=coco_model,
                            fire_model=fire_model,
                        )
                    finally:
                        if os.path.exists(temp_path):
                            os.remove(temp_path)

                    annotated = result["annotated_image"]
                    annotated_rgb = cv2.cvtColor(
                        annotated,
                        cv2.COLOR_BGR2RGB,
                    )

                    persons = result["persons"]
                    objects = result["objects"]
                    fire_detections = result["fire_detections"]

                    st.success("Image analysis completed!")

                    st.markdown("### Annotated Result")

                    st.image(
                        annotated_rgb,
                        caption="AI Detection Output",
                        use_container_width=True,
                    )

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        metric_card(
                            "Persons Detected",
                            len(persons),
                            "👷",
                        )

                    with col2:
                        metric_card(
                            "Objects Detected",
                            len(objects),
                            "🚜",
                        )

                    with col3:
                        metric_card(
                            "Fire / Smoke",
                            len(fire_detections),
                            "🔥",
                        )

                    show_ppe_summary(persons)

                    st.markdown("### Other Detections")

                    if objects:
                        st.dataframe(
                            pd.DataFrame([
                                {
                                    "Object": obj["name"],
                                    "Confidence": round(
                                        obj["conf"], 3
                                    ),
                                }
                                for obj in objects
                            ]),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.info("No relevant vehicles or machinery detected.")

                    if fire_detections:
                        st.warning(
                            "Fire or smoke detections were reported. "
                            "Verify them visually."
                        )

                        st.dataframe(
                            pd.DataFrame([
                                {
                                    "Class": item["name"],
                                    "Confidence": round(
                                        item["conf"], 3
                                    ),
                                }
                                for item in fire_detections
                            ]),
                            use_container_width=True,
                            hide_index=True,
                        )

                    else:
                        st.info("No fire or smoke detections.")

                    image_bytes = cv2.imencode(
                        ".jpg",
                        annotated,
                    )[1].tobytes()

                    st.download_button(
                        "Download Annotated Image",
                        data=image_bytes,
                        file_name="safety_analysis.jpg",
                        mime="image/jpeg",
                        use_container_width=True,
                    )

                except Exception as exc:
                    st.error(f"Image analysis error: {exc}")


# ============================================================
# 10. VIDEO ANALYSIS
# ============================================================

elif page == "Video Analysis":

    st.markdown("## Video Safety Monitoring")

    st.write(
        "Upload a construction site video to run person tracking, "
        "PPE analysis, risk assessment, near-miss event detection "
        "and optional fire/smoke detection."
    )

    uploaded_video = st.file_uploader(
        "Upload Construction Site Video",
        type=["mp4", "avi", "mov", "mkv"],
        key="video_upload",
    )

    max_seconds = st.number_input(
        "Maximum Processing Duration (seconds)",
        min_value=0,
        max_value=3600,
        value=60,
        step=10,
        help="Set 0 to process the complete video.",
    )

    if uploaded_video is not None:

        st.video(uploaded_video)

        if st.button(
            "Start Video Analysis",
            type="primary",
            use_container_width=True,
            disabled=not models_ready,
        ):

            progress = st.progress(0)
            status = st.empty()

            with tempfile.TemporaryDirectory() as temp_dir:

                input_path = os.path.join(
                    temp_dir,
                    "input_video.mp4",
                )

                output_path = os.path.join(
                    temp_dir,
                    "annotated_video.mp4",
                )

                events_dir = os.path.join(
                    temp_dir,
                    "reports",
                )

                with open(input_path, "wb") as file:
                    file.write(uploaded_video.getbuffer())

                def update_progress(value):
                    progress.progress(
                        min(max(float(value), 0.0), 1.0)
                    )

                    status.text(
                        f"Processing video: {value * 100:.1f}%"
                    )

                try:
                    with st.spinner(
                        "Running AI video analysis. Please wait..."
                    ):

                        (
                            person_summary,
                            object_summary,
                            risk_engine,
                            events_df,
                        ) = pipeline.process_video_v2(
                            path=input_path,
                            out_path=output_path,
                            max_sec=max_seconds,
                            zones=zones,
                            events_dir=events_dir,
                            ppe_model=ppe_model,
                            coco_model=coco_model,
                            fire_model=fire_model,
                            progress_callback=update_progress,
                        )

                    progress.progress(1.0)
                    status.success("Video processing completed!")

                    if not os.path.exists(output_path):
                        raise RuntimeError(
                            "The annotated video was not generated."
                        )

                    with open(output_path, "rb") as file:
                        video_bytes = file.read()

                    st.success("AI video analysis completed successfully!")

                    st.markdown("### Annotated Video")

                    st.video(video_bytes)

                    col1, col2, col3 = st.columns(3)

                    with col1:
                        metric_card(
                            "Tracked Persons",
                            len(person_summary),
                            "👷",
                        )

                    with col2:
                        metric_card(
                            "Tracked Objects",
                            len(object_summary),
                            "🚜",
                        )

                    with col3:
                        metric_card(
                            "Safety Events",
                            len(events_df),
                            "⚠️",
                        )

                    st.download_button(
                        "Download Annotated Video",
                        data=video_bytes,
                        file_name="construction_safety_annotated.mp4",
                        mime="video/mp4",
                        use_container_width=True,
                    )

                    show_video_summaries(
                        person_summary,
                        object_summary,
                        events_df,
                    )

                    st.markdown("### Risk Event Overview")

                    if not events_df.empty:
                        risk_counts = (
                            events_df["risk_level"]
                            .value_counts()
                            .rename_axis("Risk Level")
                            .reset_index(name="Events")
                        )

                        st.bar_chart(
                            risk_counts.set_index("Risk Level")
                        )

                        high_events = len(
                            events_df[
                                events_df["risk_level"] == "HIGH"
                            ]
                        )

                        medium_events = len(
                            events_df[
                                events_df["risk_level"] == "MEDIUM"
                            ]
                        )

                        a, b = st.columns(2)

                        with a:
                            metric_card(
                                "High Risk Events",
                                high_events,
                                "🔴",
                            )

                        with b:
                            metric_card(
                                "Medium Risk Events",
                                medium_events,
                                "🟠",
                            )

                    else:
                        st.success(
                            "No qualifying MEDIUM or HIGH risk events "
                            "were recorded."
                        )

                except Exception as exc:
                    st.error(f"Video processing failed: {exc}")


# ============================================================
# 11. PROJECT INFORMATION
# ============================================================

elif page == "Project Information":

    st.markdown("## About the Project")

    st.markdown("""
    ### AI-Powered Construction Site Safety Monitoring & Near-Miss Detection

    This project uses computer vision and deep learning to support
    construction site safety monitoring.

    ### Main Technologies

    - Python
    - Streamlit
    - YOLO / Ultralytics
    - PyTorch
    - OpenCV
    - NumPy
    - Pandas

    ### Main Features

    1. PPE detection and missing equipment identification.
    2. Person and relevant object detection.
    3. PPE-to-person association.
    4. Person and object tracking in video.
    5. Approximate distance and TTC estimation.
    6. Restricted-zone intrusion detection.
    7. SAFE, LOW, MEDIUM and HIGH risk classification.
    8. Optional fire and smoke detection.
    9. Annotated video generation.
    10. CSV event and tracking reports.

    ### Important Limitations

    - Distance and TTC are approximate estimates based on image geometry.
    - Accurate real-world distance requires camera calibration.
    - Tracking IDs may change after occlusion or missed detections.
    - Fire and smoke detection requires an optional compatible model.
    - This prototype is a decision-support tool, not a certified
      replacement for professional site safety procedures.
    """)

    st.markdown("---")

    st.markdown("### Project Team")

    st.write("""
    - Marwan Ali Mohamed Abdelreheem
    - Mayer Ayman Fawzy Sharobeem
    - Kyrillos Ramsis shawky Markus
    """)


# ============================================================
# 12. FOOTER
# ============================================================

st.markdown("""
<div class="footer">
    AI Construction Safety Monitoring System
    <br>
    Graduation Project | DEPI
</div>
""", unsafe_allow_html=True)
