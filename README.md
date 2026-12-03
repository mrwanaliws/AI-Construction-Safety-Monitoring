# AI-Powered Construction Site Safety Monitoring & Near-Miss Detection

A computer-vision prototype for construction-site safety monitoring.

## Repository contents
- `app.py`: initial Streamlit interface for image and short-video uploads.
- `notebook/`: original Kaggle notebook.
- `src/near_miss_source_export.py`: exported notebook source for review/refactoring.
- `requirements.txt`: initial Python dependencies.

## Run locally
1. Create and activate a Python virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Put the trained PPE model at `weights/best.pt`, or set `PPE_MODEL_PATH` to its location.
4. Start the app:
   ```bash
   streamlit run app.py
   ```

## Important model/data note
The supplied source archive does **not** contain trained `.pt` model weights or datasets. The original notebook expects a `best.pt` file and test data under Kaggle input paths. Do not commit private/large model files or datasets to a public repository unless you have permission. Configure model storage separately before deployment.

## Current UI scope
The Streamlit starter currently supports image and short-video uploads, YOLO detection visualization, detection counts, and annotated-video download. It is **not yet** connected to the notebook's complete tracking, near-miss risk engine, TTC, restricted-zone, fire/smoke, or event-logging workflow. Those components must be integrated and tested before describing the hosted app as feature-complete.

## Safety limitation
Distance and TTC in the notebook are approximate image-geometry estimates and require camera calibration for meaningful real-world measurements. This prototype is not a certified safety system.
