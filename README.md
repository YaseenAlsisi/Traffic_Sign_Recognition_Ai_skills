# Traffic Sign Recognition (GTSRB) — Basic of AI Skills Project

Computer Vision track project (#8): classifying German Traffic Sign Recognition Benchmark (GTSRB) images across 43 classes using transfer learning, comparing 5 pretrained CNN architectures against MLP and custom CNN baselines.

## Repository Structure
- `data/` — GTSRB dataset download script and frozen Train/Val/Test split CSVs (`seed=42`)
- `notebooks/` — Shared EDA/preprocessing/baselines notebook + 5 individual model notebooks (`.ipynb`)
- `models/` — Saved model weights and exported `metrics.json` files
- `api/` — FastAPI backend (`app.py`)
- `frontend/` — Real-time webcam capture client (`realtime_capture.py`) & UI
- `docs/` — Plots, Grad-CAM examples, and team documentation

## Team Roles
1. **Mohamed** — Data acquisition, OpenCV preprocessing, baselines, `MobileNetV2`, real-time capture
2. **Yassen** — Evaluation, visualization, Grad-CAM explainability, `Model 2`
3. **Mariam** — Training protocol, `Model 3`, Quantization/ONNX bonus
4. **Farah** — FastAPI backend, real-time client, `Model 4`
5. **Israa** — Documentation, GitHub management, front end, `Model 5`
