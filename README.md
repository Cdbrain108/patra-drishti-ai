# Patra Drishti AI (पत्र दृष्टि)

**Patra Drishti AI** is a botanical vision system that combines a fine-tuned **YOLOv11s** object detector (27 PlantDoc leaf classes) with **NVIDIA NIM Multimodal AI** (`meta/llama-3.2-11b-vision-instruct`) to detect plant leaf diseases and stream real-time treatment and prevention guidance.

- **Live App (Streamlit Community Cloud):** [https://patra-drishti-ai.streamlit.app/](https://patra-drishti-ai.streamlit.app/)

---

## 1. System Architecture & Diagnostic Flow

```mermaid
flowchart LR
    U([Leaf Photo / Sample Specimen]) --> YOLO[1. YOLOv11s Detector - 27 Classes]
    YOLO -->|Bounding Boxes + Confidence| ANNOT[2. Annotated Image Overlay]
    ANNOT --> NIM[3. NVIDIA NIM Llama 3.2 11B Vision]
    YOLO -->|Detected Class Labels| NIM
    NIM -->|SSE Stream| UI([4. Clinical Curing & Prevention Guide])
```

1. **Specimen Input:** Upload a leaf image or pick one of the 20 bundled sample specimens (`assets/samples/`).
2. **Stage 1 — Object Detection (`ultralytics.YOLO`):** Runs YOLOv11s (`DEFAULT_CONF = 0.25`, `DEFAULT_IOU = 0.45`) across 27 PlantDoc classes (healthy and diseased leaves for Apple, Bell Pepper, Blueberry, Cherry, Corn, Grape, Peach, Potato, Raspberry, Soybean, Squash, Strawberry, and Tomato).
3. **Stage 2 — Multimodal Clinical Guidance (`meta/llama-3.2-11b-vision-instruct`):** Passes the annotated leaf image and detected class labels to NVIDIA NIM's OpenAI-compatible vision endpoint to stream symptoms, organic/chemical treatments, and preventive care.
4. **Evaluation Dashboard:** Displays training curves (`results.png`, `PR_curve.png`, `F1_curve.png`, `confusion_matrix_normalized.png`) directly in the app.

---

## 2. Tech Stack & Repository Layout

- **Object Detection:** Ultralytics YOLOv11s (`weights/`), Pillow, OpenCV
- **Multimodal Reasoning:** NVIDIA NIM (`meta/llama-3.2-11b-vision-instruct` via `openai` client)
- **Web App:** Streamlit (`app.py`, deployed on Streamlit Community Cloud)

```text
.
├── app.py                              # Streamlit UI, YOLO inference, NVIDIA NIM streaming
├── weights/                            # Fine-tuned YOLOv11s model weights
├── assets/
│   ├── logo.png
│   ├── samples/                        # 20 bundled PlantDoc test leaf specimens
│   └── training/                       # Training batch snapshots & Box/PR/confusion plots
├── results.png / PR_curve.png / F1_curve.png / confusion_matrix_normalized.png
├── args.yaml / results.csv             # YOLO training hyperparameters & epoch metrics
├── requirements.txt / packages.txt     # Python & system dependencies
└── README.md
```
