# Baccarat Backend (Local)

This Flask-based backend trains TensorFlow (Keras) models on sequences of Baccarat rounds.

## Requirements
- Python 3.9+
- pip
- (Optional) GPU + CUDA if you want to train faster

## Quick start
```bash
cd baccarat_backend
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

The API will be available at http://localhost:5000/

Endpoints:
- `POST /upload-history` - send JSON `{"history": ["P","B","P", ...]}` or upload file form 'file'
- `POST /train` - JSON `{"history": [...], "config": {...}}`
- `POST /predict` - JSON `{"history": [...], "seq_len": 5}`
- `GET /models` - list saved models

## Notes
- Models are saved under `models/<model_name>/` using native Keras save.
- Transformer and Hybrid are intentionally lightweight for local CPU execution; if you have a GPU, use it for faster training.
