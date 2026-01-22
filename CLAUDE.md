# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SCRUM Validator is an anomaly detection system for industrial parts inspection. The system supports multiple trained models with a tabbed UI for training new models and running inference. Users can train models from local image folders and validate parts by uploading 6 images.

## Directory Structure

```
SCRUM/
├── backend/                 # FastAPI server
│   ├── main.py             # FastAPI app with /models, /train, /validate endpoints
│   ├── model_manager.py    # Model discovery, LRU caching (max 3), inference
│   ├── training_manager.py # Background training with status tracking
│   └── requirements.txt
├── frontend/               # HTML/CSS/JS UI
│   ├── index.html          # Tab-based UI (Check/Train modes)
│   ├── index.css           # Styles including tabs, forms, spinner
│   └── app.js              # JavaScript logic (separated from HTML)
├── training/               # Standalone training script
│   └── train_padim.py
├── data/good/              # Example training dataset (normal parts only)
├── trained_model/          # Trained PADIM models
│   └── <model_name>/
│       ├── metadata.json   # Creation time, config
│       └── weights/lightning/model.ckpt
├── anomalib/               # Full anomalib library (external)
└── env/                    # Python virtual environment
```

## Commands

### Run Backend
```bash
cd backend
uvicorn main:app --reload
# Server runs on http://localhost:8000
```

### Frontend
Open `frontend/index.html` directly in browser, or serve via HTTP server.

## API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/models` | GET | List available trained models |
| `/train` | POST | Start training (model_name, image_folder) |
| `/train/{task_id}/status` | GET | Poll training status |
| `/validate` | POST | Run inference (model_name, images) |

### Examples

**List models:**
```bash
curl http://localhost:8000/models
# {"models": ["scrum_parts", "widget_assembly"]}
```

**Start training:**
```bash
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{"model_name": "new_model", "image_folder": "C:/data/good_parts"}'
# {"task_id": "abc12345"}
```

**Check training status:**
```bash
curl http://localhost:8000/train/abc12345/status
# {"task_id": "abc12345", "status": "running", "progress": "Training in progress..."}
```

**Validate images:**
```bash
curl -X POST http://localhost:8000/validate \
  -F "model_name=scrum_parts" \
  -F "images=@img1.jpg" -F "images=@img2.jpg" ... (6 images)
# {"success": true, "scores": [...], "mean_score": 0.123}
```

## Architecture

### Check Mode (Inference)
1. User selects model from dropdown and uploads 6 images
2. JavaScript sends FormData POST to `/validate` with model_name and images
3. FastAPI validates inputs, passes to ModelManager
4. ModelManager loads model (with LRU caching), runs inference, returns result
5. Frontend displays GOOD/BAD with anomaly score

### Train Mode
1. User enters model name and image folder path
2. JavaScript sends JSON POST to `/train`
3. TrainingManager starts background thread, returns task_id
4. Frontend polls `/train/{task_id}/status` every 2 seconds
5. On completion, new model appears in Check mode dropdown

## Key Configuration

### Model Parameters
- **Model**: PADIM with WideResNet50 backbone (optimized for high-res industrial images)
- **Layers**: layer2, layer3 (mid-to-high level features)
- **Image Size**: 512x512 (increased from 256 for better detail preservation)
- **Normalization**: ImageNet (mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])

### Inference Parameters
- **Anomaly Threshold**: 0.5 (configurable in `backend/model_manager.py`)
- **Device**: CPU (configurable in `backend/model_manager.py`)
- **Max Cached Models**: 3 (LRU eviction)
- **Batch Size**: 8 (reduced due to larger images and backbone)

## Code Style

Follow Google-style Python docstrings with 120 character line limit:

```python
def example(param1: int, param2: str = "default") -> bool:
    """Short description.

    Args:
        param1 (int): Explanation.
        param2 (str): Explanation. Defaults to "default".

    Returns:
        bool: Explanation.
    """
```

## Notes

- CORS is set to `allow_origins=["*"]` for development in `backend/main.py`
- Model paths are relative to the project root via `Path(__file__).parent.parent`
- Anomalib is installed from git: `git+https://github.com/openvinotoolkit/anomalib.git`
- Training uses background threads with status polling (2 second intervals)
- Models are lazy-loaded with LRU cache to manage memory
