# backend/main.py
"""FastAPI server with endpoints for model management, training, and inference."""

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from pydantic import BaseModel
import io
import asyncio

from model_manager import model_manager
from training_manager import training_manager

app = FastAPI(title="SCRUM Validator API")

# CORS (DEV ONLY)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Thread pool for CPU inference
executor = ThreadPoolExecutor(max_workers=2)


class TrainRequest(BaseModel):
    """Request body for training endpoint."""
    model_name: str
    image_folder: str


@app.get("/models")
async def list_models():
    """List all available trained models.

    Returns:
        dict: Dictionary with 'models' key containing list of model names.
    """
    models = model_manager.list_models()
    return {"models": models}


@app.post("/train")
async def start_training(request: TrainRequest):
    """Start a new training task.

    Args:
        request (TrainRequest): Training request with model_name and image_folder.

    Returns:
        dict: Dictionary with 'task_id' for tracking progress.

    Raises:
        HTTPException: If validation fails (model exists, invalid folder, etc).
    """
    try:
        task_id = training_manager.start_training(
            model_name=request.model_name,
            image_folder=request.image_folder
        )
        return {"task_id": task_id}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/train/{task_id}/status")
async def get_training_status(task_id: str):
    """Get the status of a training task.

    Args:
        task_id (str): Task ID returned from /train endpoint.

    Returns:
        dict: Task status information.

    Raises:
        HTTPException: If task not found.
    """
    task = training_manager.get_status(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found")
    return task.to_dict()


@app.post("/validate")
async def validate(
    model_name: str = Form(...),
    images: list[UploadFile] = File(...)
):
    """Run inference on uploaded images.

    Args:
        model_name (str): Name of the model to use for inference.
        images (list[UploadFile]): List of exactly 6 images.

    Returns:
        dict: Dictionary with 'success' (bool), 'scores' (list), and 'mean_score' (float).

    Raises:
        HTTPException: If validation fails.
    """
    if len(images) != 6:
        raise HTTPException(
            status_code=400,
            detail="Exactly 6 images required"
        )

    # Check if model exists
    if model_name not in model_manager.list_models():
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not found"
        )

    # Convert uploaded files to PIL Images
    pil_images = []
    for img in images:
        data = await img.read()
        pil_images.append(
            Image.open(io.BytesIO(data))
        )

    loop = asyncio.get_running_loop()

    # Run inference in thread pool
    result = await loop.run_in_executor(
        executor,
        model_manager.predict,
        model_name,
        pil_images
    )

    return result
