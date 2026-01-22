# backend/training_manager.py
"""Background training management with status tracking."""

import json
import uuid
import threading
import traceback
from pathlib import Path
from datetime import datetime
from enum import Enum
from typing import Optional
from dataclasses import dataclass, asdict

from torchvision.transforms.v2 import Compose, Resize
from anomalib.data import Folder
from anomalib.engine import Engine
from anomalib.models import Padim

MODELS_ROOT = Path(__file__).parent.parent / "trained_model"
IMAGE_SIZE = 512           # Increased from 256 for better detail preservation
BATCH_SIZE = 8             # Reduced due to larger image size and backbone


class TrainingStatus(str, Enum):
    """Training task status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class TrainingTask:
    """Represents a training task."""
    task_id: str
    model_name: str
    image_folder: str
    status: TrainingStatus
    progress: str
    error: Optional[str] = None
    created_at: Optional[str] = None

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "task_id": self.task_id,
            "model_name": self.model_name,
            "image_folder": self.image_folder,
            "status": self.status.value,
            "progress": self.progress,
            "error": self.error,
            "created_at": self.created_at
        }


class TrainingManager:
    """Manages background training tasks."""

    def __init__(self, models_root: Path = MODELS_ROOT):
        """Initialize the TrainingManager.

        Args:
            models_root (Path): Root directory for saving trained models.
        """
        self.models_root = models_root
        self._tasks: dict[str, TrainingTask] = {}
        self._lock = threading.Lock()

    def start_training(self, model_name: str, image_folder: str) -> str:
        """Start a new training task in background.

        Args:
            model_name (str): Name for the new model.
            image_folder (str): Path to folder containing training images.

        Returns:
            str: Task ID for tracking progress.

        Raises:
            ValueError: If model name already exists or folder is invalid.
        """
        # Validate model name
        model_path = self.models_root / model_name
        if model_path.exists():
            raise ValueError(f"Model '{model_name}' already exists")

        # Validate image folder
        image_folder_path = Path(image_folder)
        if not image_folder_path.exists():
            raise ValueError(f"Image folder '{image_folder}' does not exist")
        if not image_folder_path.is_dir():
            raise ValueError(f"'{image_folder}' is not a directory")

        # Check for images - support both direct folder and folder with good/bad subfolders
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff"}

        # First check if there's a "good" subfolder
        good_subfolder = image_folder_path / "good"
        if good_subfolder.exists() and good_subfolder.is_dir():
            # User provided parent folder containing good/ subfolder
            images = [f for f in good_subfolder.iterdir() if f.suffix.lower() in image_extensions]
            if not images:
                raise ValueError(f"No images found in '{good_subfolder}'")
        else:
            # User provided the folder containing images directly
            images = [f for f in image_folder_path.iterdir() if f.suffix.lower() in image_extensions]
            if not images:
                raise ValueError(f"No images found in '{image_folder}'")

        # Create task
        task_id = str(uuid.uuid4())[:8]
        task = TrainingTask(
            task_id=task_id,
            model_name=model_name,
            image_folder=image_folder,
            status=TrainingStatus.PENDING,
            progress="Initializing...",
            created_at=datetime.now().isoformat()
        )

        with self._lock:
            self._tasks[task_id] = task

        # Start background thread
        thread = threading.Thread(target=self._run_training, args=(task_id,), daemon=True)
        thread.start()

        return task_id

    def get_status(self, task_id: str) -> Optional[TrainingTask]:
        """Get the status of a training task.

        Args:
            task_id (str): Task ID.

        Returns:
            Optional[TrainingTask]: Task object, or None if not found.
        """
        with self._lock:
            return self._tasks.get(task_id)

    def _update_task(self, task_id: str, status: Optional[TrainingStatus] = None,
                     progress: Optional[str] = None, error: Optional[str] = None):
        """Update task status (thread-safe).

        Args:
            task_id (str): Task ID.
            status (Optional[TrainingStatus]): New status.
            progress (Optional[str]): Progress message.
            error (Optional[str]): Error message.
        """
        with self._lock:
            task = self._tasks.get(task_id)
            if task:
                if status is not None:
                    task.status = status
                if progress is not None:
                    task.progress = progress
                if error is not None:
                    task.error = error

    def _run_training(self, task_id: str):
        """Execute training in background thread.

        Args:
            task_id (str): Task ID.
        """
        task = self._tasks.get(task_id)
        if not task:
            return

        try:
            self._update_task(task_id, status=TrainingStatus.RUNNING, progress="Setting up data module...")

            # Create datamodule
            # Anomalib Folder expects a root with a subdirectory for normal images
            image_folder_path = Path(task.image_folder)

            augmentations = Compose([
                Resize((IMAGE_SIZE, IMAGE_SIZE)),
            ])

            # Determine folder structure - user may provide parent folder or good folder directly
            good_subfolder = image_folder_path / "good"
            if good_subfolder.exists() and good_subfolder.is_dir():
                # User provided parent folder (e.g., data/) containing good/ and optionally bad/
                data_root = image_folder_path
                normal_dir = "good"
            else:
                # User provided the good folder directly (e.g., data/good/)
                data_root = image_folder_path.parent
                normal_dir = image_folder_path.name

            # Check for "bad" folder for calibration
            bad_folder = data_root / "bad"
            image_extensions = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
            has_bad_images = bad_folder.exists() and any(
                f for ext in image_extensions for f in bad_folder.glob(ext)
            )

            if has_bad_images:
                abnormal_dir = "bad"
                self._update_task(task_id, progress="Found bad images for calibration...")
                print(f"Found bad images in {bad_folder} - will use for threshold calibration")
            else:
                abnormal_dir = None
                print(f"No bad folder found at {bad_folder} - training without calibration")

            datamodule = Folder(
                name=task.model_name,
                root=data_root,
                normal_dir=normal_dir,
                abnormal_dir=abnormal_dir,  # Bad images for validation/calibration
                mask_dir=None,
                augmentations=augmentations,
                train_batch_size=BATCH_SIZE,
                eval_batch_size=BATCH_SIZE,
                num_workers=0,
            )

            self._update_task(task_id, progress="Setting up datamodule...")
            datamodule.setup()

            self._update_task(task_id, progress="Creating PADIM model...")

            # Using wide_resnet50_2 for better feature extraction on high-res images
            model = Padim(
                backbone="wide_resnet50_2",
                layers=["layer2", "layer3"],
                pre_trained=True,
            )

            self._update_task(task_id, progress="Starting training...")

            # Output directory for this model
            output_dir = self.models_root / task.model_name

            engine = Engine(
                default_root_dir=output_dir,
                accelerator="cpu",
                devices=1,
            )

            self._update_task(task_id, progress="Training in progress...")
            engine.fit(model=model, datamodule=datamodule)

            self._update_task(task_id, progress="Saving metadata...")

            # Create metadata file
            metadata = {
                "model_name": task.model_name,
                "created_at": task.created_at,
                "image_folder": task.image_folder,
                "config": {
                    "backbone": "wide_resnet50_2",
                    "layers": ["layer2", "layer3"],
                    "image_size": IMAGE_SIZE,
                    "batch_size": BATCH_SIZE,
                    "calibrated": abnormal_dir is not None
                }
            }

            # The model is saved by anomalib at:
            # output_dir/Padim/<model_name>/v0/weights/lightning/model.ckpt
            # We need to move it to: output_dir/weights/lightning/model.ckpt

            import shutil
            checkpoint_dst = output_dir / "weights" / "lightning" / "model.ckpt"

            # Find the saved checkpoint - try expected path first, then search
            checkpoint_src = output_dir / "Padim" / task.model_name / "v0" / "weights" / "lightning" / "model.ckpt"

            if not checkpoint_src.exists():
                # Fallback: search for model.ckpt anywhere in output_dir
                print(f"Checkpoint not at expected path, searching...")
                found = list(output_dir.rglob("model.ckpt"))
                if found:
                    checkpoint_src = found[0]
                    print(f"Found checkpoint at: {checkpoint_src}")

            if checkpoint_src.exists():
                # Create destination directory
                checkpoint_dst.parent.mkdir(parents=True, exist_ok=True)

                # Move the checkpoint
                shutil.move(str(checkpoint_src), str(checkpoint_dst))
                print(f"Moved checkpoint to: {checkpoint_dst}")

                # Clean up any nested directories (Padim, etc.)
                for item in output_dir.iterdir():
                    if item.is_dir() and item.name not in ["weights"]:
                        shutil.rmtree(str(item))
                        print(f"Cleaned up: {item}")
            else:
                raise FileNotFoundError(f"Training completed but checkpoint not found in {output_dir}")

            # Save metadata
            metadata_path = output_dir / "metadata.json"
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

            self._update_task(task_id, status=TrainingStatus.COMPLETED, progress="Training completed!")

        except Exception as e:
            error_msg = f"{type(e).__name__}: {str(e)}"
            print(f"Training failed: {error_msg}")
            print(traceback.format_exc())
            self._update_task(task_id, status=TrainingStatus.FAILED, error=error_msg, progress="Training failed")


# Global singleton instance
training_manager = TrainingManager()
