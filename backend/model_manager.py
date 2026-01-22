# backend/model_manager.py
"""Model discovery, LRU caching, and inference for PADIM models."""

import json
import torch
import numpy as np
from pathlib import Path
from collections import OrderedDict
from typing import List, Optional
from PIL import Image
from torchvision.transforms.v2 import Compose, Resize, ToTensor, Normalize
from anomalib.models import Padim

MODELS_ROOT = Path(__file__).parent.parent / "trained_model"
MAX_CACHED_MODELS = 3
DEVICE = "cpu"
ANOMALY_THRESHOLD = 0.5

# Preprocessing transforms (256x256, ImageNet normalization)
preprocess = Compose([
    Resize((256, 256)),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


class ModelManager:
    """Manages model discovery, loading with LRU cache, and inference."""

    def __init__(self, models_root: Path = MODELS_ROOT, max_cache_size: int = MAX_CACHED_MODELS):
        """Initialize the ModelManager.

        Args:
            models_root (Path): Root directory containing trained models.
            max_cache_size (int): Maximum number of models to keep in memory.
        """
        self.models_root = models_root
        self.max_cache_size = max_cache_size
        self._cache: OrderedDict[str, Padim] = OrderedDict()

    def list_models(self) -> List[str]:
        """List all available trained models.

        Returns:
            List[str]: List of model names.
        """
        if not self.models_root.exists():
            return []

        models = []
        for entry in self.models_root.iterdir():
            if entry.is_dir():
                checkpoint_path = entry / "weights" / "lightning" / "model.ckpt"
                if checkpoint_path.exists():
                    models.append(entry.name)
        return sorted(models)

    def get_model_path(self, model_name: str) -> Optional[Path]:
        """Get the checkpoint path for a model.

        Args:
            model_name (str): Name of the model.

        Returns:
            Optional[Path]: Path to the checkpoint, or None if not found.
        """
        checkpoint_path = self.models_root / model_name / "weights" / "lightning" / "model.ckpt"
        if checkpoint_path.exists():
            return checkpoint_path
        return None

    def get_model_metadata(self, model_name: str) -> Optional[dict]:
        """Get metadata for a model.

        Args:
            model_name (str): Name of the model.

        Returns:
            Optional[dict]: Metadata dictionary, or None if not found.
        """
        metadata_path = self.models_root / model_name / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, "r") as f:
                return json.load(f)
        return None

    def _load_model(self, model_name: str) -> Padim:
        """Load a model from disk.

        Args:
            model_name (str): Name of the model to load.

        Returns:
            Padim: Loaded model.

        Raises:
            FileNotFoundError: If model checkpoint not found.
        """
        checkpoint_path = self.get_model_path(model_name)
        if checkpoint_path is None:
            raise FileNotFoundError(f"Model '{model_name}' not found")

        print(f"Loading model '{model_name}' from {checkpoint_path}...")
        model = Padim.load_from_checkpoint(str(checkpoint_path))
        model.to(DEVICE)
        model.eval()
        print(f"Model '{model_name}' loaded successfully!")
        return model

    def get_model(self, model_name: str) -> Padim:
        """Get a model, loading from disk if not cached.

        Implements LRU cache eviction when cache is full.

        Args:
            model_name (str): Name of the model.

        Returns:
            Padim: The loaded model.
        """
        # If already cached, move to end (most recently used)
        if model_name in self._cache:
            self._cache.move_to_end(model_name)
            return self._cache[model_name]

        # Load the model
        model = self._load_model(model_name)

        # Evict least recently used if cache is full
        while len(self._cache) >= self.max_cache_size:
            evicted_name, evicted_model = self._cache.popitem(last=False)
            print(f"Evicting model '{evicted_name}' from cache")
            del evicted_model

        # Add to cache
        self._cache[model_name] = model
        return model

    def predict(self, model_name: str, images: List[Image.Image], threshold: float = ANOMALY_THRESHOLD) -> dict:
        """Run inference on a list of images.

        Args:
            model_name (str): Name of the model to use.
            images (List[Image.Image]): List of PIL Images.
            threshold (float): Anomaly threshold. Defaults to 0.5.

        Returns:
            dict: Dictionary with 'success' (bool), 'scores' (list), and 'mean_score' (float).
        """
        model = self.get_model(model_name)
        scores = []

        with torch.no_grad():
            for img in images:
                # Convert to RGB
                img = img.convert("RGB")

                # Preprocess image
                tensor = preprocess(img).unsqueeze(0).to(DEVICE)

                # Run inference
                output = model(tensor)

                # Extract anomaly score (handle multiple anomalib output formats)
                if hasattr(output, "pred_score"):
                    score = output.pred_score.item()
                elif isinstance(output, dict) and "pred_score" in output:
                    score = output["pred_score"].item()
                elif isinstance(output, dict) and "anomaly_score" in output:
                    score = output["anomaly_score"].item()
                else:
                    score = output.get("pred_score", output.get("anomaly_score")).item()

                scores.append(score)

        mean_score = float(np.mean(scores))
        print(f"Individual scores: {scores}")
        print(f"Mean anomaly score: {mean_score:.4f} (threshold: {threshold})")

        # True = GOOD PART (low anomaly score), False = BAD PART (high anomaly score)
        return {
            "success": mean_score < threshold,
            "scores": scores,
            "mean_score": mean_score
        }

    def clear_cache(self):
        """Clear all cached models."""
        self._cache.clear()
        print("Model cache cleared")


# Global singleton instance
model_manager = ModelManager()
