import logging
import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch

try:
    import mediapipe as mp
except ImportError:
    raise ImportError(
        "mediapipe is not installed. Please install it using: "
        "pip install mediapipe"
    )

# Check if old solutions API is available
_HAS_SOLUTIONS = hasattr(mp, 'solutions')
_HAS_TASKS = hasattr(mp, 'tasks')

class MouthROIPreprocessor:
    """
    Implements the SwinLip preprocessing pipeline using MediaPipe Face Mesh.

    Steps:
      1. Detect facial landmarks using MediaPipe.
      2. Crop a 96x96 mouth ROI centred on the mouth landmarks.
      3. Random crop to 88x88 (training) or centre crop (eval).
      4. Apply random horizontal flip with probability 0.5 (training only).
      5. Normalize the grayscale values.
    """

    def __init__(
        self,
        roi_size: int = 96,
        crop_size: int = 88,
        augment: bool = True,
        flip_prob: float = 0.5,
        mean: float = 0.5,
        std: float = 0.5,
        detector_device: Optional[str] = "cpu",  # Ignored by MediaPipe (CPU based)
    ) -> None:
        if crop_size > roi_size:
            raise ValueError(f"crop_size ({crop_size}) must be <= roi_size ({roi_size})")
        if std <= 0:
            raise ValueError("std must be positive")

        self.roi_size = roi_size
        self.crop_size = crop_size
        self.augment = augment
        self.flip_prob = flip_prob if augment else 0.0
        self.mean = mean
        self.std = std

        # Initialize MediaPipe Face Mesh
        # Try old solutions API first, fall back to Tasks API
        self._use_tasks_api = False
        if _HAS_SOLUTIONS and hasattr(mp.solutions, 'face_mesh'):
            self.mp_face_mesh = mp.solutions.face_mesh
            self._face_mesh = None
        elif _HAS_TASKS:
            self._use_tasks_api = True
            self._face_landmarker = None
            self._model_path = self._get_or_download_model()
        else:
            raise RuntimeError(
                "MediaPipe face mesh is not available. "
                "The 'solutions' API has been deprecated in newer MediaPipe versions. "
                "Please install an older version (e.g., mediapipe<0.10.0) or ensure "
                "the Tasks API is available."
            )

        # Indices for the lips in MediaPipe's 468 landmarks
        # These are standard MediaPipe indices for the outer lip loop
        self.mouth_indices = [
            61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 
            308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 185, 40, 39, 37, 0, 267, 269, 270, 409, 415
        ]

    def _get_or_download_model(self) -> str:
        """Get or download the face landmarker model for Tasks API."""
        import urllib.request
        model_url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
        cache_dir = Path.home() / ".cache" / "mediapipe"
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_path = cache_dir / "face_landmarker.task"
        
        if not model_path.exists():
            logging.info(f"Downloading MediaPipe face landmarker model to {model_path}...")
            try:
                urllib.request.urlretrieve(model_url, model_path)
                logging.info("Model downloaded successfully.")
            except Exception as e:
                raise RuntimeError(
                    f"Failed to download MediaPipe face landmarker model: {e}. "
                    f"Please download it manually from {model_url} and place it at {model_path}"
                )
        
        return str(model_path)

    def __getstate__(self):
        """Ensure the MediaPipe object is recreated in dataloader worker processes."""
        state = self.__dict__.copy()
        # Ensure MediaPipe objects are not pickled
        if not self._use_tasks_api:
            state["_face_mesh"] = None
        else:
            state["_face_landmarker"] = None
        return state

    def _get_face_mesh(self):
        """Get face mesh detector (old API) or face landmarker (Tasks API)."""
        if not self._use_tasks_api:
            if self._face_mesh is None:
                self._face_mesh = self.mp_face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5
                )
            return self._face_mesh
        else:
            if self._face_landmarker is None:
                BaseOptions = mp.tasks.BaseOptions
                FaceLandmarker = mp.tasks.vision.FaceLandmarker
                FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
                VisionRunningMode = mp.tasks.vision.RunningMode
                
                options = FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=self._model_path),
                    running_mode=VisionRunningMode.IMAGE,
                    num_faces=1,
                    min_face_detection_confidence=0.5,
                )
                self._face_landmarker = FaceLandmarker.create_from_options(options)
            return self._face_landmarker

    def __call__(self, frames_bgr: np.ndarray) -> np.ndarray:
        if frames_bgr.ndim != 4 or frames_bgr.shape[-1] != 3:
            raise ValueError("Expected frames with shape [T, H, W, 3] in BGR format.")

        processed = []
        last_center: Optional[Tuple[float, float]] = None
        face_detector = self._get_face_mesh()

        for frame in frames_bgr:
            center = self._estimate_mouth_center(frame, last_center, face_detector)
            if center is not None:
                last_center = center
            else:
                # fallback to previous or centre of the frame
                h, w = frame.shape[:2]
                last_center = (
                    float(w // 2),
                    float(h // 2),
                )

            roi = self._extract_roi(frame, last_center)
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            processed.append(gray)

        clip = np.stack(processed, axis=0)
        clip = self._random_crop(clip)
        clip = self._maybe_flip(clip)
        clip = clip.astype(np.float32) / 255.0
        clip = (clip - self.mean) / self.std
        return clip

    def _random_crop(self, clip: np.ndarray) -> np.ndarray:
        if self.roi_size == self.crop_size:
            return clip

        max_offset = self.roi_size - self.crop_size
        if self.augment:
            top = np.random.randint(0, max_offset + 1)
            left = np.random.randint(0, max_offset + 1)
        else:
            top = max_offset // 2
            left = max_offset // 2

        return clip[:, top : top + self.crop_size, left : left + self.crop_size]

    def _maybe_flip(self, clip: np.ndarray) -> np.ndarray:
        if self.flip_prob <= 0:
            return clip
        if np.random.rand() < self.flip_prob:
            # horizontal flip (need contiguous array for torch.from_numpy)
            clip = clip[:, :, ::-1].copy()
        return clip

    def _extract_roi(self, frame: np.ndarray, center: Tuple[float, float]) -> np.ndarray:
        h, w = frame.shape[:2]
        half = self.roi_size / 2.0
        cx = float(np.clip(center[0], half, w - half))
        cy = float(np.clip(center[1], half, h - half))
        roi = cv2.getRectSubPix(frame, (self.roi_size, self.roi_size), (cx, cy))
        if roi is None:
            logging.warning("cv2.getRectSubPix failed; returning padded ROI.")
            roi = np.zeros((self.roi_size, self.roi_size, 3), dtype=frame.dtype)
        return roi

    def _estimate_mouth_center(
        self, frame: np.ndarray, fallback: Optional[Tuple[float, float]], face_detector
    ) -> Optional[Tuple[float, float]]:
        
        # MediaPipe needs RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]

        if not self._use_tasks_api:
            # Old solutions API
            results = face_detector.process(rgb)
            if not results.multi_face_landmarks:
                return fallback
            # Get the first face
            face_landmarks = results.multi_face_landmarks[0]
            
            # Calculate center of mouth
            # We average the x and y coordinates of all mouth landmarks
            sum_x = 0.0
            sum_y = 0.0
            count = 0

            for idx in self.mouth_indices:
                lm = face_landmarks.landmark[idx]
                sum_x += lm.x * w
                sum_y += lm.y * h
                count += 1
            
            if count == 0:
                return fallback

            return (sum_x / count, sum_y / count)
        else:
            # New Tasks API
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            detection_result = face_detector.detect(mp_image)
            
            if not detection_result.face_landmarks:
                return fallback
            
            # Get the first face
            face_landmarks = detection_result.face_landmarks[0]
            
            # Calculate center of mouth
            # Tasks API uses normalized coordinates (0-1) like the old API
            sum_x = 0.0
            sum_y = 0.0
            count = 0

            for idx in self.mouth_indices:
                if idx < len(face_landmarks):
                    lm = face_landmarks[idx]
                    sum_x += lm.x * w
                    sum_y += lm.y * h
                    count += 1
            
            if count == 0:
                return fallback

            return (sum_x / count, sum_y / count)
