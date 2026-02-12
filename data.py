from typing import Tuple, List, Dict, Optional, Any
import logging
import torch
from torch.utils.data import Dataset
import os
import json
import cv2
import numpy as np

from .preprocess import MouthROIPreprocessor


def read_video_frames_bgr(path: str, fallback_hw: int = 128) -> np.ndarray:
    """Read raw video frames in BGR format."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        logging.warning("Failed to open video %s. Returning blank frames.", path)
        return np.zeros((1, fallback_hw, fallback_hw, 3), dtype=np.uint8)

    frames: List[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        cap.release()

    if len(frames) == 0:
        logging.warning("No frames decoded for %s. Returning blank frames.", path)
        frames = [np.zeros((fallback_hw, fallback_hw, 3), dtype=np.uint8)]

    return np.stack(frames, axis=0)


def bgr_to_gray_resized(frames: np.ndarray, img_size: int) -> np.ndarray:
    """Convert BGR frames to grayscale and resize to img_size."""
    gray_frames: List[np.ndarray] = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (img_size, img_size), interpolation=cv2.INTER_AREA)
        gray_frames.append(gray)

    if len(gray_frames) == 0:
        gray_frames = [np.zeros((img_size, img_size), dtype=np.uint8)]

    return np.stack(gray_frames, axis=0)


def create_mouth_preprocessor(
    split: str, img_size: int, preprocess_cfg: Optional[Dict[str, Any]] = None
) -> Optional[MouthROIPreprocessor]:
    """Factory that builds the SwinLip ROI preprocessor based on config + split."""
    cfg = preprocess_cfg or {}
    enabled = cfg.get("enabled", True)
    if not enabled:
        return None

    roi_size = int(cfg.get("roi_size", 96))
    crop_size = int(cfg.get("crop_size", img_size))
    mean = float(cfg.get("normalize_mean", 0.5))
    std = float(cfg.get("normalize_std", 0.5))
    flip_prob = float(cfg.get("horizontal_flip_prob", 0.5 if split == "train" else 0.0))
    augment = bool(cfg.get("augment", split == "train"))
    detector_device = cfg.get("detector_device")

    return MouthROIPreprocessor(
        roi_size=roi_size,
        crop_size=crop_size,
        augment=augment,
        flip_prob=flip_prob,
        mean=mean,
        std=std,
        detector_device=detector_device,
    )

class LRWDataset(Dataset):
    """Generic loader for LRW style preprocessed tensors.

    Expected directory structure:
      root/
        train|val|test/
          features/<clip_id>.pt      # Tensor [T, 88, 88] grayscale ROI
          labels.json                # {"clip_id": class_index}
        classes.json                 # ["word0", "word1", ...]

    Each .pt should be float32 torch tensor normalized to a reasonable range.
    """

    def __init__(self, root: str, split: str = "train"):
        super().__init__()
        self.root = root
        self.split = split
        split_dir = os.path.join(root, split)
        self.features_dir = os.path.join(split_dir, "features")
        with open(os.path.join(split_dir, "labels.json"), "r", encoding="utf-8") as f:
            self.labels: Dict[str, int] = json.load(f)
        with open(os.path.join(root, "classes.json"), "r", encoding="utf-8") as f:
            self.classes: List[str] = json.load(f)
        self.clip_ids = list(self.labels.keys())

    def __len__(self) -> int:
        return len(self.clip_ids)

    def __getitem__(self, idx: int):
        cid = self.clip_ids[idx]
        x = torch.load(os.path.join(self.features_dir, f"{cid}.pt"))
        y = self.labels[cid]
        return x, y

    @property
    def num_classes(self) -> int:
        return len(self.classes)


class CharTokenizer:
    def __init__(self, charset: Optional[str] = None):
        if charset is None:
            charset = "_ 'abcdefghijklmnopqrstuvwxyz"
        self.chars = list(dict.fromkeys(charset))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.itos = {i: c for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str) -> List[int]:
        return [self.stoi.get(c.lower(), self.stoi[" "]) for c in text]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.itos[i] for i in ids)


class LRSCTCDataset(Dataset):
    """CTC dataset for LRS2 with pre-extracted ROI tensors and transcripts.

    Expected directory structure:
      root/
        train|val|test/
          features/<clip_id>.pt  # [T,88,88]
          transcripts.json       # {"clip_id": "text"}
    """

    def __init__(self, root: str, split: str = "train", tokenizer: Optional[CharTokenizer] = None):
        self.root = root
        self.split = split
        self.features_dir = os.path.join(root, split, "features")
        with open(os.path.join(root, split, "transcripts.json"), "r", encoding="utf-8") as f:
            self.transcripts: Dict[str, str] = json.load(f)
        self.ids = list(self.transcripts.keys())
        self.tokenizer = tokenizer or CharTokenizer()

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        cid = self.ids[idx]
        x = torch.load(os.path.join(self.features_dir, f"{cid}.pt"))
        text = self.transcripts[cid]
        labels = torch.tensor(self.tokenizer.encode(text), dtype=torch.long)
        return x, labels


def ctc_collate(batch):
    xs, ys = zip(*batch)
    B = len(xs)
    T = max(x.shape[0] for x in xs)
    H, W = xs[0].shape[-2:]
    xpad = torch.zeros(B, T, H, W)
    xlen = torch.tensor([x.shape[0] for x in xs], dtype=torch.long)
    for i, x in enumerate(xs):
        xpad[i, : x.shape[0]] = x
    ycat = torch.cat(ys)
    ylen = torch.tensor([y.numel() for y in ys], dtype=torch.long)
    return xpad, ycat, xlen, ylen


class LRWRawDataset(Dataset):
    """Loader for raw LRW folders that applies the SwinLip preprocessing pipeline."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        img_size: int = 88,
        allowed_words: Optional[List[str]] = None,
        preprocess_cfg: Optional[Dict[str, Any]] = None,
        preprocessor: Optional[MouthROIPreprocessor] = None,
    ):
        super().__init__()
        self.root = root
        self.split = split
        self.img_size = img_size
        self.preprocessor = preprocessor or create_mouth_preprocessor(split, img_size, preprocess_cfg)
        self._fallback_hw = max(self.img_size, getattr(self.preprocessor, "roi_size", self.img_size))

        words = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
        words.sort()

        if allowed_words:
            normalized = {w.lower(): w for w in words}
            filtered = []
            missing = []
            for req in allowed_words:
                key = req.lower()
                if key in normalized:
                    filtered.append(normalized[key])
                else:
                    missing.append(req)
            if missing:
                raise ValueError(
                    f"LRWRawDataset: requested words not found in dataset root {root}: {missing}"
                )
            self.classes = filtered
        else:
            self.classes = words

        self.class_to_index: Dict[str, int] = {w: i for i, w in enumerate(self.classes)}

        self.samples: List[Tuple[str, int]] = []
        valid_exts = {".mp4", ".avi", ".mov", ".mkv"}
        for word in self.classes:
            split_dir = os.path.join(root, word, split)
            if not os.path.isdir(split_dir):
                continue
            for name in os.listdir(split_dir):
                path = os.path.join(split_dir, name)
                if not os.path.isfile(path):
                    continue
                ext = os.path.splitext(name)[1].lower()
                if ext in valid_exts:
                    self.samples.append((path, self.class_to_index[word]))

        if len(self.samples) == 0:
            raise RuntimeError(f"No video samples found in '{root}' for split '{split}'.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        frames_bgr = read_video_frames_bgr(path, fallback_hw=self._fallback_hw)
        if self.preprocessor is not None:
            frames = self.preprocessor(frames_bgr)
        else:
            # If preprocessing is disabled via config, just resize
            frames = bgr_to_gray_resized(frames_bgr, self.img_size).astype(np.float32) / 255.0
        x = torch.from_numpy(frames).float()
        return x, label

    @property
    def num_classes(self) -> int:
        return len(self.classes)


class LRS2RawCTCDataset(Dataset):
    """Loader for raw LRS2 structure that applies the SwinLip preprocessing pipeline."""

    def __init__(
        self,
        root: str,
        split: str = "train",
        img_size: int = 88,
        tokenizer: Optional[CharTokenizer] = None,
        preprocess_cfg: Optional[Dict[str, Any]] = None,
        preprocessor: Optional[MouthROIPreprocessor] = None,
    ):
        super().__init__()
        self.root = root
        self.split = split
        self.img_size = img_size
        self.tokenizer = tokenizer or CharTokenizer()
        self.preprocessor = preprocessor or create_mouth_preprocessor(split, img_size, preprocess_cfg)
        self._fallback_hw = max(self.img_size, getattr(self.preprocessor, "roi_size", self.img_size))

        self.subfolder = "pretrain" if split == "pretrain" else "main"

        split_list_path = os.path.join(root, f"{split}.txt")
        if not os.path.isfile(split_list_path):
            raise FileNotFoundError(f"Missing split list: {split_list_path}")

        # Each line in official LRS2 split lists is of the form:
        #   "<video_id>/<clip_id> <label>"
        # (e.g. "6330311066473698535/00011 NF"). We only need the
        # "<video_id>/<clip_id>" part to construct paths.
        raw_ids: List[str] = []
        with open(split_list_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rel = line.split()[0]  # drop trailing label token(s)
                raw_ids.append(rel)

        # Keep only samples where both video and transcript exist (avoids crash on bad/missing LRS2 entries)
        self.ids: List[str] = []
        for rel in raw_ids:
            base = os.path.join(self.root, self.subfolder, rel)
            if os.path.isfile(base + ".mp4") and os.path.isfile(base + ".txt"):
                self.ids.append(rel)
            else:
                logging.warning(
                    "Skipping missing LRS2 sample: %s (missing .mp4 or .txt)",
                    rel,
                )
        skipped = len(raw_ids) - len(self.ids)
        if skipped:
            logging.warning(
                "LRS2 %s: skipped %d/%d entries with missing files.",
                split, skipped, len(raw_ids),
            )
        if len(self.ids) == 0:
            raise RuntimeError(
                f"No valid samples in {split_list_path} (all entries had missing .mp4 or .txt under {self.root}). "
                "Check that data.root (or LRS2_DATASET_ROOT) points to the LRS2 folder containing main/, train.txt, val.txt, and test.txt."
            )

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        rel = self.ids[idx]
        base = os.path.join(self.root, self.subfolder, rel)
        video_path = base + ".mp4"
        text_path = base + ".txt"

        frames_bgr = read_video_frames_bgr(video_path, fallback_hw=self._fallback_hw)
        if self.preprocessor is not None:
            frames_np = self.preprocessor(frames_bgr)
        else:
            # If preprocessing is disabled via config, just resize
            frames_np = bgr_to_gray_resized(frames_bgr, self.img_size).astype(np.float32) / 255.0
        x = torch.from_numpy(frames_np).float()

        if not os.path.isfile(text_path):
            raise FileNotFoundError(f"Transcript not found for sample: {text_path}")
        with open(text_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        
        # Parse text file format: "Text:  <sentence>\nConf:  <number>"
        text = ""
        for line in lines:
            line = line.strip()
            if line.startswith("Text:"):
                # Extract text after "Text:" prefix
                text = line.split("Text:", 1)[1].strip()
                break
        
        if not text:
            raise ValueError(f"Could not parse text from transcript file: {text_path}")

        labels = torch.tensor(self.tokenizer.encode(text), dtype=torch.long)
        return x, labels


def pad_collate_word(batch):
    xs, ys = zip(*batch)
    B = len(xs)
    T = max(x.shape[0] for x in xs)
    H, W = xs[0].shape[-2:]
    xpad = torch.zeros(B, T, H, W, dtype=xs[0].dtype)
    for i, x in enumerate(xs):
        xpad[i, : x.shape[0]] = x
    y = torch.tensor(ys, dtype=torch.long)
    return xpad, y
