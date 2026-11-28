import os
import numpy as np
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

REF_EMBEDDING_PATH = os.path.join(DATA_DIR, "reference_embedding.pt")
PATCH_PNG_PATH = os.path.join(OUTPUT_DIR, "optimized_wearable_patch.png")
CLOAKED_PNG_PATH = os.path.join(OUTPUT_DIR, "cloaked_photo.png")
PDF_SHEET_PATH = os.path.join(OUTPUT_DIR, "privacy_pattern_sheet.pdf")

IMAGE_SIZE = 160
MATCH_THRESHOLD = 0.60
DEFAULT_LR = 0.03
EOT_SAMPLES = 8
TV_WEIGHT = 1.5
EPSILON_DIGITAL = 12 / 255.0
DEFAULT_IP_CAM_URL = "http://192.168.1"


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_wearable_mask(template_type: str = "eyeglass_frame", size: int = IMAGE_SIZE) -> np.ndarray:
    """
    Creates a normalized [0, 1] binary mask (1, H, W) in aligned 160x160 face space.
    - 'eyeglass_frame': Upper rim, bridge, and side temples around eye region (y: 48..76) with open eye cutouts.
    - 'hat_brim': Forehead band region (y: 14..42, x: 24..136).
    """
    mask = np.zeros((size, size), dtype=np.float32)

    if template_type == "hat_brim":
        y1, y2 = int(size * 0.08), int(size * 0.26)
        x1, x2 = int(size * 0.15), int(size * 0.85)
        mask[y1:y2, x1:x2] = 1.0
    else:
        # Top brow bar across both lenses
        mask[int(size * 0.30):int(size * 0.36), int(size * 0.12):int(size * 0.88)] = 1.0
        # Bottom frame rims
        mask[int(size * 0.45):int(size * 0.49), int(size * 0.15):int(size * 0.44)] = 1.0
        mask[int(size * 0.45):int(size * 0.49), int(size * 0.56):int(size * 0.85)] = 1.0
        # Nose bridge & outer frame sides
        mask[int(size * 0.35):int(size * 0.43), int(size * 0.44):int(size * 0.56)] = 1.0
        mask[int(size * 0.30):int(size * 0.49), int(size * 0.12):int(size * 0.17)] = 1.0
        mask[int(size * 0.30):int(size * 0.49), int(size * 0.83):int(size * 0.88)] = 1.0

    return mask[np.newaxis, :, :]
