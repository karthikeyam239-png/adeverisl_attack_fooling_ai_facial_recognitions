import os
import glob
import cv2
import numpy as np

INPUT_DIR = "raw_photos"
OUTPUT_DIR = "aligned_dataset"
OUT_SIZE = 160

# Canonical 5-landmark template scaled for 160x160 (derived from standard 112x112 ArcFace template)
CANONICAL_5PTS_112 = np.array([
    [38.2946, 51.6963],  # Left eye
    [73.5318, 51.5014],  # Right eye
    [56.0252, 71.7366],  # Nose tip
    [41.5493, 92.3655],  # Left mouth corner
    [70.7299, 92.2041],  # Right mouth corner
], dtype=np.float32)

SCALE = OUT_SIZE / 112.0
CANONICAL_5PTS_160 = CANONICAL_5PTS_112 * SCALE


def align_and_save_all():
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        paths.extend(glob.glob(os.path.join(INPUT_DIR, ext)))

    if not paths:
        print(f"[!] Place your downloaded photos inside '{INPUT_DIR}/' and run again.")
        return

    detector = cv2.FaceDetectorYN.create("independent_models/yunet.onnx", "", (320, 320))

    for idx, path in enumerate(sorted(paths), start=1):
        img = cv2.imread(path)
        if img is None:
            print(f"[SKIP] Could not read: {path}")
            continue

        h, w = img.shape[:2]
        detector.setInputSize((w, h))
        _, faces = detector.detect(img)

        if faces is None or len(faces) == 0:
            print(f"[SKIP] No face detected in: {os.path.basename(path)}")
            continue

        # Take the highest-confidence face (row 0) and extract its 5 (x, y) landmarks
        best_face = faces[0]
        src_pts = best_face[4:14].reshape(5, 2).astype(np.float32)

        # Estimate similarity transform (rotation + uniform scale + translation, no shear)
        M, _ = cv2.estimateAffinePartial2D(src_pts, CANONICAL_5PTS_160)
        aligned_160 = cv2.warpAffine(img, M, (OUT_SIZE, OUT_SIZE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)

        out_path = os.path.join(OUTPUT_DIR, f"person_aligned_{idx}.png")
        cv2.imwrite(out_path, aligned_160)
        print(f"[OK] Saved {out_path} ({OUT_SIZE}x{OUT_SIZE}) from {os.path.basename(path)}")


if __name__ == "__main__":
    align_and_save_all()
