import os
import urllib.request
import cv2
import numpy as np
import matplotlib.pyplot as plt

MODELS_DIR = "independent_models"
os.makedirs(MODELS_DIR, exist_ok=True)

YUNET_URL = "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"


yunet_path = os.path.join(MODELS_DIR, "yunet.onnx")
sface_path = os.path.join(MODELS_DIR, "sface.onnx")

if not os.path.exists(yunet_path):
    print("Downloading independent YuNet detector...")
    urllib.request.urlretrieve(YUNET_URL, yunet_path)
if not os.path.exists(sface_path):
    print("Downloading independent OpenCV SFace recognizer...")
    urllib.request.urlretrieve(SFACE_URL, sface_path)


def extract_sface_feature(img_path: str):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Could not read {img_path}")
    h, w, _ = img.shape
    detector = cv2.FaceDetectorYN.create(yunet_path, "", (w, h), 0.6, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(sface_path, "")

    _, faces = detector.detect(img)
    if faces is None or len(faces) == 0:
        return img, None
    aligned = recognizer.alignCrop(img, faces[0])
    feat = recognizer.feature(aligned)
    return img, feat


def compare_images(clean_path: str, protected_path: str):
    img1, feat1 = extract_sface_feature(clean_path)
    img2, feat2 = extract_sface_feature(protected_path)

    if feat1 is None:
        print("Error: No face found in clean reference image.")
        return

    recognizer = cv2.FaceRecognizerSF.create(sface_path, "")

    if feat2 is None:
        score = 0.0
        verdict = "DETECTOR BYPASSED (YuNet could not locate face)"
    else:
        score = recognizer.match(feat1, feat2, cv2.FaceRecognizerSF_FR_COSINE)
        # OpenCV SFace official cosine threshold is 0.363
        verdict = "PROTECTED (Different Person)" if score < 0.363 else "UNPROTECTED (Same Person)"

    # Create amplified pixel perturbation heatmap
    img1_resized = cv2.resize(img1, (300, 300))
    img2_resized = cv2.resize(img2, (300, 300))
    diff_heatmap = np.clip(np.abs(img1_resized.astype(np.float32) - img2_resized.astype(np.float32)) * 8.0, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    axes[0].imshow(cv2.cvtColor(img1_resized, cv2.COLOR_BGR2RGB))
    axes[0].set_title("1. Original Clean Photo")
    axes[0].axis("off")

    axes[1].imshow(cv2.cvtColor(img2_resized, cv2.COLOR_BGR2RGB))
    axes[1].set_title("2. Protected / Sticker Photo")
    axes[1].axis("off")

    axes[2].imshow(cv2.cvtColor(diff_heatmap, cv2.COLOR_BGR2RGB))
    axes[2].set_title("3. Amplified Adversarial Pattern (8x)")
    axes[2].axis("off")

    plt.suptitle(f"Independent OpenCV SFace Score: {score:.3f} (Threshold: 0.363) -> {verdict}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/independent_verification_report.png", dpi=200)
    print(f"\nResult: {verdict} | Cosine Score: {score:.3f} (Match threshold >= 0.363)")
    print("Saved visual comparison report to outputs/independent_verification_report.png")
    plt.show()


if __name__ == "__main__":
    # Replace these two filenames with your actual test images
    clean_img = input("Enter path to CLEAN selfie (e.g., selfie1.jpg): ").strip().strip('"')
    protected_img = input("Enter path to PROTECTED/STICKER photo (e.g., outputs/cloaked_photo.png): ").strip().strip('"')
    compare_images(clean_img, protected_img)
