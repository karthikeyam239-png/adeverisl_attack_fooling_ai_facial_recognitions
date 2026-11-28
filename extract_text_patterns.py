import json
import os
import cv2
import numpy as np

YUNET_PATH = os.path.join("independent_models", "yunet.onnx")
SFACE_PATH = os.path.join("independent_models", "sface.onnx")


def analyze_image_patterns(clean_path: str, protected_path: str):
    img1 = cv2.imread(clean_path)
    img2 = cv2.imread(protected_path)
    if img1 is None or img2 is None:
        raise FileNotFoundError("Check your image paths.")

    h1, w1, _ = img1.shape
    h2, w2, _ = img2.shape

    det1 = cv2.FaceDetectorYN.create(YUNET_PATH, "", (w1, h1), 0.6, 0.3, 5000)
    det2 = cv2.FaceDetectorYN.create(YUNET_PATH, "", (w2, h2), 0.6, 0.3, 5000)
    rec = cv2.FaceRecognizerSF.create(SFACE_PATH, "")

    _, faces1 = det1.detect(img1)
    _, faces2 = det2.detect(img2)

    if faces1 is None or len(faces1) == 0:
        print("No face detected in clean image.")
        return

    aligned1 = rec.alignCrop(img1, faces1)
    vec1 = rec.feature(aligned1).flatten()

    if faces2 is None or len(faces2) == 0:
        vec2 = np.zeros_like(vec1)
        cos_sim = 0.0
        l2_dist = float(np.linalg.norm(vec1))
        det_conf2 = 0.0
    else:
        aligned2 = rec.alignCrop(img2, faces2)
        vec2 = rec.feature(aligned2).flatten()
        cos_sim = float(rec.match(vec1.reshape(1, -1), vec2.reshape(1, -1), cv2.FaceRecognizerSF_FR_COSINE))
        l2_dist = float(rec.match(vec1.reshape(1, -1), vec2.reshape(1, -1), cv2.FaceRecognizerSF_FR_NORM_L2))
        det_conf2 = float(faces2[0,-1])

    # Pixel & Signal Quality Metrics (aligned 112x112 face crop)
    a1_f = aligned1.astype(np.float32)
    a2_f = aligned2.astype(np.float32) if (faces2 is not None and len(faces2) > 0) else np.zeros_like(a1_f)
    diff = np.abs(a1_f - a2_f)
    mse = float(np.mean((a1_f - a2_f) ** 2))
    psnr = float(10.0 * np.log10((255.0 ** 2) / max(mse, 1e-8)))
    linf = float(np.max(diff))
    mean_pixel_shift = float(np.mean(diff))

    # Sign-Flip Count across the 128-D AI Recognition Pattern
    sign_flips = int(np.sum(np.sign(vec1) != np.sign(vec2)))

    report_lines = [
        "====================================================================",
        "   AI FACIAL RECOGNITION PATTERN & PERTURBATION TEXT REPORT",
        "====================================================================",
        f"Clean Image Path          : {clean_path}",
        f"Protected Image Path      : {protected_path}",
        f"Detector Confidence       : Clean = {faces1[0,-1]:.4f} | Protected = {det_conf2:.4f}",
        "",
        "--- 1. IDENTITY RECOGNITION METRICS (OpenCV SFace 128-D Space) ---",
        f"Cosine Similarity Score   : {cos_sim:.4f}  (Match Threshold >= 0.3630)",
        f"L2 Euclidean Distance     : {l2_dist:.4f}  (Match Threshold <= 1.1280)",
        f"Feature Sign Flips        : {sign_flips} / {len(vec1)} dimensions inverted ({sign_flips/len(vec1)*100:.1f}%)",
        f"Final AI Verdict          : {'PROTECTED / IDENTITY BYPASSED' if cos_sim < 0.363 else 'UNPROTECTED / MATCHED'}",
        "",
        "--- 2. PIXEL & IMPERCEPTIBILITY METRICS ---",
        f"Mean Pixel Shift (0-255)  : {mean_pixel_shift:.2f}",
        f"Max L-inf Shift (0-255)   : {linf:.2f}",
        f"PSNR (Visual Quality)     : {psnr:.2f} dB (>30 dB = imperceptible to human eye)",
        "",
        "--- 3. RAW AI EMBEDDING PATTERN VECTORS (First 16 of 128 Dimensions) ---",
        "Clean Face Vector     : " + ", ".join(f"{x:+.4f}" for x in vec1[:16]),
        "Protected Face Vector : " + ", ".join(f"{x:+.4f}" for x in vec2[:16]),
        "Delta (Shift) Vector  : " + ", ".join(f"{x:+.4f}" for x in (vec2[:16] - vec1[:16])),
        "====================================================================",
    ]

    report_text = "\n".join(report_lines)
    print(report_text)

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/pattern_analysis_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    with open("outputs/pattern_analysis_report.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "cosine_similarity": round(cos_sim, 4),
                "l2_distance": round(l2_dist, 4),
                "sign_flips_out_of_128": sign_flips,
                "psnr_db": round(psnr, 2),
                "mean_pixel_shift": round(mean_pixel_shift, 2),
                "clean_embedding_128d": [round(float(x), 5) for x in vec1],
                "protected_embedding_128d": [round(float(x), 5) for x in vec2],
            },
            f,
            indent=2,
        )
    print("\nSaved full text report to outputs/pattern_analysis_report.txt and outputs/pattern_analysis_report.json")


if __name__ == "__main__":
    c_path = input("Enter CLEAN image path: ").strip().strip('"')
    p_path = input("Enter PROTECTED image path: ").strip().strip('"')
    analyze_image_patterns(c_path, p_path)
