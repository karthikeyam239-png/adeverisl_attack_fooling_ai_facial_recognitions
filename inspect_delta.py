import os
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from embedding_engine import FaceEmbeddingEngine


def analyze_perturbation(orig_path: str, cloaked_path: str, amplify: float = 15.0):
    if not os.path.exists(orig_path) or not os.path.exists(cloaked_path):
        print(f"[!] File not found:\n  Orig   : {orig_path}\n  Cloaked: {cloaked_path}")
        return

    # Align the original image with the exact same MTCNN aligner used by app.py
    engine = FaceEmbeddingEngine()
    pil_orig = Image.open(orig_path).convert("RGB")
    aligned_tensor = engine.align_face(pil_orig)
    if aligned_tensor is None:
        print("[!] No face detected in original image.")
        return

    orig_rgb = (aligned_tensor.permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.float32)

    cloaked_bgr = cv2.imread(cloaked_path)
    cloaked_rgb = cv2.cvtColor(cloaked_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    if orig_rgb.shape != cloaked_rgb.shape:
        cloaked_rgb = cv2.resize(cloaked_rgb, (orig_rgb.shape[1], orig_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Exact pixel-for-pixel difference (delta = cloaked - aligned_original)
    delta = cloaked_rgb - orig_rgb
    abs_delta = np.abs(delta)

    mse = (delta ** 2).mean()
    psnr = 20 * np.log10(255.0 / np.sqrt(mse)) if mse > 0 else float("inf")

    print("\n" + "=" * 55)
    print(" EXACT ALIGNED PIXEL PERTURBATION REPORT")
    print("=" * 55)
    print(f"Max Pixel Shift (L_inf) : {abs_delta.max():.2f} / 255")
    print(f"Mean Absolute Shift (L1): {abs_delta.mean():.2f} / 255")
    print(f"Visual Quality (PSNR)   : {psnr:.2f} dB  (> 40 dB = Invisible)")
    print("=" * 55 + "\n")

    amplified_signed = np.clip(128.0 + delta * amplify, 0, 255).astype(np.uint8)
    pixel_magnitude = abs_delta.mean(axis=2)

    fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(18, 5))
    fig.suptitle(
        f"Exact Pixel Perturbation | Max Shift: {abs_delta.max():.1f}/255 | Mean Shift: {abs_delta.mean():.2f}/255 | PSNR: {psnr:.1f} dB",
        fontsize=13,
        fontweight="bold",
    )

    ax1.imshow(orig_rgb.astype(np.uint8))
    ax1.set_title("1. Aligned Original (160x160)")
    ax1.axis("off")

    ax2.imshow(cloaked_rgb.astype(np.uint8))
    ax2.set_title("2. Cloaked Image (160x160)")
    ax2.axis("off")

    ax3.imshow(amplified_signed)
    ax3.set_title(f"3. Added Data ({int(amplify)}x Amplified)\n(Gray = 0 change)")
    ax3.axis("off")

    im = ax4.imshow(pixel_magnitude, cmap="inferno", vmin=0, vmax=max(10.0, pixel_magnitude.max()))
    ax4.set_title("4. Perturbation Heatmap\n(Dark = Untouched Skin)")
    ax4.axis("off")
    plt.colorbar(im, ax=ax4, fraction=0.046, pad=0.04, label="Pixel Shift (0-255)")

    plt.tight_layout()
    plt.show()



if __name__ == "__main__":
    orig_in = input("Enter original image path: ").strip()
    cloaked_in = input("Enter cloaked image path [outputs/cloaked_photo.png]: ").strip() or "outputs/cloaked_photo.png"
    analyze_perturbation(orig_in, cloaked_in, amplify=15.0)
