import math
import os
from typing import Dict, Generator
import numpy as np
from PIL import Image
import torch
import cv2
import torch.nn.functional as F

from cloak_detector import load_cloak_detector
from config import IMAGE_SIZE, create_wearable_mask
from embedding_engine import FaceEmbeddingEngine
from sface_surrogate import NativeSFacePyTorch

_SFACE_TORCH_MODEL = None
def get_sface_surrogate(device: torch.device):
    global _SFACE_TORCH_MODEL
    if _SFACE_TORCH_MODEL is not None:
        return _SFACE_TORCH_MODEL
    sface_path = os.path.join("independent_models", "sface.onnx")
    if os.path.exists(sface_path):
        try:
            model = NativeSFacePyTorch(sface_path).to(device).eval()
            for p in model.parameters():
                p.requires_grad_(False)
            _SFACE_TORCH_MODEL = model
            print("[OK] NativeSFacePyTorch loaded with exact sface.onnx weights!")
        except Exception as e:
            print(f"[WARNING] NativeSFacePyTorch failed: {e}")
            _SFACE_TORCH_MODEL = None
    return _SFACE_TORCH_MODEL



def get_sface_align_theta(orig_tensor_1chw: torch.Tensor):
    """Computes OpenCV YuNet + SFace's exact 112x112 alignCrop matrix as a PyTorch affine grid."""
    rgb_np = (orig_tensor_1chw.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
    bgr_np = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
    h, w = bgr_np.shape[:2]

    det = cv2.FaceDetectorYN.create("independent_models/yunet.onnx", "", (w, h))
    _, faces = det.detect(bgr_np)
    if faces is None or len(faces) == 0:
        print("[WARNING] YuNet found no face for SFace align grid.")
        return None

    first_face = faces[0]
    src_pts = first_face[4:14].reshape(5, 2).astype(np.float32)
    dst_pts = np.array([
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ], dtype=np.float32)

    M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts)
    if M is None:
        return None

    A = np.vstack([M, [0.0, 0.0, 1.0]])
    N_src = np.array([[2.0 / w, 0.0, -1.0], [0.0, 2.0 / h, -1.0], [0.0, 0.0, 1.0]])
    N_dst = np.array([[2.0 / 112.0, 0.0, -1.0], [0.0, 2.0 / 112.0, -1.0], [0.0, 0.0, 1.0]])
    theta_inv = np.linalg.inv(N_dst @ A @ np.linalg.inv(N_src))[:2, :]
    print("[OK] SFace 112x112 alignCrop grid locked!")
    return torch.from_numpy(theta_inv).float().unsqueeze(0).to(orig_tensor_1chw.device)


def compute_face_focused_jnd_mask(img: torch.Tensor, min_ratio: float = 0.20) -> torch.Tensor:
    """
    Focuses perturbation inside facial textures (eyes, brows, nose, beard, hair)
    and suppresses smooth cheek/forehead skin AND outer non-face borders.
    """
    _, _, h, w = img.shape
    gray = 0.299 * img[:, 0:1] + 0.587 * img[:, 1:2] + 0.114 * img[:, 2:3]

    sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=img.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=img.device).view(1, 1, 3, 3)

    gx = F.conv2d(gray, sobel_x, padding=1)
    gy = F.conv2d(gray, sobel_y, padding=1)
    edge_mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)

    local_mean = F.avg_pool2d(gray, kernel_size=5, stride=1, padding=2)
    local_var = torch.sqrt(F.avg_pool2d((gray - local_mean) ** 2, kernel_size=5, stride=1, padding=2) + 1e-8)

    # Central facial Gaussian prior so budget isn't wasted on shirt collar/background
    yy = torch.linspace(-1.0, 1.0, h, device=img.device).view(1, 1, h, 1)
    xx = torch.linspace(-1.0, 1.0, w, device=img.device).view(1, 1, 1, w)
    face_center_weight = torch.exp(-(xx ** 2 / 0.45 + yy ** 2 / 0.55))

    complexity = F.avg_pool2d((edge_mag + 1.5 * local_var) * face_center_weight, kernel_size=5, stride=1, padding=2)

    c_min = complexity.min()
    c_80 = torch.quantile(complexity, 0.80)
    norm_mask = ((complexity - c_min) / (c_80 - c_min + 1e-8)).clamp(0.0, 1.0)
    jnd_mask = (min_ratio + (1.0 - min_ratio) * norm_mask) * (0.4 + 0.6 * face_center_weight)

    channel_weights = torch.tensor([1.0, 0.85, 1.10], device=img.device).view(1, 3, 1, 1)
    return (jnd_mask * channel_weights).clamp(min_ratio * 0.5, 1.05)


def tensor_to_pil(tensor_3chw: torch.Tensor) -> Image.Image:
    if tensor_3chw.ndim == 4:
        tensor_3chw = tensor_3chw.squeeze(0)
    arr = (tensor_3chw.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def total_variation_loss(patch: torch.Tensor) -> torch.Tensor:
    tv_h = torch.abs(patch[:, :, 1:, :] - patch[:, :, :-1, :]).mean()
    tv_w = torch.abs(patch[:, :, :, 1:] - patch[:, :, :, :-1]).mean()
    return tv_h + tv_w


def ssim_loss(img1: torch.Tensor, img2: torch.Tensor, window_size: int = 7) -> torch.Tensor:
    """Differentiable Structural Similarity (1 - SSIM) loss to prevent visible artifacts."""
    pad = window_size // 2
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    mu1 = F.avg_pool2d(img1, window_size, stride=1, padding=pad)
    mu2 = F.avg_pool2d(img2, window_size, stride=1, padding=pad)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.avg_pool2d(img1 * img1, window_size, stride=1, padding=pad) - mu1_sq
    sigma2_sq = F.avg_pool2d(img2 * img2, window_size, stride=1, padding=pad) - mu2_sq
    sigma12 = F.avg_pool2d(img1 * img2, window_size, stride=1, padding=pad) - mu1_mu2

    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-8
    )
    return (1.0 - ssim_map).mean()


def apply_input_diversity(img: torch.Tensor, prob: float = 0.7) -> torch.Tensor:
    """DI-FGSM random resize & padding to boost black-box transferability to SFace/ArcFace."""
    if torch.rand(1).item() > prob:
        return img
    _, _, h, w = img.shape
    rnd_size = int(torch.randint(int(h * 0.85), h + 1, (1,)).item())
    rescaled = F.interpolate(img, size=(rnd_size, rnd_size), mode="bilinear", align_corners=False)

    pad_h = h - rnd_size
    pad_w = w - rnd_size
    pad_top = int(torch.randint(0, pad_h + 1, (1,)).item())
    pad_left = int(torch.randint(0, pad_w + 1, (1,)).item())
    padded = F.pad(rescaled, (pad_left, pad_w - pad_left, pad_top, pad_h - pad_top), mode="reflect")
    return padded


def apply_eot_transforms(batch_imgs: torch.Tensor) -> torch.Tensor:
    """Applies differentiable Expectation Over Transformation (rotation, scale, brightness/contrast)."""
    b, c, h, w = batch_imgs.shape
    device = batch_imgs.device

    angles = (torch.rand(b, device=device) * 20.0 - 10.0) * (math.pi / 180.0)
    scales = torch.rand(b, device=device) * 0.12 + 0.94
    tx = torch.rand(b, device=device) * 0.08 - 0.04
    ty = torch.rand(b, device=device) * 0.08 - 0.04

    cos_a = torch.cos(angles) * scales
    sin_a = torch.sin(angles) * scales

    theta = torch.zeros((b, 2, 3), device=device)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, batch_imgs.size(), align_corners=False)
    warped = F.grid_sample(batch_imgs, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    contrast = torch.rand((b, 1, 1, 1), device=device) * 0.25 + 0.88
    brightness = torch.rand((b, 1, 1, 1), device=device) * 0.16 - 0.08
    jittered = (warped * contrast + brightness).clamp(0.0, 1.0)
    return jittered


def tensor_to_pil(tensor_3chw: torch.Tensor) -> Image.Image:
    if tensor_3chw.ndim == 4:
        tensor_3chw = tensor_3chw.squeeze(0)
    arr = (tensor_3chw.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
    return Image.fromarray(arr)


def optimize_wearable_patch(
    engine: FaceEmbeddingEngine,
    enrolled_data: dict,
    template_type: str = "eyeglass_frame",
    iterations: int = 200,
    lr: float = 0.03,
    tv_weight: float = 1.5,
    eot_samples: int = 8,
) -> Generator[Dict, None, None]:
    device = engine.device
    ref_faces = enrolled_data["aligned_faces"].to(device)
    target_wb = enrolled_data["wb_embedding"].to(device)
    target_bb = enrolled_data["bb_embedding"].to(device)

    mask_np = create_wearable_mask(template_type, IMAGE_SIZE)
    mask = torch.from_numpy(mask_np).unsqueeze(0).to(device)

    patch = torch.rand((1, 3, IMAGE_SIZE, IMAGE_SIZE), device=device)
    patch.requires_grad_(True)
    optimizer = torch.optim.Adam([patch], lr=lr)

    for step in range(1, iterations + 1):
        optimizer.zero_grad()

        idx = torch.randint(0, ref_faces.shape[0], (eot_samples,), device=device)
        base_batch = ref_faces[idx]

        clamped_patch = patch.clamp(0.0, 1.0)
        composed = base_batch * (1.0 - mask) + clamped_patch * mask
        eot_batch = apply_eot_transforms(composed)

        normed = engine.preprocess_for_facenet(eot_batch)
        emb_wb = F.normalize(engine.whitebox_model(normed), p=2, dim=1)

        id_loss = F.cosine_similarity(emb_wb, target_wb.expand_as(emb_wb), dim=1).mean()
        tv_loss = total_variation_loss(clamped_patch * mask)
        loss = id_loss + tv_weight * tv_loss

        loss.backward()
        optimizer.step()
        with torch.no_grad():
            patch.clamp_(0.0, 1.0)

        if step % 10 == 0 or step == 1 or step == iterations:
            with torch.no_grad():
                eval_face = ref_faces[0:1] * (1.0 - mask) + patch * mask
                eval_wb, eval_bb = engine.get_embeddings(eval_face)
                wb_sim = engine.cosine_similarity_pct(eval_wb, target_wb)
                bb_sim = engine.cosine_similarity_pct(eval_bb, target_bb)

                patch_rgba = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 4), dtype=np.uint8)
                rgb_arr = (patch[0].cpu().permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)
                alpha_arr = (mask[0, 0].cpu().numpy() * 255.0).astype(np.uint8)
                patch_rgba[:, :, :3] = rgb_arr
                patch_rgba[:, :, 3] = alpha_arr

                yield {
                    "step": step,
                    "iterations": iterations,
                    "wb_similarity": wb_sim,
                    "bb_similarity": bb_sim,
                    "preview_face": tensor_to_pil(eval_face[0]),
                    "patch_rgba": Image.fromarray(patch_rgba, mode="RGBA"),
                }
def optimize_digital_cloak(
    engine: FaceEmbeddingEngine,
    enrolled_data: dict,
    source_face: torch.Tensor,
    iterations: int = 150,
    epsilon: float = 6 / 255.0,
) -> Generator[Dict, None, None]:
    device = engine.device
    target_wb = enrolled_data["wb_embedding"].to(device)
    target_bb = enrolled_data["bb_embedding"].to(device)

    detector = load_cloak_detector(device)
    has_detector = os.path.exists("data/cloak_detector_cnn.pt")

    orig = source_face.unsqueeze(0).to(device)

    # Hard-cap effective visual epsilon so dark blotches around eyes/nose NEVER appear
    safe_eps = min(epsilon, 7.0 / 255.0)
    jnd_mask = compute_face_focused_jnd_mask(orig, min_ratio=0.35)
    pixel_budget = safe_eps * jnd_mask

    sface_model = get_sface_surrogate(device)
    sface_theta = get_sface_align_theta(orig)
    target_sface = None
    if sface_model is not None and sface_theta is not None:
        with torch.no_grad():
            grid_112 = F.affine_grid(sface_theta, (1, 3, 112, 112), align_corners=False)
            orig_bgr_255 = torch.flip(orig, dims=(1,)) * 255.0
            orig_bgr_112 = F.grid_sample(orig_bgr_255, grid_112, mode="bilinear", align_corners=False)
            target_sface = F.normalize(sface_model(orig_bgr_112), p=2, dim=1)

    delta = torch.zeros_like(orig, requires_grad=True)
    momentum = torch.zeros_like(orig)
    decay = 0.9
    step_lr = safe_eps / 10.0

    for step in range(1, iterations + 1):
        if delta.grad is not None:
            delta.grad.zero_()

        cloaked = (orig + delta).clamp(0.0, 1.0)
        cloaked_112 = F.interpolate(
            F.interpolate(cloaked, size=(112, 112), mode="bilinear", align_corners=False),
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )

        normed_160 = engine.preprocess_for_facenet(cloaked)
        normed_112 = engine.preprocess_for_facenet(cloaked_112)

        emb_wb = F.normalize(engine.whitebox_model(normed_160), p=2, dim=1)
        emb_bb = F.normalize(engine.blackbox_model(normed_160), p=2, dim=1)
        emb_wb_112 = F.normalize(engine.whitebox_model(normed_112), p=2, dim=1)
        emb_bb_112 = F.normalize(engine.blackbox_model(normed_112), p=2, dim=1)

        id_loss = (
            F.cosine_similarity(emb_wb, target_wb, dim=1).mean()
            + 1.0 * F.cosine_similarity(emb_bb, target_bb, dim=1).mean()
            + 0.7 * F.cosine_similarity(emb_wb_112, target_wb, dim=1).mean()
            + 0.8 * F.cosine_similarity(emb_bb_112, target_bb, dim=1).mean()
        )

        # Direct backpropagation through OpenCV SFace's exact BGR 112x112 aligned view
        if sface_model is not None and target_sface is not None and sface_theta is not None:
            grid_112 = F.affine_grid(sface_theta, (1, 3, 112, 112), align_corners=False)
            cloaked_bgr_255 = torch.flip(cloaked, dims=(1,)) * 255.0
            cloaked_bgr_112 = F.grid_sample(cloaked_bgr_255, grid_112, mode="bilinear", align_corners=False)
            emb_sface = F.normalize(sface_model(cloaked_bgr_112), p=2, dim=1)
            id_loss = id_loss + 6.0 * F.cosine_similarity(emb_sface, target_sface, dim=1).mean()

        det_loss = torch.sigmoid(detector(cloaked)).mean() if has_detector else 0.0
        tv_loss = total_variation_loss(delta)
        perceptual_loss = ssim_loss(cloaked, orig)

        loss = id_loss + 0.30 * det_loss + 0.8 * tv_loss + 1.5 * perceptual_loss
        loss.backward()

        with torch.no_grad():
            grad_norm = delta.grad / (delta.grad.abs().mean() + 1e-8)
            momentum = decay * momentum + grad_norm
            # Smooth continuous step (NO .sign() blotches)
            smooth_step = (momentum / (momentum.abs().mean() + 1e-8)).clamp(-1.5, 1.5)
            delta.data = delta.data - step_lr * smooth_step * jnd_mask
            delta.data = torch.max(torch.min(delta.data, pixel_budget), -pixel_budget)
            delta.data = (orig + delta.data).clamp(0.0, 1.0) - orig

        if step % 10 == 0 or step == 1 or step == iterations:
            with torch.no_grad():
                eval_img = (orig + delta).clamp(0.0, 1.0)
                eval_wb, eval_bb = engine.get_embeddings(eval_img)
                wb_sim = engine.cosine_similarity_pct(eval_wb, target_wb)
                bb_sim = engine.cosine_similarity_pct(eval_bb, target_bb)
                yield {
                    "step": step,
                    "iterations": iterations,
                    "wb_similarity": wb_sim,
                    "bb_similarity": bb_sim,
                    "cloaked_face": tensor_to_pil(eval_img),
                }