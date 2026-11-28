import os
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from facenet_pytorch import MTCNN, InceptionResnetV1

from config import IMAGE_SIZE, REF_EMBEDDING_PATH, get_device


class FaceEmbeddingEngine:
    def __init__(self):
        self.device = get_device()
        self.mtcnn = MTCNN(
            image_size=IMAGE_SIZE,
            margin=16,
            min_face_size=40,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=False,
            device=self.device,
        )
        self.whitebox_model = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)
        self.blackbox_model = InceptionResnetV1(pretrained="casia-webface").eval().to(self.device)

    def align_face(self, pil_img: Image.Image) -> Optional[torch.Tensor]:
        """Detects and aligns the primary face into a [0, 1] float tensor of shape (3, 160, 160)."""
        rgb_img = pil_img.convert("RGB")
        face_tensor = self.mtcnn(rgb_img)
        if face_tensor is None:
            return None
        return (face_tensor / 255.0).clamp(0.0, 1.0).to(self.device)

    def detect_boxes(self, pil_img: Image.Image) -> Optional[np.ndarray]:
        boxes, _ = self.mtcnn.detect(pil_img.convert("RGB"))
        return boxes

    @staticmethod
    def preprocess_for_facenet(img_01: torch.Tensor) -> torch.Tensor:
        """Converts [0, 1] tensor (B, 3, H, W) to FaceNet standardized [-1, 1] input."""
        return (img_01 - 0.5) / 0.5

    @torch.no_grad()
    def get_embeddings(self, img_01: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if img_01.ndim == 3:
            img_01 = img_01.unsqueeze(0)
        normed = self.preprocess_for_facenet(img_01.to(self.device))
        emb_wb = F.normalize(self.whitebox_model(normed), p=2, dim=1)
        emb_bb = F.normalize(self.blackbox_model(normed), p=2, dim=1)
        return emb_wb, emb_bb

    def enroll_identity(self, pil_images: List[Image.Image]) -> Tuple[bool, str, List[torch.Tensor]]:
        aligned_tensors = []
        wb_list = []
        bb_list = []

        for img in pil_images:
            aligned = self.align_face(img)
            if aligned is not None:
                aligned_tensors.append(aligned.cpu())
                wb, bb = self.get_embeddings(aligned)
                wb_list.append(wb)
                bb_list.append(bb)

        if not aligned_tensors:
            return False, "No clear face detected in the uploaded photos.", []

        mean_wb = F.normalize(torch.cat(wb_list, dim=0).mean(dim=0, keepdim=True), p=2, dim=1)
        mean_bb = F.normalize(torch.cat(bb_list, dim=0).mean(dim=0, keepdim=True), p=2, dim=1)

        torch.save(
            {
                "wb_embedding": mean_wb.cpu(),
                "bb_embedding": mean_bb.cpu(),
                "aligned_faces": torch.stack(aligned_tensors),
            },
            REF_EMBEDDING_PATH,
        )
        return True, f"Enrolled successfully using {len(aligned_tensors)} face sample(s).", aligned_tensors

    def load_enrolled_identity(self) -> Optional[dict]:
        if not os.path.exists(REF_EMBEDDING_PATH):
            return None
        return torch.load(REF_EMBEDDING_PATH, map_location=self.device, weights_only=True)

    @staticmethod
    def cosine_similarity_pct(emb1: torch.Tensor, emb2: torch.Tensor) -> float:
        sim = F.cosine_similarity(emb1, emb2, dim=1).mean().item()
        return round(max(0.0, sim) * 100.0, 2)
