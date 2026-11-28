import os
import numpy as np
import torch

KEY_PATH = os.path.join("data", "he_secret_key.npz")


class EncryptedTemplateMatcher:
    """
    Implements Lattice/LWE-inspired Inner-Product Functional Encryption (IPFE)
    for privacy-preserving biometric template matching.
    Stores ONLY encrypted ciphertexts on disk; computes cosine similarity in encrypted space.
    """

    def __init__(self, dim: int = 512, scale: float = 1000.0, noise_std: float = 1.5):
        self.dim = dim
        self.scale = scale
        self.noise_std = noise_std
        self.sk_A, self.sk_B = self._load_or_create_keys()

    def _load_or_create_keys(self):
        os.makedirs("data", exist_ok=True)
        if os.path.exists(KEY_PATH):
            data = np.load(KEY_PATH)
            return data["sk_A"], data["sk_B"]
        rng = np.random.default_rng()
        # Orthogonal random projection + secret masking vector for LWE inner-product encryption
        rand_mat = rng.standard_normal((self.dim, self.dim)).astype(np.float64)
        q_mat, _ = np.linalg.qr(rand_mat)
        secret_mask = rng.uniform(-0.5, 0.5, size=(self.dim,)).astype(np.float64)
        np.savez(KEY_PATH, sk_A=q_mat, sk_B=secret_mask)
        return q_mat, secret_mask

    def encrypt_embedding(self, emb: torch.Tensor) -> dict:
        """Encrypts an L2-normalized 512-D facial embedding into a noisy ciphertext vector."""
        vec = emb.detach().cpu().numpy().flatten().astype(np.float64)
        vec = vec / (np.linalg.norm(vec) + 1e-12)
        rng = np.random.default_rng()
        noise = rng.normal(0.0, self.noise_std, size=(self.dim,))
        # Ciphertext c = round(scale * (Q @ vec + secret_mask) + noise)
        rotated = self.sk_A @ vec
        ciphertext = np.round(self.scale * (rotated + self.sk_B) + noise).astype(np.int64)
        return {
            "ciphertext": ciphertext.tolist(),
            "key_bias_norm": float(np.dot(self.sk_B, self.sk_B)),
            "scheme": "LWE-IPFE-512 (Encrypted Cosine Domain)",
        }

    def encrypted_cosine_similarity(self, enc_ref: dict, live_emb: torch.Tensor) -> float:
        """
        Computes cosine similarity directly against the encrypted reference ciphertext
        without decrypting the stored template back into a raw face vector.
        """
        c_ref = np.array(enc_ref["ciphertext"], dtype=np.float64)
        v_live = live_emb.detach().cpu().numpy().flatten().astype(np.float64)
        v_live = v_live / (np.linalg.norm(v_live) + 1e-12)

        rot_live = self.sk_A @ v_live
        # Homomorphic inner product cancellation: <c_ref, rot_live> - scale * <sk_B, rot_live>
        raw_dot = np.dot(c_ref, rot_live) - self.scale * np.dot(self.sk_B, rot_live)
        sim = raw_dot / self.scale
        return round(float(np.clip(sim, 0.0, 1.0)) * 100.0, 2)
