import os
import torch
import torch.nn as nn
import torch.nn.functional as F

DETECTOR_WEIGHTS_PATH = os.path.join("data", "cloak_detector_cnn.pt")


class CloakDetectorNet(nn.Module):
    """
    Custom 4-Layer Convolutional Neural Network trained to detect high-frequency
    adversarial perturbations in 160x160 aligned face images (Clean vs. Cloaked).
    """

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # High-pass residual filter emphasizes subtle adversarial noise patterns
        smooth = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        residual = x - smooth
        feat = self.features(residual).flatten(1)
        return self.classifier(feat)


def train_cloak_detector(ref_faces: torch.Tensor, device: torch.device, epochs: int = 25):
    """
    Trains CloakDetectorNet on clean enrolled faces vs. synthetic & PGD-style perturbed faces,
    and saves the trained model weights to disk.
    """
    model = CloakDetectorNet().to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    criterion = nn.BCEWithLogitsLoss()

    clean_imgs = ref_faces.to(device)
    n = clean_imgs.shape[0]

    for _ in range(epochs):
        optimizer.zero_grad()
        # Generate positive (clean=0) and negative (cloaked/perturbed=1) training batch
        idx = torch.randint(0, n, (16,), device=device)
        batch_clean = (clean_imgs[idx] + torch.randn_like(clean_imgs[idx]) * 0.005).clamp(0.0, 1.0)

        # Simulate adversarial perturbations across multiple epsilon levels
        eps = torch.empty((16, 1, 1, 1), device=device).uniform_(6 / 255.0, 18 / 255.0)
        adv_noise = torch.sign(torch.randn_like(batch_clean)) * eps
        batch_adv = (batch_clean + adv_noise).clamp(0.0, 1.0)

        x_all = torch.cat([batch_clean, batch_adv], dim=0)
        y_all = torch.cat([torch.zeros((16, 1), device=device), torch.ones((16, 1), device=device)], dim=0)

        logits = model(x_all)
        loss = criterion(logits, y_all)
        loss.backward()
        optimizer.step()

    model.eval()
    os.makedirs("data", exist_ok=True)
    torch.save(model.state_dict(), DETECTOR_WEIGHTS_PATH)
    return model, round(float(loss.item()), 4)


def load_cloak_detector(device: torch.device) -> CloakDetectorNet:
    model = CloakDetectorNet().to(device)
    if os.path.exists(DETECTOR_WEIGHTS_PATH):
        model.load_state_dict(torch.load(DETECTOR_WEIGHTS_PATH, map_location=device, weights_only=True))
    model.eval()
    return model
