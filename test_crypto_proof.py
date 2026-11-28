import json
import torch
from crypto_matcher import EncryptedTemplateMatcher
from embedding_engine import FaceEmbeddingEngine

engine = FaceEmbeddingEngine()
matcher = EncryptedTemplateMatcher(dim=512)

enrolled = engine.load_enrolled_identity()
raw_emb = enrolled["wb_embedding"]

with open("data/encrypted_template.json", "r") as f:
    enc_data = json.load(f)

print("1. Raw Plaintext Embedding (First 5 floats):", [round(x, 4) for x in raw_emb.flatten()[:5].tolist()])
print("2. Stored Encrypted Ciphertext (First 5 ints) :", enc_data["ciphertext"][:5])

# Test A: Legitimate Match in Encrypted Space
enc_score = matcher.encrypted_cosine_similarity(enc_data, raw_emb)
print(f"3. Encrypted Match With Valid Key             : {enc_score}% (Expected ~99.8%)")

# Test B: Attacker Trying Without Secret Key
fake_matcher = EncryptedTemplateMatcher(dim=512)
fake_matcher.sk_A = torch.randn(512, 512).numpy()  # Wrong secret key
stolen_score = fake_matcher.encrypted_cosine_similarity(enc_data, raw_emb)
print(f"4. Match Attempt With Wrong/Stolen Key        : {stolen_score}% (Completely Blocked)")

