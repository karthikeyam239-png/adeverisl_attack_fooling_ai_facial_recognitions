import os
import cv2
import numpy as np
from PIL import Image
import json
import streamlit as st
import torch

from config import (
    CLOAKED_PNG_PATH,
    DEFAULT_IP_CAM_URL,
    DEFAULT_LR,
    EOT_SAMPLES,
    MATCH_THRESHOLD,
    PATCH_PNG_PATH,
    PDF_SHEET_PATH,
    TV_WEIGHT,
)
#cloak detector import 
from cloak_detector import DETECTOR_WEIGHTS_PATH, load_cloak_detector, train_cloak_detector
#crypto imports
from crypto_matcher import EncryptedTemplateMatcher
from embedding_engine import FaceEmbeddingEngine
from privacy_optimizer import optimize_digital_cloak, optimize_wearable_patch
from sheet_exporter import export_printable_a4_pdf

ENC_TEMPLATE_PATH = os.path.join("data", "encrypted_template.json")

st.set_page_config(page_title="Adversarial Privacy Wearable Studio", layout="wide")


@st.cache_resource
def load_engine() -> FaceEmbeddingEngine:
    return FaceEmbeddingEngine()

#crpotp matching loader
@st.cache_resource
def load_crypto_matcher() -> EncryptedTemplateMatcher:
    return EncryptedTemplateMatcher(dim=512)


engine = load_engine()
crypto_matcher = load_crypto_matcher()

st.title("Adversarial Wearable Privacy Patch & Feature Cloaking System")
st.caption("PyTorch EOT Optimization + LWE Encrypted Biometric Matching + Custom Adversary CNN (CloakDetectorNet)")

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Reference Identity Enrollment & Security",
    "2. Generate Adversarial Patch / Cloak",
    "3. Export Printable A4 Sticker Sheet",
    "4. Live Camera & Multi-Metric Verification",
])

with tab1:
    st.subheader("Step 1: Enroll Baseline Identity, Encrypt Template & Train Adversary CNN")
    st.write("Upload 2 to 5 clear photos of your face to establish your baseline 512-D facial embedding.")
    uploaded_refs = st.file_uploader(
        "Upload Reference Photos (JPG/PNG)", type=["jpg", "jpeg", "png"], accept_multiple_files=True
    )

    if st.button("Compute, Encrypt & Save Reference Identity", type="primary"):
        if not uploaded_refs:
            st.error("Please upload at least one face photo first.")
        else:
            pil_list = [Image.open(f) for f in uploaded_refs]
            ok, msg, aligned_list = engine.enroll_identity(pil_list)
            if ok:
                st.success(msg)
                enrolled_now = engine.load_enrolled_identity()
                if enrolled_now is not None:
                    enc_payload = crypto_matcher.encrypt_embedding(enrolled_now["wb_embedding"])
                    with open(ENC_TEMPLATE_PATH, "w", encoding="utf-8") as f:
                        json.dump(enc_payload, f, indent=2)
                    st.success(f"Biometric template encrypted via {enc_payload['scheme']} -> `{ENC_TEMPLATE_PATH}`")

                cols = st.columns(min(len(aligned_list), 5))
                for i, t in enumerate(aligned_list[:5]):
                    arr = (t.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                    cols[i].image(arr, caption=f"Aligned #{i+1}", width=140)
            else:
                st.error(msg)

    enrolled = engine.load_enrolled_identity()
    if enrolled is not None:
        st.info(f"Active Enrolled Identity Loaded ({enrolled['aligned_faces'].shape} sample(s) stored).")
        if os.path.exists(ENC_TEMPLATE_PATH):
            st.caption("Encrypted LWE Biometric Ciphertext: Active (`data/encrypted_template.json`)")

        st.divider()
        st.markdown("### Custom Adversary CNN (`CloakDetectorNet`) Training")
        st.write(
            "Train a custom 4-layer PyTorch CNN to detect subtle adversarial perturbations so Tab 2 can optimize detector-evasive cloaks."
        )
        if st.button("Train Custom CloakDetectorNet CNN (25 Epochs)"):
            with st.spinner("Training custom 4-layer PyTorch CNN on clean vs. perturbed faces..."):
                _, final_loss = train_cloak_detector(enrolled["aligned_faces"], engine.device, epochs=25)
            st.success(
                f"CloakDetectorNet CNN trained & saved to `{DETECTOR_WEIGHTS_PATH}`! Final BCE Loss: `{final_loss}`"
            )
# TAB 2: OPTIMIZATION
# TAB 2: OPTIMIZATION
with tab2:
    st.subheader("Step 2: Optimize Physical Wearable Pattern or Digital Face Cloak")
    enrolled = engine.load_enrolled_identity()

    if enrolled is None:
        st.warning("Please enroll your reference identity in Tab 1 first.")
    else:
        mode = st.radio(
            "Select Privacy Protection Mode:",
            ["Physical Wearable Patch (Eyeglass Frame / Cap Brim)", "Digital Photo Cloaking (Invisible Pixel Perturbation)"],
        )

        col_cfg, col_vis = st.columns([1, 2])
        with col_cfg:
            if "Physical" in mode:
                template_choice = st.selectbox("Wearable Geometry", ["eyeglass_frame", "hat_brim"])
                iters = st.slider("Optimization Iterations", 50, 400, 180, step=10)
                lr = st.slider("Learning Rate", 0.01, 0.08, DEFAULT_LR, step=0.005)
                tv_w = st.slider("Print Smoothness (TV Weight)", 0.2, 4.0, TV_WEIGHT, step=0.1)
                eot_n = st.slider("EOT Camera Angle Batch Size", 4, 16, EOT_SAMPLES, step=2)
                run_btn = st.button("Run PyTorch Patch Optimization", type="primary")
            else:
                target_photo = st.file_uploader("Upload Photo to Cloak", type=["jpg", "jpeg", "png"])
                iters = st.slider("Cloaking Iterations", 40, 250, 100, step=10)
                eps = st.slider("Perturbation Budget (Epsilon / 255)", 4, 24, 12, step=2) / 255.0
                run_btn = st.button("Generate Cloaked Image", type="primary")

        with col_vis:
            progress_bar = st.progress(0)
            metrics_placeholder = st.empty()
            img_cols = st.columns(2)
            preview_slot1 = img_cols[0].empty()
            preview_slot2 = img_cols[1].empty()

            if run_btn:
                last_update = None
                if "Physical" in mode:
                    for update in optimize_wearable_patch(
                        engine, enrolled, template_choice, iters, lr, tv_w, eot_n
                    ):
                        last_update = update
                        pct = int((update["step"] / update["iterations"]) * 100)
                        progress_bar.progress(pct)
                        metrics_placeholder.markdown(
                            f"**Step {update['step']}/{update['iterations']}** | "
                            f"White-Box Match: **{update['wb_similarity']:.1f}%** | "
                            f"Black-Box Transfer Match: **{update['bb_similarity']:.1f}%** "
                            f"*(Target: < {MATCH_THRESHOLD * 100}%)*"
                        )
                        if "preview_face" in update:
                            preview_slot1.image(update["preview_face"], caption="Simulated Wearable Overlay", use_container_width=True)
                        if "patch_rgba" in update:
                            preview_slot2.image(update["patch_rgba"], caption="Optimized Patch Pattern", use_container_width=True)

                    if last_update:
                        status_str = "SUCCESS" if last_update["wb_similarity"] < (MATCH_THRESHOLD * 100) else "FAILED"
                        last_update["patch_rgba"].save(PATCH_PNG_PATH, dpi=(300, 300))
                        st.session_state["last_template"] = template_choice
                        st.success(f"Optimization complete! Status: {status_str} -> Saved `{PATCH_PNG_PATH}`")
                        st.metric("Final White-Box Similarity", f"{last_update['wb_similarity']:.1f}%")
                        st.metric("Final Black-Box Similarity", f"{last_update['bb_similarity']:.1f}%")
                else:
                    if target_photo is None:
                        st.error("Please upload a photo to cloak first.")
                    else:
                        pil_target = Image.open(target_photo)
                        aligned_target = engine.align_face(pil_target)
                        if aligned_target is None:
                            st.error("No face detected in the target photo. Please use a clearer photo.")
                        else:
                            orig_pil = Image.fromarray(
                                (aligned_target.cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                            )
                            for update in optimize_digital_cloak(
                                engine, enrolled, aligned_target, iters, eps
                            ):
                                last_update = update
                                pct = int((update["step"] / update["iterations"]) * 100)
                                progress_bar.progress(pct)
                                metrics_placeholder.markdown(
                                    f"**Step {update['step']}/{update['iterations']}** | "
                                    f"White-Box Match: **{update['wb_similarity']:.1f}%** | "
                                    f"Black-Box Transfer Match: **{update['bb_similarity']:.1f}%** "
                                    f"*(Target: < {MATCH_THRESHOLD * 100}%)*"
                                )
                                preview_slot1.image(orig_pil, caption="Original Aligned Face", use_container_width=True)
                                if "cloaked_face" in update:
                                    preview_slot2.image(update["cloaked_face"], caption="Cloaked Image (Looks Identical)", use_container_width=True)

                            if last_update and "cloaked_face" in last_update:
                                status_str = "SUCCESS" if last_update["wb_similarity"] < (MATCH_THRESHOLD * 100) else "FAILED"
                                last_update["cloaked_face"].save(CLOAKED_PNG_PATH)
                                st.success(f"Cloaking complete! Status: {status_str} -> Saved `{CLOAKED_PNG_PATH}`")
                                with open(CLOAKED_PNG_PATH, "rb") as f:
                                    st.download_button(
                                        label="Download Cloaked PNG Image",
                                        data=f,
                                        file_name="cloaked_face_protected.png",
                                        mime="image/png",
                                    )
                                st.metric("Final White-Box Similarity", f"{last_update['wb_similarity']:.1f}%")
                                st.metric("Final Black-Box Similarity", f"{last_update['bb_similarity']:.1f}%")

# TAB 3: EXPORT A4 PDF
with tab3:
    st.subheader("Step 3: Export 300 DPI Printable A4 Sticker Sheet")
    if not os.path.exists(PATCH_PNG_PATH):
        st.warning("Generate a Physical Wearable Patch in Tab 2 first (select 'Physical Wearable Patch' radio button).")
    else:
        st.image(PATCH_PNG_PATH, caption="Current Optimized Wearable Pattern", width=220)
        tpl = st.session_state.get("last_template", "eyeglass_frame")
        if st.button("Generate Printable A4 PDF", type="primary"):
            pdf_path = export_printable_a4_pdf(PATCH_PNG_PATH, PDF_SHEET_PATH, tpl)
            st.success("Printable A4 PDF created! Print on Matte Sticker Paper at 100% scale.")
            with open(pdf_path, "rb") as f:
                st.download_button(
                    label="Download A4 Sticker PDF",
                    data=f,
                    file_name="adversarial_privacy_stickers_A4.pdf",
                    mime="application/pdf",
                )
# TAB 4: LIVE CAMERA, ENCRYPTED MATCHING & DETECTOR VERIFICATION
with tab4:
    st.subheader("Step 4: Multi-Metric Verification (Encrypted Matching & Adversary CNN Audit)")
    enrolled = engine.load_enrolled_identity()
    if enrolled is None:
        st.warning("Enroll your reference identity in Tab 1 first.")
    else:
        detector = load_cloak_detector(engine.device)
        has_detector = os.path.exists(DETECTOR_WEIGHTS_PATH)
        enc_ref = None
        if os.path.exists(ENC_TEMPLATE_PATH):
            with open(ENC_TEMPLATE_PATH, "r", encoding="utf-8") as f:
                enc_ref = json.load(f)

        test_source = st.radio(
            "Select Verification Input:",
            ["Upload Test Photo (With/Without Printed Sticker)", "Live Smartphone IP Webcam Stream"],
        )

        if "Upload" in test_source:
            test_file = st.file_uploader("Upload Verification Photo", type=["jpg", "jpeg", "png"], key="verify_upload")
            if test_file is not None:
                pil_test = Image.open(test_file)
                aligned = engine.align_face(pil_test)
                if aligned is None:
                    st.success("MTCNN Face Detector Bypassed: No face detected in frame!")
                    st.image(pil_test, width=320)
                else:
                    wb, bb = engine.get_embeddings(aligned)
                    wb_sim = engine.cosine_similarity_pct(wb, enrolled["wb_embedding"].to(engine.device))
                    bb_sim = engine.cosine_similarity_pct(bb, enrolled["bb_embedding"].to(engine.device))

                    enc_sim = (
                        crypto_matcher.encrypted_cosine_similarity(enc_ref, wb)
                        if enc_ref is not None
                        else wb_sim
                    )

                    with torch.no_grad():
                        det_prob = (
                            round(float(torch.sigmoid(detector(aligned.unsqueeze(0))).item()) * 100.0, 2)
                            if has_detector
                            else None
                        )

                    status = (
                        "IDENTITY MATCHED (UNPROTECTED)"
                        if enc_sim >= MATCH_THRESHOLD * 100
                        else "PRIVACY PROTECTED (IDENTITY BYPASSED)"
                    )

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("White-Box Similarity", f"{wb_sim}%", delta=status)
                    m2.metric("Encrypted Homomorphic Match", f"{enc_sim}%")
                    m3.metric("Black-Box Transfer Match", f"{bb_sim}%")
                    if det_prob is not None:
                        det_label = "Stealthy (<50%)" if det_prob < 50.0 else "Flagged (>=50%)"
                        m4.metric("Adversary CNN Cloak Score", f"{det_prob}%", delta=det_label)
                    else:
                        m4.info("Train CloakDetectorNet in Tab 1 to view detection score.")

                    st.image(pil_test, width=320)
        else:
            cam_url = st.text_input("Smartphone IP Webcam URL", value=DEFAULT_IP_CAM_URL)
            run_stream = st.toggle("Start Live Verification Stream", value=False)
            status_slot = st.empty()
            frame_slot = st.empty()

            if run_stream:
                cap = cv2.VideoCapture(cam_url)
                if not cap.isOpened():
                    st.error("Could not connect to phone stream. Verify USB Tethering/Hotspot IP URL.")
                else:
                    try:
                        while True:
                            ret, frame = cap.read()
                            if not ret:
                                st.warning("Stream ended or frame dropped.")
                                break
                            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            pil_frame = Image.fromarray(rgb)
                            aligned = engine.align_face(pil_frame)
                            if aligned is None:
                                status_slot.success("FACE DETECTOR BYPASSED: No face locked by AI.")
                            else:
                                wb, bb = engine.get_embeddings(aligned)
                                enc_sim = (
                                    crypto_matcher.encrypted_cosine_similarity(enc_ref, wb)
                                    if enc_ref is not None
                                    else engine.cosine_similarity_pct(wb, enrolled["wb_embedding"].to(engine.device))
                                )
                                bb_sim = engine.cosine_similarity_pct(bb, enrolled["bb_embedding"].to(engine.device))
                                det_str = ""
                                if has_detector:
                                    with torch.no_grad():
                                        d_prob = round(
                                            float(torch.sigmoid(detector(aligned.unsqueeze(0))).item()) * 100.0, 1
                                        )
                                    det_str = f" | Adversary CNN Cloak Detect: {d_prob}%"

                                if enc_sim >= MATCH_THRESHOLD * 100:
                                    status_slot.error(
                                        f"UNPROTECTED — Encrypted Match: {enc_sim}% (Black-box: {bb_sim}%){det_str}"
                                    )
                                else:
                                    status_slot.success(
                                        f"PROTECTED — Encrypted Match: {enc_sim}% (Black-box: {bb_sim}%){det_str}"
                                    )
                            frame_slot.image(rgb, channels="RGB", width=540)
                    finally:
                        cap.release()
