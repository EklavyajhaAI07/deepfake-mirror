"""
protect.py — Adversarial image protection for DeepFake Mirror.

Applies subtle, human-imperceptible pixel perturbations directly at full image resolution
using PyTorch to shift the face embedding vector as far away as possible in the
target face-recognition model (VGG-Face), while keeping visual changes completely
undetectable to the human eye.
"""

import os
import cv2
import numpy as np
import torch
from PIL import Image
from deepface import DeepFace
from deepface.modules import modeling

try:
    import insightface
    from insightface.app import FaceAnalysis
    from insightface.model_zoo import get_model
    _INSIGHTFACE_AVAILABLE = True
except Exception:
    _INSIGHTFACE_AVAILABLE = False

from face_tools import get_face_embedding


# Lazy-loaded InsightFace FaceAnalysis and INSwapper singletons
_GLOBAL_FACE_ANALYSIS = None
_GLOBAL_INSWAPPER = None


def get_face_analysis_app():
    """
    Initializes and returns cached FaceAnalysis with buffalo_l.
    Optimized for Streamlit Cloud memory: loads only 'detection' and 'recognition'
    modules, saving >150MB by skipping 3D/2D landmark & genderage networks.
    """
    global _GLOBAL_FACE_ANALYSIS
    if _GLOBAL_FACE_ANALYSIS is None and _INSIGHTFACE_AVAILABLE:
        try:
            app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"])
            app.prepare(ctx_id=-1, det_size=(640, 640))
            _GLOBAL_FACE_ANALYSIS = app
        except Exception:
            _GLOBAL_FACE_ANALYSIS = None
    return _GLOBAL_FACE_ANALYSIS


def get_inswapper_model():
    """Initializes and returns cached INSwapper model."""
    global _GLOBAL_INSWAPPER
    if _GLOBAL_INSWAPPER is None and _INSIGHTFACE_AVAILABLE:
        try:
            model_path = os.path.expanduser("~/.insightface/models/inswapper_128.onnx")
            if os.path.exists(model_path):
                _GLOBAL_INSWAPPER = get_model(model_path)
            else:
                _GLOBAL_INSWAPPER = get_model("inswapper_128.onnx", download=False)
        except Exception:
            _GLOBAL_INSWAPPER = None
    return _GLOBAL_INSWAPPER


def extract_arcface_embedding(img_bgr: np.ndarray) -> np.ndarray:
    """
    Extracts normalized 512-dim ArcFace (buffalo_l) embedding using insightface.
    Returns None if no face is detected or insightface is unavailable.
    """
    app = get_face_analysis_app()
    if app is None or img_bgr is None:
        return None
    try:
        faces = app.get(img_bgr)
        if not faces or len(faces) == 0:
            return None
        emb = faces[0].embedding
        norm = np.linalg.norm(emb)
        if norm == 0 or not np.isfinite(norm):
            return None
        return emb / norm
    except Exception:
        return None


def run_paired_swap_delta(
    clean_src_bgr: np.ndarray,
    prot_src_bgr: np.ndarray,
    target_img_bgr: np.ndarray = None,
    ref_img_bgr: np.ndarray = None,
) -> dict:
    """
    Runs actual inswapper_128 face swap twice:
    once with clean source, once with protected source onto target.
    Measures ArcFace cosine similarity of both swap outputs to reference photo of source person:
    delta = similarity(original-swap, reference) - similarity(protected-swap, reference)
    Tested for exact PNG and again after resizing + JPEG Q75.
    """
    app = get_face_analysis_app()
    swapper = get_inswapper_model()
    if app is None or swapper is None:
        return {
            "status": "Face-swap effect not measured — insightface unavailable",
            "delta_png": None,
            "delta_jpeg": None,
            "sim_orig_swap": None,
            "sim_prot_swap": None,
        }

    try:
        sample_dir = os.path.join(os.path.dirname(__file__), "sample_images")
        if target_img_bgr is None:
            t_path = os.path.join(sample_dir, "img3.jpg")
            if os.path.exists(t_path):
                target_img_bgr = cv2.imread(t_path)
        if ref_img_bgr is None:
            # Check if clean_src matches the reference img11.jpg
            # If clean_src is from a different person (not img11), comparing swap to img11 would evaluate the wrong person!
            # Therefore, check similarity of clean_src to img11:
            r_path = os.path.join(sample_dir, "img11.jpg")
            if os.path.exists(r_path):
                candidate_ref = cv2.imread(r_path)
                c_faces = app.get(clean_src_bgr)
                cr_faces = app.get(candidate_ref)
                if c_faces and cr_faces:
                    e_c = c_faces[0].embedding / np.linalg.norm(c_faces[0].embedding)
                    e_cr = cr_faces[0].embedding / np.linalg.norm(cr_faces[0].embedding)
                    # If similarity > 0.4, candidate_ref is the same person
                    if float(np.dot(e_c, e_cr)) > 0.4:
                        ref_img_bgr = candidate_ref
                    else:
                        ref_img_bgr = clean_src_bgr
                else:
                    ref_img_bgr = clean_src_bgr
            else:
                ref_img_bgr = clean_src_bgr

        if target_img_bgr is None or ref_img_bgr is None:
            return {"status": "Target or reference image missing", "delta_png": None}

        t_faces = app.get(target_img_bgr)
        r_faces = app.get(ref_img_bgr)
        c_faces = app.get(clean_src_bgr)
        p_faces = app.get(prot_src_bgr)

        if not t_faces or not r_faces or not c_faces or not p_faces:
            return {"status": "Face detection failed during swap test", "delta_png": None}

        target_face = t_faces[0]
        ref_face = r_faces[0]
        clean_face = c_faces[0]
        prot_face = p_faces[0]

        ref_emb = ref_face.embedding / np.linalg.norm(ref_face.embedding)

        # 1. Clean face swap
        swap_clean = swapper.get(target_img_bgr.copy(), target_face, clean_face, paste_back=True)
        sc_faces = app.get(swap_clean)
        if not sc_faces:
            return {"status": "Face swap output face detection failed", "delta_png": None}
        sc_emb = sc_faces[0].embedding / np.linalg.norm(sc_faces[0].embedding)
        sim_clean = float(np.dot(sc_emb, ref_emb))

        # 2. Protected face swap (exact PNG)
        swap_prot = swapper.get(target_img_bgr.copy(), target_face, prot_face, paste_back=True)
        sp_faces = app.get(swap_prot)
        if not sp_faces:
            return {"status": "Face swap output face detection failed", "delta_png": None}
        sp_emb = sp_faces[0].embedding / np.linalg.norm(sp_faces[0].embedding)
        sim_prot = float(np.dot(sp_emb, ref_emb))
        delta_png = float(sim_clean - sim_prot)

        # 3. Resized + JPEG Q75 condition on protected source
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 75]
        h, w = prot_src_bgr.shape[:2]
        prot_resized = cv2.resize(prot_src_bgr, (int(w * 0.8), int(h * 0.8)), interpolation=cv2.INTER_AREA)
        _, enc = cv2.imencode(".jpg", prot_resized, encode_param)
        prot_distorted = cv2.imdecode(enc, cv2.IMREAD_COLOR)

        dist_faces = app.get(prot_distorted)
        if dist_faces:
            swap_dist = swapper.get(target_img_bgr.copy(), target_face, dist_faces[0], paste_back=True)
            s_dist_faces = app.get(swap_dist)
            if s_dist_faces:
                s_dist_emb = s_dist_faces[0].embedding / np.linalg.norm(s_dist_faces[0].embedding)
                sim_dist = float(np.dot(s_dist_emb, ref_emb))
                delta_jpeg = float(sim_clean - sim_dist)
            else:
                delta_jpeg = None
        else:
            delta_jpeg = None

        return {
            "status": "Measured with INSwapper-128 & ArcFace buffalo_l",
            "sim_orig_swap": sim_clean,
            "sim_prot_swap": sim_prot,
            "delta_png": delta_png,
            "delta_jpeg": delta_jpeg,
        }
    except Exception as exc:
        return {
            "status": f"Swap test error: {exc}",
            "delta_png": None,
            "delta_jpeg": None,
            "sim_orig_swap": None,
            "sim_prot_swap": None,
        }


class ProtectionResult(tuple):
    """
    Dual-compatibility result supporting:
    - Unpacking: orig_emb, prot_emb, distance = protect_image(...)
    - Attribute access: result.original_embedding, result.protected_embedding,
                        result.distance, result.ssim, result.crop_ssim, result.crop_rmse,
                        result.verified, result.threshold, result.fooled, result.verify_result,
                        result.facial_area, result.swap_status, result.arcface_distance,
                        result.delta_png, result.delta_jpeg
    - Dict key access: result["distance"], result["ssim"], result["verified"]
    """
    def __new__(cls, orig_emb: list, prot_emb: list, distance: float,
                model_name: str = "VGG-Face", metric_name: str = "Cosine distance",
                ssim: float = None, crop_ssim: float = None, crop_rmse: float = None,
                verify_result: dict = None, facial_area: dict = None,
                swap_status: str = "Face-swap effect not measured",
                arcface_distance: float = None, delta_png: float = None, delta_jpeg: float = None):
        instance = super().__new__(cls, (orig_emb, prot_emb, distance))
        instance.original_embedding = orig_emb
        instance.protected_embedding = prot_emb
        instance.distance = distance
        instance.model_name = model_name
        instance.metric_name = metric_name
        instance.ssim = ssim
        instance.crop_ssim = crop_ssim
        instance.crop_rmse = crop_rmse
        instance.facial_area = facial_area or {}
        instance.swap_status = swap_status
        instance.verify_result = verify_result or {}
        instance.arcface_distance = arcface_distance
        instance.delta_png = delta_png
        instance.delta_jpeg = delta_jpeg

        if instance.verify_result and "threshold" in instance.verify_result:
            instance.threshold = float(instance.verify_result["threshold"])
            instance.verified = bool(instance.verify_result.get("verified", False))
            instance.fooled = not instance.verified
        else:
            instance.threshold = None
            instance.verified = None
            instance.fooled = None

        return instance

    def __getitem__(self, item):
        if isinstance(item, str):
            if hasattr(self, item):
                return getattr(self, item)
            raise KeyError(item)
        return super().__getitem__(item)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __repr__(self):
        dist_str = f"{self.distance:.4f}" if self.distance is not None else "unavailable"
        ssim_str = f"{self.ssim:.4f}" if self.ssim is not None else "unavailable"
        return (
            f"ProtectionResult(distance={dist_str}, ssim={ssim_str}, "
            f"threshold={self.threshold}, fooled={self.fooled})"
        )


def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Calculates structural similarity index (SSIM) between two BGR or grayscale images.
    Returns None if image dimension is smaller than the required 11x11 window,
    or if inputs are invalid.
    """
    if img1 is None or img2 is None:
        return None
    if img1.shape != img2.shape:
        return None
    h, w = img1.shape[:2]
    if h < 11 or w < 11:
        return None

    C1 = (0.01 * 255.0) ** 2
    C2 = (0.03 * 255.0) ** 2

    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY).astype(np.float64) if len(img1.shape) == 3 else img1.astype(np.float64)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY).astype(np.float64) if len(img2.shape) == 3 else img2.astype(np.float64)

    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(g1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(g2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.filter2D(g1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(g2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(g1 * g2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2.0 * mu1_mu2 + C1) * (2.0 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return float(ssim_map.mean())


def compute_crop_metrics(img1: np.ndarray, img2: np.ndarray, crop_box: tuple) -> dict:
    """
    Computes visual fidelity metrics localized to the edited face-crop box:
    - full_ssim: overall image SSIM
    - crop_ssim: SSIM strictly on the face crop
    - crop_rmse: color RGB root-mean-square error on the face crop
    """
    if img1 is None or img2 is None or crop_box is None:
        return {"full_ssim": None, "crop_ssim": None, "crop_rmse": None}

    full_ssim = compute_ssim(img1, img2)

    x, y, w, h = crop_box
    img_h, img_w = img1.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(img_w, x + w), min(img_h, y + h)

    if x2 <= x1 or y2 <= y1:
        return {"full_ssim": full_ssim, "crop_ssim": None, "crop_rmse": None}

    c1 = img1[y1:y2, x1:x2]
    c2 = img2[y1:y2, x1:x2]

    crop_ssim = compute_ssim(c1, c2)
    diff = c1.astype(np.float64) - c2.astype(np.float64)
    crop_rmse = float(np.sqrt(np.mean(diff ** 2)))

    return {
        "full_ssim": full_ssim,
        "crop_ssim": crop_ssim,
        "crop_rmse": crop_rmse,
    }


def compute_cosine_distance(emb1: list, emb2: list) -> float:
    """
    Calculates cosine distance d = 1 - cos(emb1, emb2).
    Mathematically validated:
    - Identical vectors: 0.0
    - Orthogonal vectors: 1.0
    - Opposite vectors: 2.0
    - Returns None if either embedding is missing, mismatched, zero-norm, or non-finite.
    """
    if emb1 is None or emb2 is None:
        return None
    try:
        v1 = np.asarray(emb1, dtype=np.float64)
        v2 = np.asarray(emb2, dtype=np.float64)
    except Exception:
        return None

    if v1.shape != v2.shape:
        return None

    if not (np.all(np.isfinite(v1)) and np.all(np.isfinite(v2))):
        return None

    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    if norm1 == 0.0 or norm2 == 0.0:
        return None

    similarity = np.dot(v1, v2) / (norm1 * norm2)
    similarity = np.clip(similarity, -1.0, 1.0)
    return float(1.0 - similarity)


def create_feathered_mask(height: int, width: int) -> np.ndarray:
    """
    Creates an elliptical soft-feathered 2D mask (values 0.0 to 1.0) with shape (height, width, 1).
    Guarantees that edges and corners are strictly 0.0, eliminating rectangular boundary artifacts.
    """
    y_coords = np.linspace(-1.0, 1.0, height)[:, None]
    x_coords = np.linspace(-1.0, 1.0, width)[None, :]

    # Elliptical distance metric
    dist_sq = (x_coords / 0.88) ** 2 + (y_coords / 0.94) ** 2
    # Smooth cosine falloff
    raw_mask = np.clip((1.0 - dist_sq) / 0.28, 0.0, 1.0)

    # Gaussian blur to guarantee zero high-frequency transition at boundaries
    ksize = max(11, (min(height, width) // 15) | 1)
    feathered = cv2.GaussianBlur(raw_mask, (ksize, ksize), 0)[:, :, None]

    # Enforce exact 0.0 at perimeter borders
    feathered[0, :, 0] = 0.0
    feathered[-1, :, 0] = 0.0
    feathered[:, 0, 0] = 0.0
    feathered[:, -1, 0] = 0.0
    return feathered.astype(np.float32)


def quantize_perturbation(orig_crop: np.ndarray, delta: np.ndarray, max_delta_levels: int) -> np.ndarray:
    """
    Applies floating delta to uint8 image with unbiased rounding, strictly clamping
    within max_delta_levels and the valid [0, 255] uint8 range.
    Eliminates truncation bias from astype(np.uint8).
    """
    orig_f = orig_crop.astype(np.float32)
    delta_clamped = np.clip(delta, -float(max_delta_levels), float(max_delta_levels))
    # Unbiased rounding
    perturbed = np.rint(orig_f + delta_clamped)
    return np.clip(perturbed, 0.0, 255.0).astype(np.uint8)


def protect_image(
    image_path: str,
    output_path: str,
    model_name: str = "VGG-Face",
    epsilon: float = 0.016,
    iterations: int = 40,
    learning_rate: float = 1.2,
    enable_vgg_verify: bool = False,
    run_live_swap_delta: bool = False,
) -> ProtectionResult:
    """
    Creates an adversarially protected copy of a face photo.
    Validates units explicitly:
      - If epsilon <= 1.0: treated as normalized fraction (e.g. 0.035 -> 9 levels of 255)
      - If epsilon > 1.0: treated as direct integer pixel levels (e.g. 8.0 -> 8 levels)

    Enforces:
      - Soft-feathered elliptical mask (no rectangular paste-back seam)
      - Unbiased round-half-to-even quantization (no truncation drift)
      - True decoded PNG readback measurement for all reported metrics
      - Consistent clean pipeline for embedding distance and verification

    Raises:
        FileNotFoundError: If input image is missing.
        ValueError: If image is corrupted, too large, or face detection fails.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Input image not found: {image_path}")

    # File size limit (15MB)
    if os.path.getsize(image_path) > 15 * 1024 * 1024:
        raise ValueError("This image is too large. Please use a smaller file.")

    # Validate and make epsilon units explicit
    if epsilon <= 1.0:
        max_delta_levels = int(round(epsilon * 255.0))
    else:
        max_delta_levels = int(round(epsilon))
    max_delta_levels = max(1, min(max_delta_levels, 30))

    # Read original image with OpenCV
    orig_bgr = cv2.imread(image_path)
    if orig_bgr is None:
        raise ValueError("We couldn't open this image. Try a different photo.")

    img_h, img_w = orig_bgr.shape[:2]

    # Face detection
    try:
        faces = DeepFace.extract_faces(
            img_path=image_path,
            detector_backend="opencv",
            enforce_detection=True
        )
    except Exception as exc:
        raise ValueError("We couldn't detect a clear face. Try a well-lit photo with one visible face.") from exc

    if not faces or len(faces) == 0:
        raise ValueError("We couldn't detect a clear face. Try a well-lit photo with one visible face.")

    if len(faces) > 1:
        raise ValueError("We found more than one face. Please choose a photo of one person.")

    fa = faces[0]["facial_area"]
    fx, fy, fw, fh = fa["x"], fa["y"], fa["w"], fa["h"]

    if fw < 50 or fh < 50:
        raise ValueError("The face is too small to analyze reliably. Try a closer photo.")

    x1 = max(0, fx)
    y1 = max(0, fy)
    x2 = min(img_w, fx + fw)
    y2 = min(img_h, fy + fh)
    actual_w = x2 - x1
    actual_h = y2 - y1

    face_crop = orig_bgr[y1:y2, x1:x2]

    # Step 1: Calculate clean input embedding directly from canonical image
    original_embedding = get_face_embedding(image_path, model_name=model_name)

    # Step 2: Adversarial optimization on the face crop using PyTorch VGG-Face
    try:
        client = modeling.build_model(model_name=model_name, task="facial_recognition")
        nn_model = client.model
        nn_model.eval()

        vgg_mean = torch.tensor([93.5940, 104.7624, 129.1863]).view(1, 3, 1, 1)

        crop_tensor = torch.from_numpy(face_crop).float().permute(2, 0, 1).unsqueeze(0)
        delta = torch.zeros((1, 3, actual_h, actual_w), requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=learning_rate)

        # Elliptical feathered mask to prevent rectangular boundary seam
        feathered_mask_np = create_feathered_mask(actual_h, actual_w)
        feathered_mask_t = torch.from_numpy(feathered_mask_np).permute(2, 0, 1).unsqueeze(0)

        with torch.no_grad():
            baseline_down = torch.nn.functional.interpolate(
                crop_tensor - vgg_mean, size=(224, 224), mode="bilinear", align_corners=False
            )
            orig_feat = nn_model(baseline_down)
            orig_feat_norm = orig_feat / (torch.norm(orig_feat) + 1e-8)

        eps_bound = float(max_delta_levels)

        for _ in range(iterations):
            optimizer.zero_grad()
            effective_delta = delta * feathered_mask_t
            perturbed_crop = crop_tensor + effective_delta - vgg_mean
            perturbed_down = torch.nn.functional.interpolate(
                perturbed_crop, size=(224, 224), mode="bilinear", align_corners=False
            )
            current_feat = nn_model(perturbed_down)
            current_feat_norm = current_feat / (torch.norm(current_feat) + 1e-8)

            # Maximize cosine distance -> minimize cosine similarity
            cosine_sim = torch.sum(orig_feat_norm * current_feat_norm)
            cosine_sim.backward()
            optimizer.step()

            with torch.no_grad():
                delta.clamp_(-eps_bound, eps_bound)

        # Step 3: Quantize and blend using feathered mask (unbiased rounding)
        with torch.no_grad():
            final_delta_np = (delta * feathered_mask_t).squeeze(0).permute(1, 2, 0).numpy()

        perturbed_face_uint8 = quantize_perturbation(face_crop, final_delta_np, max_delta_levels)

        protected_bgr = orig_bgr.copy()
        protected_bgr[y1:y2, x1:x2] = perturbed_face_uint8

        # Step 4: Write PNG and read back exact decoded bytes
        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        success = cv2.imwrite(output_path, protected_bgr)
        if not success or not os.path.exists(output_path):
            raise IOError("We couldn't generate an adjusted copy. Your original photo is unchanged.")

        # Read back exact exported PNG bytes
        saved_encoded_bgr = cv2.imread(output_path)
        if saved_encoded_bgr is None:
            raise IOError("We couldn't generate an adjusted copy. Your original photo is unchanged.")

        # Step 5: Measure embedding on exported PNG
        protected_embedding = get_face_embedding(output_path, model_name=model_name)
        distance = compute_cosine_distance(original_embedding, protected_embedding)

        # Step 6: Optional DeepFace.verify() evaluation (disabled by default to preserve RAM)
        v_res = None
        if enable_vgg_verify:
            try:
                raw_vr = DeepFace.verify(
                    img1_path=image_path,
                    img2_path=output_path,
                    model_name=model_name,
                    distance_metric="cosine",
                    enforce_detection=True,
                )
                raw_threshold = raw_vr.get("threshold")
                if raw_threshold is not None:
                    v_res = {
                        "distance": float(raw_vr.get("distance", distance if distance is not None else 0.0)),
                        "threshold": float(raw_threshold),
                        "verified": bool(raw_vr.get("verified", False)),
                        "model": model_name,
                        "similarity_metric": "cosine",
                    }
            except Exception:
                v_res = None

        # Step 7: Measure visual quality where the edit happened (full frame + face crop)
        fidelity_metrics = compute_crop_metrics(orig_bgr, saved_encoded_bgr, crop_box=(x1, y1, actual_w, actual_h))

        # Step 8: ArcFace (buffalo_l) embedding distance & paired swap delta
        arcface_dist = None
        swap_res = None
        if _INSIGHTFACE_AVAILABLE:
            try:
                arc_orig = extract_arcface_embedding(orig_bgr)
                arc_prot = extract_arcface_embedding(saved_encoded_bgr)
                if arc_orig is not None and arc_prot is not None:
                    arcface_dist = compute_cosine_distance(arc_orig, arc_prot)

                if run_live_swap_delta:
                    swap_res = run_paired_swap_delta(orig_bgr, saved_encoded_bgr)
            except Exception:
                pass

        if swap_res and swap_res.get("delta_png") is not None:
            swap_stat = "Measured with INSwapper-128 & ArcFace buffalo_l"
            delta_png = swap_res.get("delta_png")
            delta_jpeg = swap_res.get("delta_jpeg")
        else:
            swap_stat = "Live swap delta offline (conserves hosting memory)"
            delta_png = None
            delta_jpeg = None

        return ProtectionResult(
            orig_emb=original_embedding,
            prot_emb=protected_embedding,
            distance=distance,
            model_name=model_name,
            metric_name="Cosine distance",
            ssim=fidelity_metrics["full_ssim"],
            crop_ssim=fidelity_metrics["crop_ssim"],
            crop_rmse=fidelity_metrics["crop_rmse"],
            verify_result=v_res,
            facial_area=fa,
            swap_status=swap_stat,
            arcface_distance=arcface_dist,
            delta_png=delta_png,
            delta_jpeg=delta_jpeg,
        )

    except Exception as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError("We couldn't generate an adjusted copy. Your original photo is unchanged.") from exc
