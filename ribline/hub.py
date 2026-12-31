"""Hugging Face Hub helpers for downloading and loading pretrained RibLine models."""

import json
import os
from typing import Dict, List, Optional, Union

import numpy as np
import SimpleITK as sitk

from ribline.data.image_reader import load_image
from ribline.model.anatomy import RibCageStatisticalAtlas, extract_thoracic_frame
from ribline.model.features import FeatureExtractor
from ribline.model.forest import RibForest
from ribline.model.reconstruction import CenterlineExtractor
from ribline.model.refinement import RibSnake
from ribline.model.topology import RibTopologyMatcher

DEFAULT_REPO_ID = "wq2012/ribline-3d-ct-centerline"

MODEL_REPOS: Dict[str, str] = {
    "full": "wq2012/ribline-3d-ct-centerline",
    "anatomical-scf": "wq2012/ribline-anatomical-scf",
    "unet": "wq2012/ribline-3d-unet",
    "pass2": "wq2012/ribline-scf-pass2-autocontext",
}

REPO_DEFAULT_FILES: Dict[str, List[str]] = {
    "wq2012/ribline-3d-ct-centerline": [
        "rib_atlas.joblib",
        "rib_forest_anatomical.joblib",
        "feature_config_anatomical.json",
        "rib_unet_3d.pth",
        "train_config_unet.json",
    ],
    "wq2012/ribline-anatomical-scf": [
        "rib_atlas.joblib",
        "rib_forest_anatomical.joblib",
        "feature_config_anatomical.json",
    ],
    "wq2012/ribline-3d-unet": [
        "rib_atlas.joblib",
        "rib_unet_3d.pth",
        "train_config_unet.json",
    ],
    "wq2012/ribline-scf-pass2-autocontext": [
        "rib_atlas.joblib",
        "rib_forest_pass1.joblib",
        "rib_forest_pass2.joblib",
        "feature_config_pass1.json",
        "feature_config_img.json",
        "feature_config_ctx.json",
    ],
}


def download_pretrained_models(
    repo_id: str = DEFAULT_REPO_ID,
    local_dir: Optional[str] = None,
    filenames: Optional[List[str]] = None,
    token: Optional[str] = None,
) -> Dict[str, str]:
    """Downloads pretrained RibLine checkpoints from Hugging Face Hub.

    If ``local_dir`` already contains a requested file locally, that local path
    is returned directly without making a network request.

    Args:
        repo_id: Hugging Face repository ID or short alias (``"full"``,
            ``"anatomical-scf"``, ``"unet"``, ``"pass2"``).
        local_dir: Optional local directory to store or read downloaded files.
        filenames: Optional explicit list of filenames to fetch.
        token: Optional Hugging Face token (defaults to cached user token).

    Returns:
        Dictionary mapping each filename to its resolved local file path.
    """
    resolved_repo = MODEL_REPOS.get(repo_id, repo_id)
    if filenames is None:
        filenames = list(
            REPO_DEFAULT_FILES.get(
                resolved_repo, REPO_DEFAULT_FILES[DEFAULT_REPO_ID]
            )
        )

    resolved_paths: Dict[str, str] = {}
    missing_files: List[str] = []
    for fname in filenames:
        if local_dir is not None:
            cand = os.path.join(local_dir, fname)
            if os.path.exists(cand):
                resolved_paths[fname] = os.path.abspath(cand)
                continue
        missing_files.append(fname)

    if missing_files:
        from huggingface_hub import hf_hub_download

        for fname in missing_files:
            dl_kwargs = {"repo_id": resolved_repo, "filename": fname}
            if local_dir is not None:
                dl_kwargs["local_dir"] = local_dir
            if token is not None:
                dl_kwargs["token"] = token
            resolved_paths[fname] = hf_hub_download(**dl_kwargs)

    return resolved_paths


def load_pretrained_models(
    repo_id: str = DEFAULT_REPO_ID,
    local_dir: Optional[str] = None,
    device: str = "cpu",
    load_unet: bool = True,
    load_scf: bool = True,
    token: Optional[str] = None,
) -> dict:
    """Downloads and instantiates pretrained RibLine models from Hugging Face Hub.

    Args:
        repo_id: Hugging Face repository ID or short alias.
        local_dir: Optional local directory containing or caching checkpoints.
        device: Torch device for the 3D U-Net (default: ``"cpu"``).
        load_unet: Whether to load the 3D U-Net when present in the repository.
        load_scf: Whether to load the Semantic Context Forest when present.
        token: Optional Hugging Face token.

    Returns:
        Dictionary containing instantiated components (``atlas``, ``matcher``,
        ``snake``, and as applicable ``scf_anatomical``, ``feature_extractor``,
        ``unet``, ``scf_pass1``, ``scf_pass2``, and ``paths``).
    """
    resolved_repo = MODEL_REPOS.get(repo_id, repo_id)
    default_files = list(
        REPO_DEFAULT_FILES.get(resolved_repo, REPO_DEFAULT_FILES[DEFAULT_REPO_ID])
    )
    if not load_unet:
        default_files = [
            f for f in default_files if f not in ("rib_unet_3d.pth", "train_config_unet.json")
        ]
    if not load_scf:
        default_files = [
            f
            for f in default_files
            if not f.startswith("rib_forest_") and not f.startswith("feature_config_")
        ]

    paths = download_pretrained_models(
        repo_id=resolved_repo,
        local_dir=local_dir,
        filenames=default_files,
        token=token,
    )

    bundle: dict = {"repo_id": resolved_repo, "local_dir": local_dir, "paths": paths}
    if "rib_atlas.joblib" in paths:
        atlas = RibCageStatisticalAtlas.load(paths["rib_atlas.joblib"])
        bundle["atlas"] = atlas
        bundle["matcher"] = RibTopologyMatcher(atlas=atlas)
    else:
        bundle["atlas"] = None
        bundle["matcher"] = RibTopologyMatcher()
    bundle["snake"] = RibSnake()

    if load_scf and "rib_forest_anatomical.joblib" in paths:
        bundle["scf_anatomical"] = RibForest.load(
            paths["rib_forest_anatomical.joblib"]
        )
        bundle["forest"] = bundle["scf_anatomical"]
        if "feature_config_anatomical.json" in paths:
            with open(paths["feature_config_anatomical.json"], "r") as f:
                bundle["feature_extractor"] = FeatureExtractor.from_config(
                    json.load(f)
                )

    if load_scf and "rib_forest_pass1.joblib" in paths:
        bundle["scf_pass1"] = RibForest.load(paths["rib_forest_pass1.joblib"])
    if load_scf and "rib_forest_pass2.joblib" in paths:
        bundle["scf_pass2"] = RibForest.load(paths["rib_forest_pass2.joblib"])

    if load_unet and "rib_unet_3d.pth" in paths:
        try:
            from ribline.model.unet.model import RibUNet3D
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required to load the 3D U-Net checkpoint. "
                "Install with `pip install \"ribline[torch]\"` or pass `load_unet=False` "
                "for CPU-only Anatomical SCF inference."
            ) from exc

        bundle["unet"] = RibUNet3D.load(
            paths["rib_unet_3d.pth"], map_location=device
        )

    return bundle


class RibLinePipeline:
    """High-level end-to-end 3D rib centerline extraction and labeling pipeline.

    Wraps Stage 1 (canonical thoracic frame), Stage 2 (Anatomically Anchored SCF
    and/or lightweight 3D U-Net), and Stage 3 (skeleton graph extraction,
    bilateral Viterbi DP labeling, and ``RibSnake`` refinement) behind a single
    ``predict()`` interface.

    Example::

        from ribline import RibLinePipeline

        pipe = RibLinePipeline.from_pretrained("wq2012/ribline-3d-ct-centerline")
        ribs = pipe.predict("path/to/thoracic_ct.nii.gz")
    """

    def __init__(
        self,
        atlas: Optional[RibCageStatisticalAtlas] = None,
        scf_forest: Optional[RibForest] = None,
        feature_extractor: Optional[FeatureExtractor] = None,
        unet=None,
        device: str = "cpu",
        mode: str = "hybrid",
    ):
        if mode not in ("hybrid", "scf", "unet"):
            raise ValueError(f"Unsupported mode {mode!r}; expected 'hybrid', 'scf', or 'unet'.")
        self.atlas = atlas
        self.scf_forest = scf_forest
        self.feature_extractor = feature_extractor
        self.unet = unet
        self.device = device
        self.mode = mode
        self.matcher = RibTopologyMatcher(atlas=atlas)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = DEFAULT_REPO_ID,
        local_dir: Optional[str] = None,
        device: str = "cpu",
        mode: Optional[str] = None,
        token: Optional[str] = None,
    ) -> "RibLinePipeline":
        """Downloads checkpoints from Hugging Face Hub and builds a ready-to-run pipeline."""
        resolved_repo = MODEL_REPOS.get(repo_id, repo_id)
        if mode is None:
            if resolved_repo == MODEL_REPOS["anatomical-scf"]:
                mode = "scf"
            elif resolved_repo == MODEL_REPOS["unet"]:
                mode = "unet"
            else:
                mode = "hybrid"

        load_scf = mode in ("hybrid", "scf")
        load_unet = mode in ("hybrid", "unet")
        bundle = load_pretrained_models(
            repo_id=resolved_repo,
            local_dir=local_dir,
            device=device,
            load_unet=load_unet,
            load_scf=load_scf,
            token=token,
        )
        return cls(
            atlas=bundle.get("atlas"),
            scf_forest=bundle.get("scf_anatomical"),
            feature_extractor=bundle.get("feature_extractor"),
            unet=bundle.get("unet"),
            device=device,
            mode=mode,
        )

    def predict_with_metadata(
        self,
        ct_image: Union[str, sitk.Image],
        threshold: float = 0.45,
        rf_weight: float = 0.75,
        min_length: float = 22.0,
        labeling: str = "viterbi",
        refine: bool = True,
    ) -> dict:
        """Runs Stages 1-3 on a CT path or ``SimpleITK.Image`` and returns centerlines + diagnostics."""
        image = load_image(ct_image) if isinstance(ct_image, str) else ct_image
        ct_arr = sitk.GetArrayFromImage(image).astype(np.float32)
        spacing = image.GetSpacing()
        origin = image.GetOrigin()

        frame = extract_thoracic_frame(ct_arr, spacing=spacing, origin=origin)

        scf_prob = None
        if self.mode in ("hybrid", "scf"):
            if self.scf_forest is None or self.feature_extractor is None:
                raise RuntimeError("Anatomical SCF forest and feature extractor are required for SCF/hybrid mode.")
            from ribline.pipeline.inference import predict_volume_forest

            feat_imgs = self.feature_extractor.compute_features(image, frame=frame)
            scf_prob = predict_volume_forest(
                self.scf_forest, self.feature_extractor, image, feature_images=feat_imgs
            )

        unet_prob = None
        if self.mode in ("hybrid", "unet"):
            if self.unet is None:
                raise RuntimeError("3D U-Net model is required for U-Net/hybrid mode.")
            from ribline.pipeline.inference_unet import sliding_window_inference

            unet_prob = sliding_window_inference(self.unet, ct_arr, device=self.device)

        if self.mode == "hybrid":
            prob_arr = np.maximum(unet_prob, float(rf_weight) * scf_prob)
        elif self.mode == "scf":
            prob_arr = scf_prob
        else:
            prob_arr = unet_prob

        extractor = CenterlineExtractor(threshold=threshold)
        curves = extractor.extract(
            prob_arr,
            spacing=spacing,
            origin=origin,
            min_length=min_length,
            hu_arr=ct_arr,
            frame=frame,
            atlas=self.atlas,
        )
        if labeling == "zsort":
            labeled = self.matcher.match_zsort(curves, frame=frame)
        else:
            labeled = self.matcher.match(curves, frame=frame)

        if refine:
            snake = RibSnake(spacing=spacing)
            ribs = snake.refine(
                labeled, ct_arr, origin=origin, prob_np=prob_arr, frame=frame, atlas=self.atlas
            )
        else:
            ribs = labeled

        return {
            "ribs": ribs,
            "frame": frame,
            "prob": prob_arr,
            "unet_prob": unet_prob,
            "scf_prob": scf_prob,
        }

    def predict(
        self,
        ct_image: Union[str, sitk.Image],
        threshold: float = 0.45,
        rf_weight: float = 0.75,
        min_length: float = 22.0,
        labeling: str = "viterbi",
        refine: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Runs Stages 1-3 and returns a dict mapping rib names (``R01..L12``) to ``(N, 3)`` mm curves."""
        return self.predict_with_metadata(
            ct_image=ct_image,
            threshold=threshold,
            rf_weight=rf_weight,
            min_length=min_length,
            labeling=labeling,
            refine=refine,
        )["ribs"]
