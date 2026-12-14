"""WanSHLightingTransferV2 — Spherical-Harmonics lighting extraction & transfer.

Implements the standard Basri-Jacobs SH lighting model (L=2, 9 basis):

    I(p) = ρ(p) · Σ_{i=0..8}  L_i · Y_i(n(p))

For a Lambertian surface with albedo ρ and surface normal n, the irradiance
under distant lighting is a low-rank function projected onto 9 SH basis
functions. We do the per-channel least-squares fit:

    Y c = I            (Y: N×9 basis matrix, c: 9, I: N intensity)

Inputs:
  - source_image : IMAGE  -- the lit reference (any frames B,H,W,3, float [0,1])
  - source_normal: IMAGE  -- per-pixel surface normals encoded RGB
                              channel R = nx (0..1 maps to -1..1)
                              channel G = ny
                              channel B = nz   (Z+ out of screen)
  - albedo       : IMAGE  -- optional; if absent we use intensity / max as a
                              rough albedo prior (still works for relative
                              transfer; for absolute, supply true albedo).
  - target_image : IMAGE  -- optional; the image to RELIGHT.
  - target_normal: IMAGE  -- optional; normals for the target.
  - operation    : "fit_only" | "transfer" | "rotate_lights"
  - rotate_yaw / rotate_pitch: degrees, for "rotate_lights" mode (rotates SH).

Outputs:
  - relit_image  : IMAGE  -- target_image relit by source SH coeffs (or source
                              relit by itself / rotated lights).
  - sh_coeffs_json: STRING -- per-frame {sh: [[r9],[g9],[b9]], rms_err: ..}.
  - shading_map  : IMAGE  -- the irradiance map computed from the SH fit
                              (great for verification — should match the
                              source's smooth shading).
"""

from __future__ import annotations

import json
import math
from typing import Optional

import numpy as np
import torch

from .._is_changed_util import hash_args_and_kwargs


def _c2c_interrupt_check():
    """L9.525: raise ComfyUI's InterruptProcessingException when Stop was pressed; no-op outside ComfyUI."""
    try:
        import comfy.model_management as _c2c_mm
    except Exception:  # noqa: BLE001 - stand-alone / tests without ComfyUI
        return
    _c2c_mm.throw_exception_if_processing_interrupted()


# SH basis (real-valued, L=2, 9 components)
# Coefficients from Ramamoorthi & Hanrahan 2001
_C0 = 0.282095          # Y_00
_C1 = 0.488603          # Y_1{-1,0,1}
_C2 = 1.092548          # Y_2{-2,-1,1}
_C3 = 0.315392          # Y_20 const
_C4 = 0.546274          # Y_22


def _sh_basis(n: np.ndarray) -> np.ndarray:
    """n: (N,3) normalised normals -> Y: (N,9)."""
    x = n[:, 0]
    y = n[:, 1]
    z = n[:, 2]
    Y = np.stack([
        np.full_like(x, _C0),
        _C1 * y,
        _C1 * z,
        _C1 * x,
        _C2 * x * y,
        _C2 * y * z,
        _C3 * (3 * z * z - 1),
        _C2 * x * z,
        _C4 * (x * x - y * y),
    ], axis=1)
    return Y


def _decode_normals(normal_rgb: np.ndarray) -> np.ndarray:
    """RGB [0,1] -> XYZ in [-1,1], normalised."""
    n = normal_rgb.astype(np.float32) * 2.0 - 1.0
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.maximum(norm, 1e-6)


def _luminance(img: np.ndarray) -> np.ndarray:
    return img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722


def _fit_sh(image: np.ndarray, normals: np.ndarray,
            albedo: Optional[np.ndarray]) -> tuple[np.ndarray, float]:
    """Per-channel SH fit. Returns coeffs (3,9) and rms residual."""
    H, W, _ = image.shape
    n = normals.reshape(-1, 3)
    Y = _sh_basis(n)                 # (N, 9)
    coeffs = np.zeros((3, 9), dtype=np.float32)
    residuals = []
    for c in range(3):
        I = image[..., c].reshape(-1).astype(np.float32)
        if albedo is not None:
            rho = albedo[..., c].reshape(-1).astype(np.float32)
            rho = np.maximum(rho, 1e-3)
            I_norm = I / rho
        else:
            I_norm = I
        sol, res, _, _ = np.linalg.lstsq(Y, I_norm, rcond=None)
        coeffs[c] = sol.astype(np.float32)
        pred = Y @ sol
        residuals.append(float(np.sqrt(np.mean((pred - I_norm) ** 2))))
    return coeffs, float(np.mean(residuals))


def _render_sh(coeffs: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """coeffs (3,9), normals (H,W,3) -> (H,W,3) irradiance."""
    H, W, _ = normals.shape
    Y = _sh_basis(normals.reshape(-1, 3))         # (N,9)
    irr = (Y @ coeffs.T).reshape(H, W, 3)         # (H,W,3)
    return np.clip(irr, 0, None).astype(np.float32)


def _sphere_dirs(n: int = 256) -> np.ndarray:
    """Well-spread unit directions (Fibonacci sphere) for exact SH re-projection."""
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5 ** 0.5) * i
    return np.stack([np.cos(theta) * np.sin(phi), np.cos(phi), np.sin(theta) * np.sin(phi)], axis=1)


def _rotate_sh_y_axis(coeffs: np.ndarray, yaw_rad: float) -> np.ndarray:
    """Rotate L<=2 SH lighting about the vertical (Y, up) axis: the light turns left / right, as a head yaw would.

    A22 L9.121 W11: the old closed form mixed the m=+-1 terms of the x and y basis functions (and the L=2 xy /
    x^2-y^2 pair), which is a roll about Z - "yaw" turned the light in the image plane. Now the 9x9 rotation matrix
    is built by re-projection: f'(n) = f(R^T n) evaluated on well-spread directions and fitted by least squares,
    which is exact for L<=2 (rotations keep each band separate). R = R_y(yaw): +90 deg turns +x towards -z.
    Basis order as _sh_basis: [1, y, z, x, xy, yz, 3z^2-1, xz, x^2-y^2]."""
    c, s_ = math.cos(yaw_rad), math.sin(yaw_rad)
    R = np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]], dtype=np.float64)
    dirs = _sphere_dirs()
    Y = _sh_basis(dirs).astype(np.float64)                 # f at n
    Yr = _sh_basis(dirs @ R).astype(np.float64)            # rows n_i @ R = (R^T n_i)^T: f at R^T n
    M = np.linalg.lstsq(Y, Yr, rcond=None)[0]              # (9, 9): Y @ M = Yr
    return (coeffs.astype(np.float64) @ M.T).astype(coeffs.dtype)


class WanSHLightingTransferV2:
    CATEGORY = "WanAnimatePreprocess_V2/Lighting"
    FUNCTION = "execute"
    RETURN_TYPES = ("IMAGE", "STRING", "IMAGE")
    RETURN_NAMES = ("relit_image", "sh_coeffs_json", "shading_map")
    OUTPUT_TOOLTIPS = (
        "Relit IMAGE batch from the spherical-harmonics transfer, light rotation, or source fit. Connect to a compositor, preview, or video output node.",
        "JSON containing the operation mode and per-frame 9-band RGB SH coefficients with RMS error. Connect to a text display or logging node.",
        "Pure spherical-harmonics irradiance IMAGE batch scaled by intensity. Connect to a preview node to verify lighting or a blend/multiply node.",
    )
    DESCRIPTION = ("Spherical-harmonics lighting fit (L=2, 9 basis, per RGB channel) "
                   "with optional relighting onto a target. Basri-Jacobs/Ramamoorthi formulation.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_image": ("IMAGE", {"tooltip": "Lit source image batch (B,H,W,3) from which 9-band spherical-harmonics lighting coefficients are fitted."}),
                "source_normal": ("IMAGE", {"tooltip": "RGB surface normal map matching source_image (1 frame is broadcast across the batch) used to fit the spherical-harmonics lighting."}),
                "operation": (["fit_only", "transfer", "rotate_lights"], {"default": "fit_only",
                                                                          "tooltip": "Lighting operation: 'fit_only' reconstructs source lighting, 'transfer' relights target_image using source SH coefficients, and 'rotate_lights' yaws the fitted lighting around the vertical axis."}),
                "rotate_yaw_deg": ("FLOAT", {"default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0,
                                             "tooltip": "Horizontal light rotation angle in degrees around the vertical Y axis when operation is 'rotate_lights'. Positive or negative values swing the fitted illumination left or right."}),
                "intensity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05,
                                        "tooltip": "Output brightness multiplier applied to both relit_image and shading_map. Raising it brightens the relit result; lowering it toward 0 dims it."}),
            },
            "optional": {
                "source_albedo": ("IMAGE", {"tooltip": "Optional source albedo map used to factor out surface color during SH fitting. Leave unconnected to fit directly on source_image intensity."}),
                "target_image": ("IMAGE", {"tooltip": "Target image batch to relight when operation is 'transfer'. Required for 'transfer'; ignored otherwise."}),
                "target_normal": ("IMAGE", {"tooltip": "Target RGB surface normal map used to shade target_image when operation is 'transfer'. Required for 'transfer'."}),
                "target_albedo": ("IMAGE", {"tooltip": "Optional target albedo map for 'transfer' mode. When omitted, target albedo is approximated by dividing target_image by its own fitted shading."}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return hash_args_and_kwargs(**kwargs)

    def execute(self, source_image, source_normal, operation, rotate_yaw_deg, intensity,
                source_albedo=None, target_image=None, target_normal=None, target_albedo=None):
        for label, img in (("source_image", source_image), ("source_normal", source_normal)):
            if not isinstance(img, torch.Tensor) or img.ndim != 4 or img.shape[-1] != 3:
                raise ValueError(
                    f"WanSHLightingTransferV2: {label} expected (B,H,W,3); got {tuple(getattr(img, 'shape', ()))}"
                )
        with torch.inference_mode():
            return self._execute_impl(
                source_image, source_normal, operation, rotate_yaw_deg, intensity,
                source_albedo, target_image, target_normal, target_albedo,
            )

    def _execute_impl(self, source_image, source_normal, operation, rotate_yaw_deg, intensity,
                source_albedo=None, target_image=None, target_normal=None, target_albedo=None):

        src_img = source_image.detach().cpu().numpy().astype(np.float32)
        src_nrm = source_normal.detach().cpu().numpy().astype(np.float32)
        if src_img.shape[:3] != src_nrm.shape[:3]:
            # broadcast first normal frame across all source frames
            if src_nrm.shape[0] == 1 and src_img.shape[0] > 1:
                src_nrm = np.repeat(src_nrm, src_img.shape[0], axis=0)
            else:
                raise ValueError("WanSHLightingTransferV2: source_image and source_normal must align (B,H,W).")

        src_alb = source_albedo.detach().cpu().numpy().astype(np.float32) if source_albedo is not None else None
        tgt_img = target_image.detach().cpu().numpy().astype(np.float32) if target_image is not None else None
        tgt_nrm = target_normal.detach().cpu().numpy().astype(np.float32) if target_normal is not None else None
        tgt_alb = target_albedo.detach().cpu().numpy().astype(np.float32) if target_albedo is not None else None

        if operation == "transfer" and (tgt_img is None or tgt_nrm is None):
            # A22 L9.121 W11: this fell through to fit_only and returned the source reconstruction as if it were a
            # transfer
            raise ValueError("WanSHLightingTransferV2: operation 'transfer' needs target_image and target_normal "
                             "connected (the lighting is moved onto that target).")

        B = src_img.shape[0]
        relit_frames = []
        shading_frames = []
        coeffs_log = []

        for i in range(B):
            _c2c_interrupt_check()  # L9.525 Stop button
            si = src_img[i]
            sn_rgb = src_nrm[i]
            sn = _decode_normals(sn_rgb)
            sa = src_alb[i] if src_alb is not None else None
            coeffs, rms = _fit_sh(si, sn, sa)

            if operation == "rotate_lights":
                coeffs_rot = _rotate_sh_y_axis(coeffs, math.radians(float(rotate_yaw_deg)))
                shading = _render_sh(coeffs_rot, sn)
                relit = sa * shading if sa is not None else shading
                if sa is None:
                    # rough: divide source by its own shading then multiply by rotated
                    own_shade = np.maximum(_render_sh(coeffs, sn), 1e-3)
                    relit = si / own_shade * shading
                relit = np.clip(relit * intensity, 0, 1).astype(np.float32)
                shading_frames.append(np.clip(shading * intensity, 0, 1))
                relit_frames.append(relit)
                coeffs_log.append({"sh": coeffs.tolist(), "sh_rotated": coeffs_rot.tolist(),
                                   "yaw_deg": float(rotate_yaw_deg), "rms_err": rms})
                continue

            if operation == "transfer" and tgt_img is not None and tgt_nrm is not None:
                j = min(i, tgt_img.shape[0] - 1)
                ti = tgt_img[j]
                tn = _decode_normals(tgt_nrm[j])
                ta = tgt_alb[min(j, (tgt_alb.shape[0] - 1) if tgt_alb is not None else 0)] if tgt_alb is not None else None
                shading_new = _render_sh(coeffs, tn)
                if ta is not None:
                    relit = ta * shading_new
                else:
                    # Use intensity-based albedo proxy: target / its-own-shading-from-target-fit
                    coeffs_target, _ = _fit_sh(ti, tn, None)
                    own_shade = np.maximum(_render_sh(coeffs_target, tn), 1e-3)
                    relit = ti / own_shade * shading_new
                relit = np.clip(relit * intensity, 0, 1).astype(np.float32)
                shading_frames.append(np.clip(shading_new * intensity, 0, 1))
                relit_frames.append(relit)
                coeffs_log.append({"sh": coeffs.tolist(), "rms_err": rms, "applied_to": "target"})
                continue

            # fit_only: return source-reconstructed image
            shading = _render_sh(coeffs, sn)
            if sa is not None:
                recon = np.clip(sa * shading * intensity, 0, 1)
            else:
                recon = np.clip(shading * intensity, 0, 1)
            shading_frames.append(np.clip(shading * intensity, 0, 1))
            relit_frames.append(recon.astype(np.float32))
            coeffs_log.append({"sh": coeffs.tolist(), "rms_err": rms})

        relit_t = torch.from_numpy(np.stack(relit_frames, axis=0))
        shading_t = torch.from_numpy(np.stack(shading_frames, axis=0))
        return (relit_t,
                json.dumps({"operation": operation, "frames": coeffs_log}),
                shading_t)
