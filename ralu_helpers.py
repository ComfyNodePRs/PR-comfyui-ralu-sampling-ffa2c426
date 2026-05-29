import json

import comfy.model_management
import comfy.model_sampling
import comfy.sample
import node_helpers
import torch

from .ralu_engine import SUPPORTED_RALU_FAMILIES
from .ralu_family_adapters import run_family_ralu_sampler

NODE_VERSION = "0.6.0"
MODEL_FAMILIES = ["generic", "flux", "sdxl", "sd3"]
SAMPLER_NAMES = ["placeholder", "euler", "custom"]
SCHEDULER_MODES = ["placeholder", "normal", "ralu"]
NOISE_MODES = ["gaussian", "correlated_ralu"]
CONDITIONING_MODES = ["passthrough", "annotate_placeholder"]


def build_debug_info(node_name: str, family: str, message: str, implemented: bool = False, **extra) -> str:
    payload = {
        "node": node_name,
        "node_version": NODE_VERSION,
        "family": family,
        "implemented": implemented,
        "message": message,
    }
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=True, sort_keys=True)


def build_empty_latent(width: int, height: int, batch_size: int, channels: int, downscale_ratio=None) -> dict:
    latent = {
        "samples": torch.zeros(
            [batch_size, channels, height // 8, width // 8],
            device=comfy.model_management.intermediate_device(),
        )
    }
    if downscale_ratio is not None:
        latent["downscale_ratio_spacial"] = downscale_ratio
    return latent


class RALUPlaceholderNoise:
    def __init__(self, seed: int, noise_mode: str, width: int = 1024, height: int = 1024, batch_size: int = 1):
        self.seed = seed
        self.noise_mode = noise_mode
        self.width = width
        self.height = height
        self.batch_size = batch_size

    def generate_noise(self, input_latent):
        latent_image = input_latent["samples"]
        batch_inds = input_latent["batch_index"] if "batch_index" in input_latent else None
        return comfy.sample.prepare_noise(latent_image, self.seed, batch_inds)


def prepare_placeholder_noise(seed: int, noise_mode: str, width: int = 1024, height: int = 1024, batch_size: int = 1):
    return RALUPlaceholderNoise(seed=seed, noise_mode=noise_mode, width=width, height=height, batch_size=batch_size)


def adapt_conditioning(conditioning, guidance: float, mode: str, family: str):
    if mode == "annotate_placeholder":
        return node_helpers.conditioning_set_values(
            conditioning,
            {
                "guidance": guidance,
                "ralu_placeholder": False,
                "ralu_conditioning_mode": mode,
                "ralu_family": family,
            },
        )
    return conditioning


def adapt_model(model, width: int, height: int, model_family: str):
    if model_family == "flux":
        m = model.clone()

        max_shift = 1.15
        base_shift = 0.5
        x1 = 256
        x2 = 4096
        mm = (max_shift - base_shift) / (x2 - x1)
        b = base_shift - mm * x1
        shift = (width * height / (8 * 8 * 2 * 2)) * mm + b

        sampling_base = comfy.model_sampling.ModelSamplingFlux
        sampling_type = comfy.model_sampling.CONST

        class ModelSamplingAdvanced(sampling_base, sampling_type):
            pass

        model_sampling = ModelSamplingAdvanced(model.model.model_config)
        model_sampling.set_parameters(shift=shift)
        m.add_object_patch("model_sampling", model_sampling)
        return m

    if model_family == "sd3":
        m = model.clone()

        sampling_base = comfy.model_sampling.ModelSamplingDiscreteFlow
        sampling_type = comfy.model_sampling.CONST

        class ModelSamplingAdvanced(sampling_base, sampling_type):
            pass

        model_sampling = ModelSamplingAdvanced(model.model.model_config)
        model_sampling.set_parameters(shift=3.0, multiplier=1000)
        m.add_object_patch("model_sampling", model_sampling)
        return m

    return model


def _default_native_scheduler(family: str) -> str:
    if family == "sd3":
        return "sgm_uniform"
    return "normal"


def run_placeholder_sampler(
    model,
    conditioning,
    latent,
    noise_state,
    steps: int,
    scheduler_mode: str,
    sampler_name: str,
    family: str,
    negative_conditioning=None,
    use_ralu_default: bool = True,
    level: int = 4,
    up_ratio: float = 0.3,
    n_json: str = "",
    e_json: str = "",
    vae=None,
    debug_save_intermediates: bool = False,
    cfg_scale: float = 1.0,
):
    effective_scheduler_mode = scheduler_mode
    effective_sampler_name = sampler_name
    noise_mode = getattr(noise_state, "noise_mode", "gaussian") if noise_state is not None else "gaussian"

    # Backward-compatibility path:
    # Older workflow instances can keep placeholder widget values even after the node schema changed.
    # If this looks like the FLUX RALU workflow, promote the placeholder values automatically.
    if family == "flux" and scheduler_mode == "placeholder" and noise_mode == "correlated_ralu":
        effective_scheduler_mode = "ralu"
    if family == "flux" and sampler_name == "placeholder" and effective_scheduler_mode == "ralu":
        effective_sampler_name = "custom"

    if family not in (*SUPPORTED_RALU_FAMILIES, "generic", "sdxl"):
        raise ValueError(f"Unknown RALU family '{family}'.")

    if family in ("generic", "sdxl"):
        raise ValueError(
            f"RALU currently supports only {', '.join(SUPPORTED_RALU_FAMILIES)} for real execution. "
            f"family='{family}' is not implemented yet."
        )

    if effective_scheduler_mode == "normal":
        if effective_sampler_name in ("placeholder", "custom"):
            effective_sampler_name = "euler"

        latent_samples = latent["samples"]
        noise = noise_state.generate_noise(latent).to(device=comfy.model_management.intermediate_device(), dtype=latent_samples.dtype)
        negative = negative_conditioning if negative_conditioning is not None else []
        native_scheduler = _default_native_scheduler(family)
        samples = comfy.sample.sample(
            model,
            noise,
            steps=steps,
            cfg=cfg_scale,
            sampler_name=effective_sampler_name,
            scheduler=native_scheduler,
            positive=conditioning,
            negative=negative,
            latent_image=latent_samples,
            seed=getattr(noise_state, "seed", None),
        )
        out = latent.copy()
        out["samples"] = samples
        debug_info = build_debug_info(
            "RALUSamplerCore",
            family,
            "Native Comfy sampling executed through RALUSamplerCore in normal mode.",
            implemented=True,
            path="component",
            sampler_name=effective_sampler_name,
            scheduler_mode=effective_scheduler_mode,
            native_scheduler=native_scheduler,
            requested_sampler_name=sampler_name,
            requested_scheduler_mode=scheduler_mode,
            noise_mode=noise_mode,
            steps=steps,
            cfg_scale=cfg_scale,
            has_negative_conditioning=negative_conditioning is not None,
            final_latent_mean=float(samples.float().mean().item()),
            final_latent_std=float(samples.float().std().item()),
            final_latent_min=float(samples.float().min().item()),
            final_latent_max=float(samples.float().max().item()),
        )
        return out, debug_info

    if family in SUPPORTED_RALU_FAMILIES and effective_scheduler_mode == "ralu":
        out, debug_payload = run_family_ralu_sampler(
            family=family,
            model=model,
            conditioning=conditioning,
            negative_conditioning=negative_conditioning,
            latent=latent,
            noise_state=noise_state,
            steps=steps,
            use_ralu_default=use_ralu_default,
            level=level,
            up_ratio=up_ratio,
            n_json=n_json,
            e_json=e_json,
            vae=vae,
            debug_save_intermediates=debug_save_intermediates,
            cfg_scale=cfg_scale,
        )
        debug_info = build_debug_info(
            "RALUSamplerCore",
            family,
            "RALU sampler executed with the family-specific three-stage flow.",
            implemented=True,
            path="component",
            sampler_name=effective_sampler_name,
            scheduler_mode=effective_scheduler_mode,
            steps=steps,
            requested_sampler_name=sampler_name,
            requested_scheduler_mode=scheduler_mode,
            noise_mode=noise_mode,
            **debug_payload,
        )
        return out, debug_info

    debug_info = build_debug_info(
        "RALUSamplerCore",
        family,
        "Placeholder sampler core: returning input latent unchanged.",
        has_noise_state=noise_state is not None,
        implemented=False,
        path="component",
        sampler_name=effective_sampler_name,
        scheduler_mode=effective_scheduler_mode,
        requested_sampler_name=sampler_name,
        requested_scheduler_mode=scheduler_mode,
        noise_mode=noise_mode,
        steps=steps,
    )
    return latent, debug_info
