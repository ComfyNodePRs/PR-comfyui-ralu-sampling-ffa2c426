import comfy.model_management
import comfy.sample
import comfy.sampler_helpers
import comfy.samplers
import torch
import torch.nn.functional as F

from .ralu_engine import (
    build_stage_schedule,
    compute_ralu_2stage_params,
    sample_cholesky_spatial_noise,
)
from .ralu_family_adapters import (
    _extract_common_conditioning,
    _prepare_sampling,
    _run_sd3_stage_denoise_loop,
)


SD3_LATENT_DOMAIN_KEY = "ralu_sd3_domain"
SD3_MODEL_DOMAIN = "model_in"
SD3_TARGET_H_KEY = "ralu_sd3_target_h"
SD3_TARGET_W_KEY = "ralu_sd3_target_w"
SD3_SCALE_KEY = "ralu_sd3_scale_factor"
SD3_STAGE_KEY = "ralu_sd3_stage"
SD3_NOISE_SEED_KEY = "ralu_sd3_noise_seed"
SD3_RALU_PARAMS_KEY = "ralu_sd3_2stage_params"

SD3_FIXED_UPSCALE_FACTOR = 2


def _prepare_model_space_latent(latent, real_model, device, dtype):
    samples = latent["samples"].to(device=device, dtype=dtype)
    if latent.get(SD3_LATENT_DOMAIN_KEY) == SD3_MODEL_DOMAIN:
        return samples
    if torch.count_nonzero(samples) > 0:
        return real_model.process_latent_in(samples)
    return samples


def _latent_with_metadata(latent, samples, **metadata):
    out = latent.copy()
    out["samples"] = samples.to(device=comfy.model_management.intermediate_device())
    out[SD3_LATENT_DOMAIN_KEY] = SD3_MODEL_DOMAIN
    for key, value in metadata.items():
        out[key] = value
    return out


def _finalize_output_latent(latent, samples, real_model):
    final_latent = real_model.process_latent_out(samples.to(torch.float32)).to(latent["samples"].dtype)
    out = latent.copy()
    out["samples"] = final_latent.to(device=comfy.model_management.intermediate_device())
    for key in (
        SD3_LATENT_DOMAIN_KEY,
        SD3_TARGET_H_KEY,
        SD3_TARGET_W_KEY,
        SD3_SCALE_KEY,
        SD3_STAGE_KEY,
        SD3_NOISE_SEED_KEY,
        SD3_RALU_PARAMS_KEY,
    ):
        out.pop(key, None)
    return out, final_latent


def run_sd3_lowres_denoise(
    model,
    conditioning,
    negative_conditioning,
    latent,
    noise_state,
    lowres_steps: int,
    e_transition: float,
    downscale_factor: int,
    cfg_scale: float,
    use_ralu_default: bool = True,
    highres_steps_hint: int = 20,
):
    """RALU-aligned low-resolution denoising (stage 1 of 2).

    Uses ``build_stage_schedule`` for shift-aware sigma scheduling and the
    unified ``_run_sd3_stage_denoise_loop`` Euler loop, matching the Flux
    RALU stage-1 approach.
    """
    latent_samples = latent["samples"]
    if downscale_factor != SD3_FIXED_UPSCALE_FACTOR:
        raise ValueError("SD3LowResDenoise currently supports only 2x upscale factor.")
    latent_samples = comfy.sample.fix_empty_latent_channels(
        model,
        latent_samples,
        latent.get("downscale_ratio_spacial", None),
    )
    working_latent = latent.copy()
    working_latent["samples"] = latent_samples

    noise_seed = int(getattr(noise_state, "seed", 0))
    target_h = int(latent_samples.shape[-2] * downscale_factor)
    target_w = int(latent_samples.shape[-1] * downscale_factor)

    # -- Compute 2-stage RALU params (aligned with Flux RALU) --
    params = compute_ralu_2stage_params(
        use_ralu_default=use_ralu_default,
        n_values=[lowres_steps, highres_steps_hint],
        e1=e_transition,
        scheduler_shift=3.0,
        total_steps=0,  # do not rescale; use provided steps directly
    )
    # Override lowres steps from the user's explicit input
    params["N"][0] = int(lowres_steps)

    stage1_schedule = build_stage_schedule(params, stage_idx=0, device="cpu")

    # -- Prepare model and conditioning --
    expected_shape = (
        latent_samples.shape[0],
        latent_samples.shape[1],
        target_h,
        target_w,
    )
    converted_conds, real_model, loaded_models = _prepare_sampling(
        model,
        conditioning,
        expected_shape,
        negative_conditioning=negative_conditioning,
    )

    try:
        model.pre_run()

        device = model.load_device
        dtype = real_model.get_dtype_inference()
        conditioning_data = _extract_common_conditioning(
            conditioning, latent_samples.shape[0], device, dtype,
        )
        negative_conditioning_data = None
        if negative_conditioning is not None:
            negative_conditioning_data = _extract_common_conditioning(
                negative_conditioning, latent_samples.shape[0], device, dtype,
            )

        # -- Model-domain latent + noise (aligned with Flux RALU L237-243) --
        latent_image = latent_samples.to(device=device, dtype=dtype)
        if torch.count_nonzero(latent_image) > 0:
            latent_image = real_model.process_latent_in(latent_image)

        noise = noise_state.generate_noise(working_latent).to(device=device, dtype=dtype)

        initial_sigma = stage1_schedule["timestep_fractions"][0].to(device=device, dtype=dtype)
        initial_latent = initial_sigma.view(1, 1, 1, 1) * noise + (1.0 - initial_sigma.view(1, 1, 1, 1)) * latent_image

        # -- Stage 1: unified denoise loop --
        model_latents, _, _ = _run_sd3_stage_denoise_loop(
            real_model,
            conditioning_data,
            initial_latent,
            stage1_schedule["timestep_fractions"].to(device=device),
            negative_conditioning_data=negative_conditioning_data,
            cfg_scale=cfg_scale,
        )

        # -- Pack metadata for HighRes stage --
        out = _latent_with_metadata(
            working_latent,
            model_latents,
            **{
                SD3_TARGET_H_KEY: target_h,
                SD3_TARGET_W_KEY: target_w,
                SD3_SCALE_KEY: int(downscale_factor),
                SD3_STAGE_KEY: "lowres_complete",
                SD3_NOISE_SEED_KEY: noise_seed,
                SD3_RALU_PARAMS_KEY: params,
            },
        )

        debug_payload = {
            "stage": "lowres_denoise",
            "lowres_steps": int(lowres_steps),
            "e_transition": float(e_transition),
            "upscale_factor": int(downscale_factor),
            "latent_shape_in": list(latent_samples.shape),
            "latent_shape_out": list(model_latents.shape),
            "cfg_scale": float(cfg_scale),
            "use_ralu_default": bool(use_ralu_default),
            "ralu_Z": float(params["Z"]),
            "ralu_shift_stage1": float(params["shift"][0]),
            "ralu_shift_stage2": float(params["shift"][1]),
            "ralu_alpha": float(params["alpha"]),
            "ralu_beta": float(params["beta"]),
            "ralu_s_next": float(params["s"][1]),
            "noise_seed": noise_seed,
            "schedule_start_sigma": float(stage1_schedule["timestep_fractions"][0].item()),
            "schedule_end_sigma": float(stage1_schedule["timestep_fractions"][-1].item()),
            "sampler_name": "euler_unified",
            "scheduler_mode": "ralu_shift_aware",
        }
        return out, debug_payload

    finally:
        model.cleanup()
        comfy.sampler_helpers.cleanup_models(converted_conds, loaded_models)


def run_sd3_highres_denoise(
    model,
    conditioning,
    negative_conditioning,
    latent,
    highres_steps: int,
    cfg_scale: float,
    end_sigma: float = 0.0,
):
    """RALU-aligned high-resolution denoising (stage 2 of 2).

    Performs nearest 2x upsampling, injects Cholesky-correlated noise using
    the Flux RALU Z value, and denoises with shift-aware scheduling via the
    unified ``_run_sd3_stage_denoise_loop`` Euler loop.
    """
    latent_samples = latent["samples"]
    target_h = int(latent.get(SD3_TARGET_H_KEY, 0))
    target_w = int(latent.get(SD3_TARGET_W_KEY, 0))
    scale_factor = int(latent.get(SD3_SCALE_KEY, 0))
    if latent.get(SD3_LATENT_DOMAIN_KEY) != SD3_MODEL_DOMAIN:
        raise ValueError("SD3HighResDenoise expects the latent produced by SD3LowResDenoise.")
    if scale_factor != SD3_FIXED_UPSCALE_FACTOR:
        raise ValueError("SD3HighResDenoise currently supports only 2x upscale factor.")
    if target_h != latent_samples.shape[-2] * SD3_FIXED_UPSCALE_FACTOR or target_w != latent_samples.shape[-1] * SD3_FIXED_UPSCALE_FACTOR:
        raise ValueError("Low-resolution latent metadata does not match a valid 2x high-resolution target.")

    # -- Recompute a self-consistent 2-stage parameter set using the final
    #    lowres/highres step counts.  The lowres stage stores the solved
    #    transition state (N[0], e[0], Z); highres must not only overwrite
    #    N[1], it must rebuild shift/derived values against the final pair.
    stored_params = latent.get(SD3_RALU_PARAMS_KEY)
    if stored_params is None:
        raise ValueError("SD3HighResDenoise: missing RALU params. Ensure SD3LowResDenoise ran first.")
    lowres_steps = int(stored_params["N"][0])
    e_transition = float(stored_params["e"][0])
    z_value = float(stored_params["Z"])
    params = compute_ralu_2stage_params(
        use_ralu_default=False,
        n_values=[lowres_steps, int(highres_steps)],
        e1=e_transition,
        scheduler_shift=3.0,
        total_steps=0,
        z_override=z_value,
    )

    stage2_schedule = build_stage_schedule(params, stage_idx=1, device="cpu")

    expected_shape = (
        latent_samples.shape[0],
        latent_samples.shape[1],
        target_h,
        target_w,
    )
    converted_conds, real_model, loaded_models = _prepare_sampling(
        model,
        conditioning,
        expected_shape,
        negative_conditioning=negative_conditioning,
    )

    try:
        model.pre_run()

        device = model.load_device
        dtype = real_model.get_dtype_inference()
        conditioning_data = _extract_common_conditioning(
            conditioning, latent_samples.shape[0], device, dtype,
        )
        negative_conditioning_data = None
        if negative_conditioning is not None:
            negative_conditioning_data = _extract_common_conditioning(
                negative_conditioning, latent_samples.shape[0], device, dtype,
            )

        model_latents = _prepare_model_space_latent(latent, real_model, device, dtype)
        noise_seed = int(latent.get(SD3_NOISE_SEED_KEY, 0))

        # -- Nearest 2x upsample (equivalent to Flux repeat_interleave in spatial) --
        upscaled = F.interpolate(
            model_latents,
            size=(target_h, target_w),
            mode="nearest",
        )

        # -- Cholesky correlated noise (aligned with Flux sample_segment) --
        compensation_noise = sample_cholesky_spatial_noise(
            upscaled.shape,
            seed=noise_seed,
            z_value=params["Z"],
            block_factor=SD3_FIXED_UPSCALE_FACTOR,
            device=device,
            dtype=dtype,
        )

        # -- RALU noise injection (aligned with Flux apply_stage_noise) --
        # highres_latents = beta * upscaled + alpha * noise
        highres_latents = params["beta"] * upscaled + params["alpha"] * compensation_noise

        # -- Stage 2: unified denoise loop with shift-aware schedule --
        model_latents, _, _ = _run_sd3_stage_denoise_loop(
            real_model,
            conditioning_data,
            highres_latents,
            stage2_schedule["timestep_fractions"].to(device=device),
            negative_conditioning_data=negative_conditioning_data,
            cfg_scale=cfg_scale,
        )

        out, final_latent = _finalize_output_latent(latent, model_latents, real_model)

        debug_payload = {
            "stage": "highres_denoise",
            "upsample_mode": "nearest_2x_fixed",
            "noise_policy": "cholesky_ralu",
            "recomputed_params_for_highres": True,
            "lowres_steps": int(lowres_steps),
            "ralu_Z": float(params["Z"]),
            "ralu_alpha": float(params["alpha"]),
            "ralu_beta": float(params["beta"]),
            "ralu_s_next": float(params["s"][1]),
            "ralu_gamma": float(-1.0 / (params["Z"] ** 2) + 1e-6),
            "ralu_shift_stage2": float(params["shift"][1]),
            "start_sigma": float(stage2_schedule["timestep_fractions"][0].item()),
            "end_sigma": float(stage2_schedule["timestep_fractions"][-1].item()),
            "highres_steps": int(highres_steps),
            "cfg_scale": float(cfg_scale),
            "latent_shape_in": list(latent_samples.shape),
            "latent_shape_after_upsample": list(upscaled.shape),
            "latent_shape_out": list(final_latent.shape),
            "final_latent_mean": float(final_latent.float().mean().item()),
            "final_latent_std": float(final_latent.float().std().item()),
            "final_latent_min": float(final_latent.float().min().item()),
            "final_latent_max": float(final_latent.float().max().item()),
        }
        return out, debug_payload

    finally:
        model.cleanup()
        comfy.sampler_helpers.cleanup_models(converted_conds, loaded_models)
