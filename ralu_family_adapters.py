import comfy.model_management
import comfy.sampler_helpers
import comfy.utils
import torch

from . import ralu_engine


def _extract_common_conditioning(conditioning, batch_size, device, dtype):
    if conditioning is None or len(conditioning) == 0:
        raise ValueError("RALU requires a non-empty conditioning input.")

    prompt_embeds, conditioning_meta = conditioning[0]
    pooled_prompt_embeds = conditioning_meta.get("pooled_output", None)
    if pooled_prompt_embeds is None:
        raise ValueError("RALU conditioning is missing pooled_output.")

    prompt_embeds = comfy.utils.repeat_to_batch_size(prompt_embeds, batch_size).to(device=device, dtype=dtype)
    pooled_prompt_embeds = comfy.utils.repeat_to_batch_size(pooled_prompt_embeds, batch_size).to(device=device, dtype=dtype)

    guidance_value = conditioning_meta.get("guidance", 3.5)
    if guidance_value is None:
        guidance = None
    else:
        guidance = torch.full((batch_size,), float(guidance_value), device=device, dtype=dtype)

    return {
        "prompt_embeds": prompt_embeds,
        "pooled_prompt_embeds": pooled_prompt_embeds,
        "guidance": guidance,
        "conditioning_count": len(conditioning),
    }


def _prepare_sampling(model, conditioning, latent_shape, negative_conditioning=None):
    converted_conds = {"positive": comfy.sampler_helpers.convert_cond(conditioning)}
    if negative_conditioning is not None:
        converted_conds["negative"] = comfy.sampler_helpers.convert_cond(negative_conditioning)
    real_model, _, loaded_models = comfy.sampler_helpers.prepare_sampling(
        model,
        latent_shape,
        converted_conds,
        model_options=model.model_options,
    )
    return converted_conds, real_model, loaded_models


def _pack_flux_tokens(latent):
    batch, channels, height, width = latent.shape
    if height % 2 != 0 or width % 2 != 0:
        raise ValueError("Flux packed-token path requires even latent height and width.")
    return (
        latent.reshape(batch, channels, height // 2, 2, width // 2, 2)
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(batch, (height // 2) * (width // 2), channels * 4)
    )


def _unpack_flux_tokens(tokens, latent_height, latent_width):
    batch, _, token_dim = tokens.shape
    channels = token_dim // 4
    return (
        tokens.reshape(batch, latent_height // 2, latent_width // 2, channels, 2, 2)
        .permute(0, 3, 1, 4, 2, 5)
        .reshape(batch, channels, latent_height, latent_width)
    )


def _prepare_base_latent_ids(height_steps, width_steps, device, batch_size=1, axes_dim=3):
    latent_ids = torch.zeros((height_steps, width_steps, axes_dim), device=device, dtype=torch.float32)
    if axes_dim > 1:
        latent_ids[:, :, 1] = torch.arange(height_steps, device=device, dtype=torch.float32).unsqueeze(1)
    if axes_dim > 2:
        latent_ids[:, :, 2] = torch.arange(width_steps, device=device, dtype=torch.float32).unsqueeze(0)
    latent_ids = latent_ids.reshape(1, height_steps * width_steps, axes_dim)
    return latent_ids.repeat(batch_size, 1, 1)


def _upsample_latent_ids(latent_ids, offset):
    offsets = torch.tensor([0.0, offset], dtype=torch.float32, device=latent_ids.device)
    grid_y, grid_x = torch.meshgrid(offsets, offsets, indexing="ij")
    candidate_offsets = torch.stack([grid_y, grid_x], dim=-1)

    first_col = latent_ids[:, :1]
    rest = latent_ids[:, 1:]
    rest_expanded = rest.unsqueeze(1).unsqueeze(1)
    modified_rest = rest_expanded + candidate_offsets.unsqueeze(0)

    first_col_expanded = first_col.unsqueeze(1).unsqueeze(1).expand(-1, 2, 2, -1)
    new_rows = torch.cat([first_col_expanded, modified_rest], dim=-1)
    return new_rows.reshape(-1, latent_ids.shape[-1])


def _sort_latents_and_ids(latents, latent_ids):
    _, indices_col2 = torch.sort(latent_ids[:, 2], stable=True)
    latent_ids_sorted = latent_ids[indices_col2]
    _, indices_col1 = torch.sort(latent_ids_sorted[:, 1], stable=True)
    final_indices = indices_col2[indices_col1]
    return latents[:, final_indices, :], latent_ids[final_indices]


def _extract_flux_conditioning(conditioning, batch_size, device, dtype, axes_dim, txt_ids_dims):
    conditioning_data = _extract_common_conditioning(conditioning, batch_size, device, dtype)
    prompt_embeds = conditioning_data["prompt_embeds"]

    txt_ids = torch.zeros((batch_size, prompt_embeds.shape[1], axes_dim), device=device, dtype=torch.float32)
    for dim_idx in txt_ids_dims:
        txt_ids[:, :, dim_idx] = torch.linspace(0, prompt_embeds.shape[1] - 1, steps=prompt_embeds.shape[1], device=device, dtype=torch.float32)

    conditioning_data["txt_ids"] = txt_ids
    return conditioning_data


def _run_flux_stage_denoise_loop(diffusion_model, flux_conditioning, latents, latent_ids, timesteps):
    prompt_embeds = flux_conditioning["prompt_embeds"]
    pooled_prompt_embeds = flux_conditioning["pooled_prompt_embeds"]
    txt_ids = flux_conditioning["txt_ids"]
    guidance = flux_conditioning["guidance"]

    batch_size = latents.shape[0]
    latent_ids_batched = latent_ids.unsqueeze(0).repeat(batch_size, 1, 1).to(device=latents.device, dtype=torch.float32)

    last_noise_pred = None
    last_next_timestep = None

    for i in range(len(timesteps) - 1):
        timestep = timesteps[i].expand(batch_size).to(device=latents.device, dtype=latents.dtype)
        next_timestep = timesteps[i + 1].to(device=latents.device, dtype=latents.dtype)

        noise_pred = diffusion_model.forward_orig(
            img=latents,
            img_ids=latent_ids_batched,
            txt=prompt_embeds,
            txt_ids=txt_ids,
            timesteps=timestep * 1e-3,
            y=pooled_prompt_embeds,
            guidance=guidance,
        )
        latents = latents.to(torch.float32) + noise_pred.to(torch.float32) * (next_timestep - timesteps[i]).to(torch.float32) * 1e-3
        latents = latents.to(dtype=prompt_embeds.dtype)
        last_noise_pred = noise_pred
        last_next_timestep = next_timestep * 1e-3

    return latents, last_noise_pred, last_next_timestep


def _select_and_expand_flux_stage2(latents, latent_ids, noise_pred, next_timestep, stage1_latent_height, stage1_latent_width, up_ratio, vae, real_model, debug_save_intermediates):
    latents_x0 = latents.to(torch.float32) - noise_pred.to(torch.float32) * float(next_timestep)
    latents_x0_4d = _unpack_flux_tokens(latents_x0, stage1_latent_height, stage1_latent_width)

    indices_1x, top_indices, stage2_debug = ralu_engine.select_stage2_indices(
        latents_x0_4d,
        up_ratio=up_ratio,
        vae=vae,
        real_model=real_model,
        debug_save_intermediates=debug_save_intermediates,
    )

    latents_1x = latents[:, indices_1x, :]
    latents_2x = latents[:, top_indices, :].repeat_interleave(4, dim=1)
    latent_ids_1x = latent_ids[indices_1x, :]
    latent_ids_2x = _upsample_latent_ids(latent_ids[top_indices, :], 0.5)

    new_latents = torch.cat([latents_1x, latents_2x], dim=1)
    new_ids = torch.cat([latent_ids_1x, latent_ids_2x], dim=0)
    return new_latents, new_ids, indices_1x, top_indices, stage2_debug


def _upsample_flux_stage3(latents, latent_ids, indices_1x):
    coarse_count = len(indices_1x)
    latents_1x = latents[:, :coarse_count, :].repeat_interleave(4, dim=1)
    latents_2x = latents[:, coarse_count:, :]

    latent_ids_1x = _upsample_latent_ids(latent_ids[:coarse_count, :], 0.5)
    latent_ids_2x = latent_ids[coarse_count:, :]

    latents = torch.cat([latents_1x, latents_2x], dim=1)
    latent_ids = torch.cat([latent_ids_1x, latent_ids_2x], dim=0) * 2.0
    return _sort_latents_and_ids(latents, latent_ids)


def _finalize_flux_latent(tokens, latent_height, latent_width, real_model):
    latent = _unpack_flux_tokens(tokens, latent_height, latent_width)
    return real_model.process_latent_out(latent.to(torch.float32))


def run_flux_ralu_sampler(
    model,
    conditioning,
    latent,
    noise_state,
    steps,
    use_ralu_default,
    level,
    up_ratio,
    n_json="",
    e_json="",
    vae=None,
    debug_save_intermediates=False,
):
    latent_samples = latent["samples"]
    batch_size, _, latent_height, latent_width = latent_samples.shape
    image_height = latent_height * 8
    image_width = latent_width * 8

    n_values = ralu_engine.parse_json_array(n_json, int)
    e_values = ralu_engine.parse_json_array(e_json, float)

    converted_conds, real_model, loaded_models = _prepare_sampling(model, conditioning, latent_samples.shape)

    try:
        model.pre_run()

        device = model.load_device
        dtype = real_model.get_dtype_inference()
        scheduler_shift = getattr(real_model.model_sampling, "shift", 1.15)
        params = ralu_engine.compute_ralu_params(
            use_ralu_default=use_ralu_default,
            level=level,
            n_values=n_values,
            e_values=e_values,
            up_ratio=up_ratio,
            scheduler_shift=scheduler_shift,
            total_steps=steps,
        )

        stage_schedules = [ralu_engine.build_stage_schedule(params, idx, device=device) for idx in range(3)]
        flux_conditioning = _extract_flux_conditioning(
            conditioning,
            batch_size=batch_size,
            device=device,
            dtype=dtype,
            axes_dim=len(real_model.diffusion_model.params.axes_dim),
            txt_ids_dims=list(real_model.diffusion_model.params.txt_ids_dims),
        )

        noise = noise_state.generate_noise(latent).to(device=device, dtype=dtype)
        latent_image = latent_samples.to(device=device, dtype=dtype)
        if torch.count_nonzero(latent_image) > 0:
            latent_image = real_model.process_latent_in(latent_image)

        initial_sigma = stage_schedules[0]["timestep_fractions"][0].to(device=device, dtype=dtype)
        initial_4d = initial_sigma.view(1, 1, 1, 1) * noise + (1.0 - initial_sigma.view(1, 1, 1, 1)) * latent_image

        stage1_4d = ralu_engine.downsample_stage1_latents(initial_4d)
        latents = _pack_flux_tokens(stage1_4d)
        latent_ids = _prepare_base_latent_ids(
            stage1_4d.shape[-2] // 2,
            stage1_4d.shape[-1] // 2,
            device=device,
            batch_size=1,
            axes_dim=len(real_model.diffusion_model.params.axes_dim),
        )[0]

        if getattr(noise_state, "noise_mode", "gaussian") == "correlated_ralu":
            stage_noises = ralu_engine.generate_correlated_token_noise(
                device=device,
                height=image_height,
                width=image_width,
                up_ratio=params["up_ratio"],
                z_value=params["Z"],
                batch_size=batch_size,
                latent_dim=latents.shape[-1],
                dtype=dtype,
                seed=getattr(noise_state, "seed", 0),
            )
        else:
            stage2_tokens = 4 * int((image_height // 32) * (image_width // 32) * params["up_ratio"]) + (
                (image_height // 32) * (image_width // 32) - int((image_height // 32) * (image_width // 32) * params["up_ratio"])
            )
            stage3_tokens = (image_height // 16) * (image_width // 16)
            stage_noises = ralu_engine.generate_gaussian_token_noise(
                device=device,
                stage2_shape=(batch_size, stage2_tokens, latents.shape[-1]),
                stage3_shape=(batch_size, stage3_tokens, latents.shape[-1]),
                dtype=dtype,
                seed=getattr(noise_state, "seed", 0),
            )

        latent_shapes = [list(latents.shape)]

        latents, last_noise_pred, last_next_timestep = _run_flux_stage_denoise_loop(
            real_model.diffusion_model,
            flux_conditioning,
            latents,
            latent_ids,
            stage_schedules[0]["timesteps"],
        )
        latent_shapes.append(list(latents.shape))

        latents, latent_ids, indices_1x, indices_2x, stage2_debug = _select_and_expand_flux_stage2(
            latents,
            latent_ids,
            last_noise_pred,
            last_next_timestep,
            stage1_latent_height=stage1_4d.shape[-2],
            stage1_latent_width=stage1_4d.shape[-1],
            up_ratio=params["up_ratio"],
            vae=vae,
            real_model=real_model,
            debug_save_intermediates=debug_save_intermediates,
        )

        latents = ralu_engine.apply_stage_noise(latents, stage_noises[0], params["alphas"][0], params["betas"][0])
        latent_shapes.append(list(latents.shape))

        latents, _, _ = _run_flux_stage_denoise_loop(
            real_model.diffusion_model,
            flux_conditioning,
            latents,
            latent_ids,
            stage_schedules[1]["timesteps"],
        )

        latents, latent_ids = _upsample_flux_stage3(latents, latent_ids, indices_1x)
        latents = ralu_engine.apply_stage_noise(latents, stage_noises[1], params["alphas"][1], params["betas"][1])
        latent_shapes.append(list(latents.shape))

        latents, _, _ = _run_flux_stage_denoise_loop(
            real_model.diffusion_model,
            flux_conditioning,
            latents,
            latent_ids,
            stage_schedules[2]["timesteps"],
        )

        final_latent = _finalize_flux_latent(latents, latent_height, latent_width, real_model).to(latent_samples.dtype)
        out = latent.copy()
        out["samples"] = final_latent.to(device=comfy.model_management.intermediate_device())

        debug_payload = {
            "adapter_mode": "token_sparse",
            "stage_count": 3,
            "latent_shapes": latent_shapes + [list(final_latent.shape)],
            "selected_indices": indices_2x.detach().cpu().tolist(),
            "selected_count": int(indices_2x.shape[0]),
            "conditioning_count": flux_conditioning["conditioning_count"],
            "requested_steps": int(steps),
            "effective_total_steps": int(sum(params["N"])),
            "use_ralu_default": bool(use_ralu_default),
            "level": int(level),
            "steps_locked_by_default": bool(use_ralu_default),
            "resolved_up_ratio": params["up_ratio"],
            "stage_steps": params["N"],
            "final_latent_mean": float(final_latent.float().mean().item()),
            "final_latent_std": float(final_latent.float().std().item()),
            "final_latent_min": float(final_latent.float().min().item()),
            "final_latent_max": float(final_latent.float().max().item()),
        }
        debug_payload.update(stage2_debug)
        return out, debug_payload
    finally:
        model.cleanup()
        comfy.sampler_helpers.cleanup_models(converted_conds, loaded_models)


def _predict_sd3_velocity(real_model, conditioning_data, latents, sigma, negative_conditioning_data=None, cfg_scale=1.0):
    cond_denoised = real_model.apply_model(
        latents,
        sigma,
        c_crossattn=conditioning_data["prompt_embeds"],
        control=None,
        transformer_options={},
        y=conditioning_data["pooled_prompt_embeds"],
    )

    if negative_conditioning_data is not None and cfg_scale != 1.0:
        uncond_denoised = real_model.apply_model(
            latents,
            sigma,
            c_crossattn=negative_conditioning_data["prompt_embeds"],
            control=None,
            transformer_options={},
            y=negative_conditioning_data["pooled_prompt_embeds"],
        )
        guided_denoised = uncond_denoised + (cond_denoised - uncond_denoised) * float(cfg_scale)
    else:
        guided_denoised = cond_denoised

    sigma_view = sigma.view(sigma.shape[:1] + (1,) * (latents.ndim - 1)).to(device=latents.device, dtype=torch.float32)
    sigma_view = torch.clamp(sigma_view, min=1e-6)
    velocity = (latents.to(torch.float32) - guided_denoised.to(torch.float32)) / sigma_view
    return velocity


def _run_sd3_stage_denoise_loop(
    real_model,
    conditioning_data,
    latents,
    timestep_fractions,
    negative_conditioning_data=None,
    cfg_scale=1.0,
    structure_mask=None,
    coarse_block_size=None,
    selected_block_size=None,
):

    last_noise_pred = None
    last_next_sigma = None

    for i in range(len(timestep_fractions) - 1):
        sigma = timestep_fractions[i].expand(latents.shape[0]).to(device=latents.device, dtype=torch.float32)
        next_sigma = timestep_fractions[i + 1].to(device=latents.device, dtype=torch.float32)

        noise_pred = _predict_sd3_velocity(
            real_model,
            conditioning_data,
            latents.to(torch.float32),
            sigma,
            negative_conditioning_data=negative_conditioning_data,
            cfg_scale=cfg_scale,
        )
        delta = next_sigma - sigma[0]
        latents = latents.to(torch.float32) + noise_pred.to(torch.float32) * delta.to(torch.float32)

        if structure_mask is not None and coarse_block_size is not None:
            latents = ralu_engine.enforce_masked_block_structure(
                latents,
                structure_mask,
                coarse_block_size=coarse_block_size,
                selected_block_size=selected_block_size,
            )

        latents = latents.to(dtype=conditioning_data["prompt_embeds"].dtype)
        last_noise_pred = noise_pred
        last_next_sigma = next_sigma

    return latents, last_noise_pred, last_next_sigma


def run_sd3_ralu_sampler(
    model,
    conditioning,
    negative_conditioning,
    latent,
    noise_state,
    steps,
    use_ralu_default,
    level,
    up_ratio,
    n_json="",
    e_json="",
    vae=None,
    debug_save_intermediates=False,
    cfg_scale=1.0,
):
    latent_samples = latent["samples"]
    batch_size, _, latent_height, latent_width = latent_samples.shape

    n_values = ralu_engine.parse_json_array(n_json, int)
    e_values = ralu_engine.parse_json_array(e_json, float)

    converted_conds, real_model, loaded_models = _prepare_sampling(
        model,
        conditioning,
        latent_samples.shape,
        negative_conditioning=negative_conditioning,
    )

    try:
        model.pre_run()

        device = model.load_device
        dtype = real_model.get_dtype_inference()
        scheduler_shift = getattr(real_model.model_sampling, "shift", 3.0)
        params = ralu_engine.compute_ralu_params(
            use_ralu_default=use_ralu_default,
            level=level,
            n_values=n_values,
            e_values=e_values,
            up_ratio=up_ratio,
            scheduler_shift=scheduler_shift,
            total_steps=steps,
        )
        stage_schedules = [ralu_engine.build_stage_schedule(params, idx, device=device) for idx in range(3)]
        conditioning_data = _extract_common_conditioning(conditioning, batch_size, device, dtype)
        negative_conditioning_data = None
        if negative_conditioning is not None:
            negative_conditioning_data = _extract_common_conditioning(negative_conditioning, batch_size, device, dtype)

        noise = noise_state.generate_noise(latent).to(device=device, dtype=dtype)
        latent_image = latent_samples.to(device=device, dtype=dtype)
        if torch.count_nonzero(latent_image) > 0:
            latent_image = real_model.process_latent_in(latent_image)

        initial_sigma = stage_schedules[0]["timestep_fractions"][0].to(device=device, dtype=dtype)
        initial_latents = initial_sigma.view(1, 1, 1, 1) * noise + (1.0 - initial_sigma.view(1, 1, 1, 1)) * latent_image
        stage1_latents = ralu_engine.downsample_stage1_latents(initial_latents)
        latent_shapes = [list(stage1_latents.shape)]

        stage1_latents, last_noise_pred, last_next_sigma = _run_sd3_stage_denoise_loop(
            real_model,
            conditioning_data,
            stage1_latents,
            stage_schedules[0]["timestep_fractions"],
            negative_conditioning_data=negative_conditioning_data,
            cfg_scale=cfg_scale,
        )
        latent_shapes.append(list(stage1_latents.shape))

        latents_x0 = stage1_latents.to(torch.float32) - last_noise_pred.to(torch.float32) * float(last_next_sigma)
        indices_1x, indices_2x, stage2_debug = ralu_engine.select_stage2_indices(
            latents_x0,
            up_ratio=params["up_ratio"],
            vae=vae,
            real_model=real_model,
            debug_save_intermediates=debug_save_intermediates,
        )

        coarse_h = stage1_latents.shape[-2] // 2
        coarse_w = stage1_latents.shape[-1] // 2
        selected_mask = ralu_engine.indices_to_grid(indices_2x, coarse_h, coarse_w, device=stage1_latents.device)

        stage2_latents = ralu_engine.compose_sd3_stage2_latents(stage1_latents, selected_mask)
        stage2_noise, stage3_noise = ralu_engine.generate_sd3_stage_noises(
            stage2_latents.shape,
            selected_mask,
            dtype=dtype,
            device=device,
            seed=getattr(noise_state, "seed", 0),
        )
        stage2_latents = ralu_engine.apply_stage_noise(stage2_latents, stage2_noise, params["alphas"][0], params["betas"][0])
        latent_shapes.append(list(stage2_latents.shape))

        stage2_latents, _, _ = _run_sd3_stage_denoise_loop(
            real_model,
            conditioning_data,
            stage2_latents,
            stage_schedules[1]["timestep_fractions"],
            negative_conditioning_data=negative_conditioning_data,
            cfg_scale=cfg_scale,
        )

        stage3_latents = ralu_engine.apply_stage_noise(stage2_latents, stage3_noise, params["alphas"][1], params["betas"][1])
        latent_shapes.append(list(stage3_latents.shape))
        stage3_latents, _, _ = _run_sd3_stage_denoise_loop(
            real_model,
            conditioning_data,
            stage3_latents,
            stage_schedules[2]["timestep_fractions"],
            negative_conditioning_data=negative_conditioning_data,
            cfg_scale=cfg_scale,
        )

        final_latent = real_model.process_latent_out(stage3_latents.to(torch.float32)).to(latent_samples.dtype)
        out = latent.copy()
        out["samples"] = final_latent.to(device=comfy.model_management.intermediate_device())

        debug_payload = {
            "adapter_mode": "spatial_mixed",
            "stage_count": 3,
            "latent_shapes": latent_shapes + [list(final_latent.shape)],
            "selected_indices": indices_2x.detach().cpu().tolist(),
            "selected_count": int(indices_2x.shape[0]),
            "conditioning_count": conditioning_data["conditioning_count"],
            "has_negative_conditioning": negative_conditioning_data is not None,
            "cfg_scale": float(cfg_scale),
            "structure_enforcement": "disabled",
            "stage2_unselected_block_size": 4,
            "stage2_selected_block_size": 2,
            "requested_steps": int(steps),
            "effective_total_steps": int(sum(params["N"])),
            "use_ralu_default": bool(use_ralu_default),
            "level": int(level),
            "steps_locked_by_default": bool(use_ralu_default),
            "resolved_up_ratio": params["up_ratio"],
            "stage_steps": params["N"],
            "final_latent_mean": float(final_latent.float().mean().item()),
            "final_latent_std": float(final_latent.float().std().item()),
            "final_latent_min": float(final_latent.float().min().item()),
            "final_latent_max": float(final_latent.float().max().item()),
        }
        debug_payload.update(stage2_debug)
        return out, debug_payload
    finally:
        model.cleanup()
        comfy.sampler_helpers.cleanup_models(converted_conds, loaded_models)


def run_family_ralu_sampler(
    family,
    model,
    conditioning,
    negative_conditioning,
    latent,
    noise_state,
    steps,
    use_ralu_default,
    level,
    up_ratio,
    n_json="",
    e_json="",
    vae=None,
    debug_save_intermediates=False,
    cfg_scale=1.0,
):
    if family == "flux":
        return run_flux_ralu_sampler(
            model=model,
            conditioning=conditioning,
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
        )
    if family == "sd3":
        return run_sd3_ralu_sampler(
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

    raise ValueError(
        f"RALU currently supports only {', '.join(ralu_engine.SUPPORTED_RALU_FAMILIES)} families. "
        f"Received family='{family}'."
    )
