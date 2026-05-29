import json
import math
import os
import tempfile

import comfy.model_management
import comfy.sampler_helpers
import comfy.utils
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _pdf_shift(t, h):
    return h / ((1 + (h - 1) * t) ** 2)


def _cdf_shift(t, h):
    return (h * t) / (1 + (h - 1) * t)


def _pdf_trunc_shift(t, h, s, e):
    z = _cdf_shift(e, h) - _cdf_shift(s, h)
    return np.where((t >= s) & (t <= e), _pdf_shift(t, h) / z, 0)


def _p_target(t, h_ori, e_values, z_value):
    s_values = [0.0]
    for i in range(len(e_values) - 1):
        s_values.append(e_values[i] / (z_value * (1 - e_values[i]) + e_values[i]))

    return (
        _pdf_shift(t, h_ori)
        + (e_values[0] - s_values[1]) * _pdf_trunc_shift(t, h_ori, s_values[1], e_values[0])
        + (e_values[1] - s_values[2]) * _pdf_trunc_shift(t, h_ori, s_values[2], e_values[1])
    ) / (1 + (e_values[0] - s_values[1]) + (e_values[1] - s_values[2]))


def _p_schedule(t, n_values, h_values, e_values, z_value):
    s_values = [0.0]
    for i in range(len(n_values) - 1):
        s_values.append(e_values[i] / (z_value * (1 - e_values[i]) + e_values[i]))
    return (
        n_values[0] * _pdf_trunc_shift(t, h_values[0], s_values[0], e_values[0])
        + n_values[1] * _pdf_trunc_shift(t, h_values[1], s_values[1], e_values[1])
        + n_values[2] * _pdf_trunc_shift(t, h_values[2], s_values[2], e_values[2])
    ) / sum(n_values)


def _js_objective(params, n_values, e_values, h_ori, grid):
    from scipy.spatial.distance import jensenshannon

    h_values = params[:3]
    z_value = params[3]

    p_vals = _p_target(grid, h_ori, e_values, z_value)
    q_vals = _p_schedule(grid, n_values, h_values, e_values, z_value)

    epsilon = 1e-10
    p_vals = np.clip(p_vals, epsilon, None)
    q_vals = np.clip(q_vals, epsilon, None)
    p_vals /= p_vals.sum()
    q_vals /= q_vals.sum()
    return jensenshannon(p_vals, q_vals)


def _nt_dm(n_values, e_values, h_ori):
    from scipy.optimize import minimize

    grid = np.linspace(0, 1, 1000)
    initial_guess = [3.0, 3.0, 3.0, 2.0]
    bounds = [(0.5, 10.0), (0.5, 10.0), (0.5, 10.0), (2.0, 100.0)]
    result = minimize(_js_objective, initial_guess, args=(n_values, e_values, h_ori, grid), bounds=bounds)
    return [float(x) for x in result.x[:3]], float(result.x[3])


def _rescale_steps(base_steps, target_steps):
    if target_steps <= 0 or sum(base_steps) == target_steps:
        return list(base_steps)

    scaled = [max(1, int(round(target_steps * step / sum(base_steps)))) for step in base_steps]
    diff = target_steps - sum(scaled)
    order = sorted(range(len(base_steps)), key=lambda idx: base_steps[idx], reverse=True)
    cursor = 0
    while diff != 0:
        idx = order[cursor % len(order)]
        if diff > 0:
            scaled[idx] += 1
            diff -= 1
        elif scaled[idx] > 1:
            scaled[idx] -= 1
            diff += 1
        cursor += 1
        if cursor > 1000:
            break
    return scaled


def _parse_json_array(raw_value, expected_type):
    if not raw_value:
        return None
    parsed = json.loads(raw_value)
    if not isinstance(parsed, list):
        raise ValueError("Expected a JSON array string.")
    if expected_type is int:
        return [int(x) for x in parsed]
    return [float(x) for x in parsed]


def compute_ralu_params(use_ralu_default, level, n_values, e_values, up_ratio, scheduler_shift, total_steps):
    if use_ralu_default:
        if level == 4:
            n_values = [5, 6, 7]
            e_values = [0.3, 0.45, 1.0]
            shift = [5.019, 2.589, 2.226]
            z_value = 6.317
            resolved_up_ratio = 0.3
        elif level == 7:
            n_values = [2, 3, 5]
            e_values = [0.2, 0.3, 1.0]
            shift = [8.141, 2.856, 2.193]
            z_value = 6.261
            resolved_up_ratio = 0.1
        else:
            raise ValueError("Invalid level. Only level=4 or level=7 is supported.")
        n_values = _rescale_steps(n_values, total_steps)
    else:
        if n_values is None or e_values is None:
            raise ValueError("N_json and e_json must be provided when use_ralu_default is false.")
        if len(n_values) != 3 or len(e_values) != 3:
            raise ValueError("RALU currently expects exactly 3 stages.")
        shift, z_value = _nt_dm(n_values, e_values, scheduler_shift)
        resolved_up_ratio = float(up_ratio)

    s_values = [0.0]
    alphas = []
    betas = []
    for i in range(len(n_values) - 1):
        s_values.append(e_values[i] / (z_value * (1 - e_values[i]) + e_values[i]))
        alphas.append(1 - s_values[i + 1])
        betas.append(1 / (z_value * (1 - e_values[i]) + e_values[i]))

    return {
        "N": [int(x) for x in n_values],
        "shift": [float(x) for x in shift],
        "e": [float(x) for x in e_values],
        "Z": float(z_value),
        "up_ratio": float(resolved_up_ratio),
        "s": [float(x) for x in s_values],
        "alphas": [float(x) for x in alphas],
        "betas": [float(x) for x in betas],
    }


def _sample_segment(num_items, block_size, gamma, batch_size, latent_dim, device, dtype, seed_offset):
    if num_items <= 0:
        return torch.zeros((batch_size, 0, latent_dim), device=device, dtype=dtype)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed_offset))

    if block_size <= 1 or abs(gamma) < 1e-12:
        sample = torch.randn((batch_size, num_items, latent_dim), generator=generator, device="cpu", dtype=dtype)
        return sample.to(device)

    sigma_block = torch.eye(block_size, dtype=torch.float32) + gamma * torch.ones((block_size, block_size), dtype=torch.float32)
    chol = torch.linalg.cholesky(sigma_block)

    num_blocks = num_items // block_size
    remainder = num_items % block_size
    chunks = []

    if num_blocks > 0:
        eps = torch.randn((batch_size, latent_dim, num_blocks, block_size), generator=generator, device="cpu", dtype=dtype)
        block_samples = torch.matmul(eps, chol.T.to(dtype=dtype)).permute(0, 2, 3, 1).reshape(batch_size, num_blocks * block_size, latent_dim)
        chunks.append(block_samples.to(device))

    if remainder > 0:
        rem = torch.randn((batch_size, remainder, latent_dim), generator=generator, device="cpu", dtype=dtype)
        chunks.append(rem.to(device))

    return torch.cat(chunks, dim=1) if chunks else torch.zeros((batch_size, 0, latent_dim), device=device, dtype=dtype)


def generate_correlated_noise(device, height, width, up_ratio, z_value, batch_size=1, latent_dim=64, dtype=torch.float32, seed=0):
    f0 = 2
    total_tokens = (height // 16) * (width // 16)
    stage1_tokens = total_tokens // (f0**2)
    topk = int(stage1_tokens * up_ratio)

    stage2_unselected = stage1_tokens - topk
    stage2_selected = 4 * topk
    stage3_unselected = 4 * (stage1_tokens - topk)
    stage3_selected = total_tokens - stage3_unselected
    gamma = -1 / (z_value**2) + 1e-6

    stage2_noise = torch.cat(
        [
            _sample_segment(stage2_unselected, 1, 0.0, batch_size, latent_dim, device, dtype, seed + 101),
            _sample_segment(stage2_selected, 4, gamma, batch_size, latent_dim, device, dtype, seed + 102),
        ],
        dim=1,
    )
    stage3_noise = torch.cat(
        [
            _sample_segment(stage3_unselected, 4, gamma, batch_size, latent_dim, device, dtype, seed + 201),
            _sample_segment(stage3_selected, 1, 0.0, batch_size, latent_dim, device, dtype, seed + 202),
        ],
        dim=1,
    )

    return [stage2_noise, stage3_noise]


def _generate_gaussian_stage_noise(device, stage2_shape, stage3_shape, dtype, seed):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + 301)
    stage2 = torch.randn(stage2_shape, generator=generator, device="cpu", dtype=dtype).to(device)
    stage3 = torch.randn(stage3_shape, generator=generator, device="cpu", dtype=dtype).to(device)
    return [stage2, stage3]


def build_stage_schedule(params, stage_idx, device=None):
    s_value = params["s"][stage_idx]
    e_value = params["e"][stage_idx]
    shift = params["shift"][stage_idx]
    stage_steps = params["N"][stage_idx]

    start_value = 1 - s_value
    end_value = 1 - e_value
    start_sigma = float(start_value / (shift - (shift - 1) * start_value))
    end_sigma = float(end_value / (shift - (shift - 1) * end_value))

    sigmas = torch.linspace(start_sigma, end_sigma, stage_steps + 1, device=device, dtype=torch.float32)
    timestep_fractions = shift * sigmas / (1 + (shift - 1) * sigmas)
    timesteps = timestep_fractions * 1000.0
    return {
        "sigmas": sigmas,
        "timestep_fractions": timestep_fractions,
        "timesteps": timesteps,
        "steps": stage_steps,
    }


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


def downsample_stage1_latents(latents_4d):
    return F.interpolate(latents_4d, size=(latents_4d.shape[-2] // 2, latents_4d.shape[-1] // 2), mode="nearest")


def _stage2_scores_from_tweedie(latents_x0):
    energy = latents_x0.square().mean(dim=1)
    grad_y = torch.zeros_like(energy)
    grad_x = torch.zeros_like(energy)
    grad_y[:, 1:, :] = (energy[:, 1:, :] - energy[:, :-1, :]).abs()
    grad_x[:, :, 1:] = (energy[:, :, 1:] - energy[:, :, :-1]).abs()
    score_map = energy + 0.5 * (grad_y + grad_x)

    patch_scores = (
        score_map.reshape(score_map.shape[0], score_map.shape[1] // 2, 2, score_map.shape[2] // 2, 2)
        .permute(0, 1, 3, 2, 4)
        .reshape(score_map.shape[0], -1, 4)
        .mean(dim=-1)
    )
    return patch_scores.mean(dim=0)


def _save_stage2_debug_images(decoded_images, canny_maps):
    output_dir = tempfile.mkdtemp(prefix="comfyui_ralu_stage2_", dir="/tmp")
    for batch_idx, decoded in enumerate(decoded_images):
        rgb_uint8 = np.clip(decoded, 0.0, 1.0)
        rgb_uint8 = (rgb_uint8 * 255.0).round().astype(np.uint8)
        cv2.imwrite(
            os.path.join(output_dir, f"stage2_x0_decode_b{batch_idx}.png"),
            cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR),
        )
        cv2.imwrite(
            os.path.join(output_dir, f"stage2_canny_b{batch_idx}.png"),
            canny_maps[batch_idx],
        )
    return output_dir


def _stage2_scores_from_vae_canny(latents_x0_4d, vae, debug_save_intermediates):
    decoded = vae.decode(latents_x0_4d.to(torch.float32))
    decoded = decoded.to(torch.float32)

    patch_scores = []
    decoded_images = []
    canny_maps = []

    for batch_idx in range(decoded.shape[0]):
        decoded_np = decoded[batch_idx].detach().cpu().numpy()
        gray_x0 = 0.299 * decoded_np[:, :, 0] + 0.587 * decoded_np[:, :, 1] + 0.114 * decoded_np[:, :, 2]
        gray_x0 = (np.clip(gray_x0, 0.0, 1.0) * 255.0).astype(np.uint8)
        canny_edge_map = cv2.Canny(gray_x0, threshold1=100, threshold2=200)

        edge_tensor = torch.from_numpy(canny_edge_map).to(dtype=torch.float32)
        edge_scores = (
            edge_tensor.view(edge_tensor.shape[0] // 16, 16, edge_tensor.shape[1] // 16, 16)
            .permute(0, 2, 1, 3)
            .reshape(edge_tensor.shape[0] // 16, edge_tensor.shape[1] // 16, -1)
            .sum(dim=-1)
            .flatten()
        )
        patch_scores.append(edge_scores)
        decoded_images.append(decoded_np)
        canny_maps.append(canny_edge_map)

    scores = torch.stack(patch_scores, dim=0).mean(dim=0)
    scores = scores.to(device=latents_x0_4d.device, dtype=torch.float32)
    scores = scores + torch.linspace(0.0, 1e-6, scores.shape[0], device=scores.device, dtype=scores.dtype)

    debug_payload = {
        "stage2_selection_mode": "vae_canny",
        "canny_patch_score_mean": float(scores.mean().item()),
        "canny_patch_score_max": float(scores.max().item()),
        "canny_threshold1": 100,
        "canny_threshold2": 200,
    }
    if debug_save_intermediates:
        debug_payload["debug_output_dir"] = _save_stage2_debug_images(decoded_images, canny_maps)

    return scores, debug_payload


def select_and_expand_stage2_latents(
    latents,
    latent_ids,
    noise_pred,
    next_timestep,
    stage1_latent_height,
    stage1_latent_width,
    up_ratio,
    vae=None,
    debug_save_intermediates=False,
):
    latents_x0 = latents.to(torch.float32) - noise_pred.to(torch.float32) * float(next_timestep) * 1e-3
    latents_x0_4d = _unpack_flux_tokens(latents_x0, stage1_latent_height, stage1_latent_width)

    if vae is not None:
        try:
            scores, stage2_debug = _stage2_scores_from_vae_canny(latents_x0_4d, vae, debug_save_intermediates)
        except Exception as exc:
            scores = _stage2_scores_from_tweedie(latents_x0_4d)
            scores = scores + torch.linspace(0.0, 1e-6, scores.shape[0], device=scores.device, dtype=scores.dtype)
            stage2_debug = {
                "stage2_selection_mode": "latent_fallback",
                "stage2_selection_warning": f"Fell back to latent-space scorer after VAE/Canny failure: {exc}",
                "canny_patch_score_mean": float(scores.mean().item()),
                "canny_patch_score_max": float(scores.max().item()),
                "canny_threshold1": 100,
                "canny_threshold2": 200,
            }
    else:
        scores = _stage2_scores_from_tweedie(latents_x0_4d)
        scores = scores + torch.linspace(0.0, 1e-6, scores.shape[0], device=scores.device, dtype=scores.dtype)
        stage2_debug = {
            "stage2_selection_mode": "latent_fallback",
            "stage2_selection_warning": "No VAE input was provided, so stage 2 used the latent-space fallback scorer.",
            "canny_patch_score_mean": float(scores.mean().item()),
            "canny_patch_score_max": float(scores.max().item()),
            "canny_threshold1": 100,
            "canny_threshold2": 200,
        }

    topk = int(latents.shape[1] * up_ratio)
    if topk <= 0:
        topk = 1
    topk = min(topk, latents.shape[1])

    top_values, top_indices = torch.topk(scores, topk, largest=True)
    top_indices, _ = torch.sort(top_indices)

    all_indices = torch.arange(latents.shape[1], device=latents.device)
    mask = torch.ones(latents.shape[1], dtype=torch.bool, device=latents.device)
    mask[top_indices] = False
    indices_1x = all_indices[mask]

    latents_1x = latents[:, indices_1x, :]
    latents_2x = latents[:, top_indices, :].repeat_interleave(4, dim=1)
    latent_ids_1x = latent_ids[indices_1x, :]
    latent_ids_2x = _upsample_latent_ids(latent_ids[top_indices, :], 0.5)

    new_latents = torch.cat([latents_1x, latents_2x], dim=1)
    new_ids = torch.cat([latent_ids_1x, latent_ids_2x], dim=0)
    stage2_debug["topk_threshold"] = float(top_values.min().item())
    return new_latents, new_ids, indices_1x, top_indices, stage2_debug


def upsample_stage3_latents(latents, latent_ids, indices_1x):
    coarse_count = len(indices_1x)
    latents_1x = latents[:, :coarse_count, :].repeat_interleave(4, dim=1)
    latents_2x = latents[:, coarse_count:, :]

    latent_ids_1x = _upsample_latent_ids(latent_ids[:coarse_count, :], 0.5)
    latent_ids_2x = latent_ids[coarse_count:, :]

    latents = torch.cat([latents_1x, latents_2x], dim=1)
    latent_ids = torch.cat([latent_ids_1x, latent_ids_2x], dim=0) * 2.0
    return _sort_latents_and_ids(latents, latent_ids)


def apply_stage_noise(latents, noise, alpha, beta):
    return beta * latents + alpha * noise.to(device=latents.device, dtype=latents.dtype)


def _extract_flux_conditioning(conditioning, batch_size, device, dtype, axes_dim, txt_ids_dims):
    if conditioning is None or len(conditioning) == 0:
        raise ValueError("Flux RALU requires a non-empty conditioning input.")

    prompt_embeds, conditioning_meta = conditioning[0]
    pooled_prompt_embeds = conditioning_meta.get("pooled_output", None)
    if pooled_prompt_embeds is None:
        raise ValueError("Flux conditioning is missing pooled_output.")

    prompt_embeds = comfy.utils.repeat_to_batch_size(prompt_embeds, batch_size).to(device=device, dtype=dtype)
    pooled_prompt_embeds = comfy.utils.repeat_to_batch_size(pooled_prompt_embeds, batch_size).to(device=device, dtype=dtype)

    txt_ids = torch.zeros((batch_size, prompt_embeds.shape[1], axes_dim), device=device, dtype=torch.float32)
    for dim_idx in txt_ids_dims:
        txt_ids[:, :, dim_idx] = torch.linspace(0, prompt_embeds.shape[1] - 1, steps=prompt_embeds.shape[1], device=device, dtype=torch.float32)

    guidance_value = conditioning_meta.get("guidance", 3.5)
    if guidance_value is None:
        guidance = None
    else:
        guidance = torch.full((batch_size,), float(guidance_value), device=device, dtype=dtype)

    return {
        "prompt_embeds": prompt_embeds,
        "pooled_prompt_embeds": pooled_prompt_embeds,
        "txt_ids": txt_ids,
        "guidance": guidance,
        "conditioning_count": len(conditioning),
    }


def run_flux_stage_denoise_loop(diffusion_model, flux_conditioning, latents, latent_ids, timesteps):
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
        last_next_timestep = next_timestep

    return latents, last_noise_pred, last_next_timestep


def finalize_flux_latent(tokens, latent_height, latent_width, model):
    latent = _unpack_flux_tokens(tokens, latent_height, latent_width)
    return model.process_latent_out(latent.to(torch.float32))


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

    n_values = _parse_json_array(n_json, int)
    e_values = _parse_json_array(e_json, float)

    converted_conds = {"positive": comfy.sampler_helpers.convert_cond(conditioning)}
    real_model, _, loaded_models = comfy.sampler_helpers.prepare_sampling(model, latent_samples.shape, converted_conds, model_options=model.model_options)

    try:
        model.pre_run()

        device = model.load_device
        dtype = real_model.get_dtype_inference()
        scheduler_shift = getattr(real_model.model_sampling, "shift", 1.15)
        params = compute_ralu_params(
            use_ralu_default=use_ralu_default,
            level=level,
            n_values=n_values,
            e_values=e_values,
            up_ratio=up_ratio,
            scheduler_shift=scheduler_shift,
            total_steps=steps,
        )

        stage_schedules = [build_stage_schedule(params, idx, device=device) for idx in range(3)]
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

        stage1_4d = downsample_stage1_latents(initial_4d)
        latents = _pack_flux_tokens(stage1_4d)
        latent_ids = _prepare_base_latent_ids(
            stage1_4d.shape[-2] // 2,
            stage1_4d.shape[-1] // 2,
            device=device,
            batch_size=1,
            axes_dim=len(real_model.diffusion_model.params.axes_dim),
        )[0]

        if getattr(noise_state, "noise_mode", "gaussian") == "correlated_ralu":
            stage_noises = generate_correlated_noise(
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
            stage_noises = _generate_gaussian_stage_noise(
                device=device,
                stage2_shape=(batch_size, stage2_tokens, latents.shape[-1]),
                stage3_shape=(batch_size, stage3_tokens, latents.shape[-1]),
                dtype=dtype,
                seed=getattr(noise_state, "seed", 0),
            )

        latent_shapes = [list(latents.shape)]
        selected_indices = []
        indices_1x = None

        latents, last_noise_pred, last_next_timestep = run_flux_stage_denoise_loop(
            real_model.diffusion_model, flux_conditioning, latents, latent_ids, stage_schedules[0]["timesteps"]
        )
        latent_shapes.append(list(latents.shape))

        latents, latent_ids, indices_1x, indices_2x, stage2_debug = select_and_expand_stage2_latents(
            latents,
            latent_ids,
            last_noise_pred,
            last_next_timestep,
            stage1_latent_height=stage1_4d.shape[-2],
            stage1_latent_width=stage1_4d.shape[-1],
            up_ratio=params["up_ratio"],
            vae=vae,
            debug_save_intermediates=debug_save_intermediates,
        )
        selected_indices = indices_2x.detach().cpu().tolist()

        latents = apply_stage_noise(latents, stage_noises[0], params["alphas"][0], params["betas"][0])

        latent_shapes.append(list(latents.shape))
        latents, _, _ = run_flux_stage_denoise_loop(
            real_model.diffusion_model, flux_conditioning, latents, latent_ids, stage_schedules[1]["timesteps"]
        )

        latents, latent_ids = upsample_stage3_latents(latents, latent_ids, indices_1x)
        latents = apply_stage_noise(latents, stage_noises[1], params["alphas"][1], params["betas"][1])

        latent_shapes.append(list(latents.shape))
        latents, _, _ = run_flux_stage_denoise_loop(
            real_model.diffusion_model, flux_conditioning, latents, latent_ids, stage_schedules[2]["timesteps"]
        )

        final_latent = finalize_flux_latent(latents, latent_height, latent_width, real_model).to(latent_samples.dtype)
        out = latent.copy()
        out["samples"] = final_latent.to(device=comfy.model_management.intermediate_device())

        debug_payload = {
            "stage_count": 3,
            "latent_shapes": latent_shapes + [list(final_latent.shape)],
            "selected_indices": selected_indices,
            "selected_count": len(selected_indices),
            "conditioning_count": flux_conditioning["conditioning_count"],
            "use_ralu_default": bool(use_ralu_default),
            "level": int(level),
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
