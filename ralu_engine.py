import json
import os
import tempfile

import cv2
import numpy as np
import torch
import torch.nn.functional as F

SUPPORTED_RALU_FAMILIES = ("flux", "sd3")


def pdf_shift(t, h):
    return h / ((1 + (h - 1) * t) ** 2)


def cdf_shift(t, h):
    return (h * t) / (1 + (h - 1) * t)


def pdf_trunc_shift(t, h, s, e):
    z = cdf_shift(e, h) - cdf_shift(s, h)
    return np.where((t >= s) & (t <= e), pdf_shift(t, h) / z, 0)


def p_target(t, h_ori, e_values, z_value):
    s_values = [0.0]
    for i in range(len(e_values) - 1):
        s_values.append(e_values[i] / (z_value * (1 - e_values[i]) + e_values[i]))

    return (
        pdf_shift(t, h_ori)
        + (e_values[0] - s_values[1]) * pdf_trunc_shift(t, h_ori, s_values[1], e_values[0])
        + (e_values[1] - s_values[2]) * pdf_trunc_shift(t, h_ori, s_values[2], e_values[1])
    ) / (1 + (e_values[0] - s_values[1]) + (e_values[1] - s_values[2]))


def p_schedule(t, n_values, h_values, e_values, z_value):
    s_values = [0.0]
    for i in range(len(n_values) - 1):
        s_values.append(e_values[i] / (z_value * (1 - e_values[i]) + e_values[i]))
    return (
        n_values[0] * pdf_trunc_shift(t, h_values[0], s_values[0], e_values[0])
        + n_values[1] * pdf_trunc_shift(t, h_values[1], s_values[1], e_values[1])
        + n_values[2] * pdf_trunc_shift(t, h_values[2], s_values[2], e_values[2])
    ) / sum(n_values)


def js_objective(params, n_values, e_values, h_ori, grid):
    from scipy.spatial.distance import jensenshannon

    h_values = params[:3]
    z_value = params[3]

    p_vals = p_target(grid, h_ori, e_values, z_value)
    q_vals = p_schedule(grid, n_values, h_values, e_values, z_value)

    epsilon = 1e-10
    p_vals = np.clip(p_vals, epsilon, None)
    q_vals = np.clip(q_vals, epsilon, None)
    p_vals /= p_vals.sum()
    q_vals /= q_vals.sum()
    return jensenshannon(p_vals, q_vals)


def nt_dm(n_values, e_values, h_ori):
    from scipy.optimize import minimize

    grid = np.linspace(0, 1, 1000)
    initial_guess = [3.0, 3.0, 3.0, 2.0]
    bounds = [(0.5, 10.0), (0.5, 10.0), (0.5, 10.0), (2.0, 100.0)]
    result = minimize(js_objective, initial_guess, args=(n_values, e_values, h_ori, grid), bounds=bounds)
    return [float(x) for x in result.x[:3]], float(result.x[3])


def rescale_steps(base_steps, target_steps):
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


def parse_json_array(raw_value, expected_type):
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
    else:
        if n_values is None or e_values is None:
            raise ValueError("N_json and e_json must be provided when use_ralu_default is false.")
        if len(n_values) != 3 or len(e_values) != 3:
            raise ValueError("RALU currently expects exactly 3 stages.")
        shift, z_value = nt_dm(n_values, e_values, scheduler_shift)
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


# ---------------------------------------------------------------------------
# 2-stage NT-DM support (SD3 LowRes→HighRes, aligned with Flux RALU)
# ---------------------------------------------------------------------------

# Pre-computed defaults using Flux RALU level=4 Z=6.317, e1=0.35, N=[10,20]
SD3_2STAGE_DEFAULT_N = [10, 20]
SD3_2STAGE_DEFAULT_E1 = 0.35
SD3_2STAGE_DEFAULT_SHIFT = [5.8741, 3.1334]
SD3_2STAGE_DEFAULT_Z = 6.317  # Same as Flux RALU level=4


def _p_target_2stage(t, h_ori, e1, z_value):
    s1 = e1 / (z_value * (1 - e1) + e1)
    return (
        pdf_shift(t, h_ori)
        + (e1 - s1) * pdf_trunc_shift(t, h_ori, s1, e1)
    ) / (1 + (e1 - s1))


def _p_schedule_2stage(t, n_values, h_values, e1, z_value):
    s1 = e1 / (z_value * (1 - e1) + e1)
    return (
        n_values[0] * pdf_trunc_shift(t, h_values[0], 0.0, e1)
        + n_values[1] * pdf_trunc_shift(t, h_values[1], s1, 1.0)
    ) / sum(n_values)


def _js_objective_2stage(params, n_values, e1, h_ori, z_fixed, grid):
    from scipy.spatial.distance import jensenshannon

    h_values = params[:2]
    p_vals = _p_target_2stage(grid, h_ori, e1, z_fixed)
    q_vals = _p_schedule_2stage(grid, n_values, h_values, e1, z_fixed)
    epsilon = 1e-10
    p_vals = np.clip(p_vals, epsilon, None)
    q_vals = np.clip(q_vals, epsilon, None)
    p_vals /= p_vals.sum()
    q_vals /= q_vals.sum()
    return jensenshannon(p_vals, q_vals)


def nt_dm_2stage(n_values, e1, h_ori, z_fixed=SD3_2STAGE_DEFAULT_Z):
    """2-stage NT-DM shift optimization with Z fixed (from Flux RALU)."""
    from scipy.optimize import minimize as scipy_minimize

    grid = np.linspace(0, 1, 1000)
    initial_guess = [5.0, 2.5]
    bounds = [(0.5, 10.0), (0.5, 10.0)]
    result = scipy_minimize(
        _js_objective_2stage,
        initial_guess,
        args=(n_values, e1, h_ori, z_fixed, grid),
        bounds=bounds,
    )
    return [float(x) for x in result.x[:2]]


def compute_ralu_2stage_params(
    use_ralu_default,
    n_values,
    e1,
    scheduler_shift=3.0,
    total_steps=30,
    z_override=None,
):
    """Compute 2-stage RALU params aligned with Flux RALU approach.

    Output format is compatible with ``build_stage_schedule(params, stage_idx)``.
    """
    if use_ralu_default:
        n_values = list(SD3_2STAGE_DEFAULT_N)
        e1 = SD3_2STAGE_DEFAULT_E1
        shift = list(SD3_2STAGE_DEFAULT_SHIFT)
        z_value = SD3_2STAGE_DEFAULT_Z
    else:
        if n_values is None or len(n_values) != 2:
            raise ValueError("2-stage RALU requires exactly 2 N values.")
        z_value = z_override if z_override is not None else SD3_2STAGE_DEFAULT_Z
        shift = nt_dm_2stage(n_values, e1, scheduler_shift, z_fixed=z_value)

    if total_steps > 0 and sum(n_values) != total_steps:
        n_values = rescale_steps(n_values, total_steps)

    denom = z_value * (1.0 - e1) + e1
    s_next = e1 / denom
    alpha = z_value * (1.0 - e1) / denom
    beta = 1.0 / denom

    return {
        "N": [int(x) for x in n_values],
        "shift": [float(x) for x in shift],
        "e": [float(e1), 1.0],
        "Z": float(z_value),
        "s": [0.0, float(s_next)],
        "alpha": float(alpha),
        "beta": float(beta),
    }


def sample_cholesky_spatial_noise(shape, seed, z_value, block_factor, device, dtype):
    """Generate Cholesky-correlated spatial noise for 2D block upsampling.

    Aligned with Flux RALU's ``sample_segment`` Cholesky approach, adapted
    for SD3's 4D spatial latent domain.  Each ``block_factor x block_factor``
    spatial block shares a weak negative correlation determined by ``z_value``.
    """
    batch, channels, height, width = shape
    bs = block_factor * block_factor  # block size (4 for 2x upscale)
    gamma = -1.0 / (z_value ** 2) + 1e-6

    # Build block correlation matrix Σ = I + γ·11ᵀ and Cholesky decompose
    sigma_block = (
        torch.eye(bs, dtype=torch.float64)
        + gamma * torch.ones((bs, bs), dtype=torch.float64)
    )
    chol = torch.linalg.cholesky(sigma_block).to(dtype=dtype)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + 7001)

    blocks_h = height // block_factor
    blocks_w = width // block_factor
    num_blocks = blocks_h * blocks_w

    # Independent noise per block: (B, C, num_blocks, bs)
    eps = torch.randn(
        (batch, channels, num_blocks, bs),
        generator=generator,
        device="cpu",
        dtype=dtype,
    )

    # Apply Cholesky correlation: correlated = eps @ cholᵀ
    correlated = torch.matmul(eps, chol.T.to(dtype=dtype))

    # Reshape to spatial: (B, C, blocks_h, blocks_w, bf, bf) → (B, C, H, W)
    noise = (
        correlated.view(batch, channels, blocks_h, blocks_w, block_factor, block_factor)
        .permute(0, 1, 2, 4, 3, 5)
        .reshape(batch, channels, height, width)
    )
    return noise.to(device=device)


def sample_segment(num_items, block_size, gamma, batch_size, latent_dim, device, dtype, seed_offset):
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


def generate_correlated_token_noise(device, height, width, up_ratio, z_value, batch_size=1, latent_dim=64, dtype=torch.float32, seed=0):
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
            sample_segment(stage2_unselected, 1, 0.0, batch_size, latent_dim, device, dtype, seed + 101),
            sample_segment(stage2_selected, 4, gamma, batch_size, latent_dim, device, dtype, seed + 102),
        ],
        dim=1,
    )
    stage3_noise = torch.cat(
        [
            sample_segment(stage3_unselected, 4, gamma, batch_size, latent_dim, device, dtype, seed + 201),
            sample_segment(stage3_selected, 1, 0.0, batch_size, latent_dim, device, dtype, seed + 202),
        ],
        dim=1,
    )

    return [stage2_noise, stage3_noise]


def generate_gaussian_token_noise(device, stage2_shape, stage3_shape, dtype, seed):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + 301)
    stage2 = torch.randn(stage2_shape, generator=generator, device="cpu", dtype=dtype).to(device)
    stage3 = torch.randn(stage3_shape, generator=generator, device="cpu", dtype=dtype).to(device)
    return [stage2, stage3]


def downsample_stage1_latents(latents_4d):
    return F.interpolate(latents_4d, size=(latents_4d.shape[-2] // 2, latents_4d.shape[-1] // 2), mode="nearest")


def upsample_latents_nearest(latents_4d, scale_factor):
    return F.interpolate(latents_4d, scale_factor=scale_factor, mode="nearest")


def compose_sd3_stage2_latents(stage1_latents, selected_mask):
    selected_mask_4 = expand_mask(selected_mask.to(device=stage1_latents.device), 4).unsqueeze(0).unsqueeze(0)

    unselected_latents = F.avg_pool2d(stage1_latents.to(torch.float32), kernel_size=2, stride=2)
    unselected_latents = unselected_latents.repeat_interleave(4, dim=-2).repeat_interleave(4, dim=-1).to(stage1_latents.dtype)

    selected_latents = upsample_latents_nearest(stage1_latents, 2)
    return torch.where(selected_mask_4, selected_latents, unselected_latents)


def apply_stage_noise(latents, noise, alpha, beta):
    return beta * latents + alpha * noise.to(device=latents.device, dtype=latents.dtype)


def prepare_preview_latents(latents_x0_4d, real_model):
    if real_model is None:
        return latents_x0_4d.to(torch.float32)
    return real_model.process_latent_out(latents_x0_4d.to(torch.float32))


def stage2_scores_from_tweedie(latents_x0):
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


def save_stage2_debug_images(decoded_images, canny_maps):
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


def stage2_scores_from_vae_canny(latents_x0_4d, vae, real_model, debug_save_intermediates):
    decoded = vae.decode(prepare_preview_latents(latents_x0_4d, real_model))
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
        "selection_mode": "vae_canny",
        "canny_patch_score_mean": float(scores.mean().item()),
        "canny_patch_score_max": float(scores.max().item()),
        "canny_threshold1": 100,
        "canny_threshold2": 200,
    }
    if debug_save_intermediates:
        debug_payload["debug_output_dir"] = save_stage2_debug_images(decoded_images, canny_maps)

    return scores, debug_payload


def select_stage2_indices(latents_x0_4d, up_ratio, vae=None, real_model=None, debug_save_intermediates=False):
    if vae is not None:
        try:
            scores, stage2_debug = stage2_scores_from_vae_canny(latents_x0_4d, vae, real_model, debug_save_intermediates)
        except Exception as exc:
            scores = stage2_scores_from_tweedie(latents_x0_4d)
            scores = scores + torch.linspace(0.0, 1e-6, scores.shape[0], device=scores.device, dtype=scores.dtype)
            stage2_debug = {
                "selection_mode": "latent_fallback",
                "selection_warning": f"Fell back to latent-space scorer after VAE/Canny failure: {exc}",
                "canny_patch_score_mean": float(scores.mean().item()),
                "canny_patch_score_max": float(scores.max().item()),
                "canny_threshold1": 100,
                "canny_threshold2": 200,
            }
    else:
        scores = stage2_scores_from_tweedie(latents_x0_4d)
        scores = scores + torch.linspace(0.0, 1e-6, scores.shape[0], device=scores.device, dtype=scores.dtype)
        stage2_debug = {
            "selection_mode": "latent_fallback",
            "selection_warning": "No VAE input was provided, so stage 2 used the latent-space fallback scorer.",
            "canny_patch_score_mean": float(scores.mean().item()),
            "canny_patch_score_max": float(scores.max().item()),
            "canny_threshold1": 100,
            "canny_threshold2": 200,
        }

    topk = int(scores.shape[0] * up_ratio)
    if topk <= 0:
        topk = 1
    topk = min(topk, scores.shape[0])

    top_values, top_indices = torch.topk(scores, topk, largest=True)
    top_indices, _ = torch.sort(top_indices)

    all_indices = torch.arange(scores.shape[0], device=scores.device)
    mask = torch.ones(scores.shape[0], dtype=torch.bool, device=scores.device)
    mask[top_indices] = False
    indices_1x = all_indices[mask]

    stage2_debug["topk_threshold"] = float(top_values.min().item())
    stage2_debug["score_count"] = int(scores.shape[0])
    return indices_1x, top_indices, stage2_debug


def indices_to_grid(indices, grid_height, grid_width, device):
    grid = torch.zeros((grid_height * grid_width,), dtype=torch.bool, device=device)
    if len(indices) > 0:
        grid[indices] = True
    return grid.view(grid_height, grid_width)


def expand_mask(mask, block_size):
    return mask.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)


def repeat_blocks(latents, block_size):
    pooled = F.avg_pool2d(latents.to(torch.float32), kernel_size=block_size, stride=block_size)
    return pooled.repeat_interleave(block_size, dim=-2).repeat_interleave(block_size, dim=-1).to(latents.dtype)


def enforce_masked_block_structure(latents, selected_mask, coarse_block_size, selected_block_size=None):
    device = latents.device
    coarse_selected = expand_mask(selected_mask.to(device=device), coarse_block_size)
    coarse_repeated = repeat_blocks(latents, coarse_block_size)
    latents = torch.where(coarse_selected.unsqueeze(0).unsqueeze(0), latents, coarse_repeated)

    if selected_block_size is not None and selected_block_size > 1:
        selected_repeated = repeat_blocks(latents, selected_block_size)
        latents = torch.where(coarse_selected.unsqueeze(0).unsqueeze(0), selected_repeated, latents)

    return latents


def generate_sd3_stage_noises(final_latent_shape, selected_mask, dtype, device, seed):
    batch, channels, height, width = final_latent_shape
    coarse_h = selected_mask.shape[0]
    coarse_w = selected_mask.shape[1]
    selected_mask_4 = expand_mask(selected_mask, 4)

    gen_stage2 = torch.Generator(device="cpu")
    gen_stage2.manual_seed(int(seed) + 401)
    gen_stage3 = torch.Generator(device="cpu")
    gen_stage3.manual_seed(int(seed) + 402)

    stage2_unselected = torch.randn((batch, channels, coarse_h, coarse_w), generator=gen_stage2, device="cpu", dtype=dtype)
    stage2_unselected = stage2_unselected.repeat_interleave(4, dim=-2).repeat_interleave(4, dim=-1).to(device)

    stage2_selected = torch.randn((batch, channels, coarse_h * 2, coarse_w * 2), generator=gen_stage2, device="cpu", dtype=dtype)
    stage2_selected = stage2_selected.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1).to(device)

    stage2_noise = torch.where(selected_mask_4.unsqueeze(0).unsqueeze(0), stage2_selected, stage2_unselected)

    stage3_unselected = torch.randn((batch, channels, coarse_h * 2, coarse_w * 2), generator=gen_stage3, device="cpu", dtype=dtype)
    stage3_unselected = stage3_unselected.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1).to(device)

    stage3_selected = torch.randn((batch, channels, height, width), generator=gen_stage3, device="cpu", dtype=dtype).to(device)
    stage3_noise = torch.where(selected_mask_4.unsqueeze(0).unsqueeze(0), stage3_selected, stage3_unselected)

    return stage2_noise, stage3_noise
