import nodes
from comfy_api.latest import ComfyExtension, io
from typing_extensions import override

from .ralu_helpers import (
    CONDITIONING_MODES,
    MODEL_FAMILIES,
    NOISE_MODES,
    SAMPLER_NAMES,
    SCHEDULER_MODES,
    SUPPORTED_RALU_FAMILIES,
    adapt_conditioning,
    adapt_model,
    build_debug_info,
    build_empty_latent,
    prepare_placeholder_noise,
    run_placeholder_sampler,
)
from .sd3_two_stage_runtime import (
    run_sd3_highres_denoise,
    run_sd3_lowres_denoise,
)
from .ralu_engine import (
    SD3_2STAGE_DEFAULT_E1,
    SD3_2STAGE_DEFAULT_N,
)


class RALUModelAdapter(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RALUModelAdapter",
            category="advanced/model_patches/ralu",
            inputs=[
                io.Model.Input("model"),
                io.Int.Input("width", default=1024, min=16, max=nodes.MAX_RESOLUTION, step=16),
                io.Int.Input("height", default=1024, min=16, max=nodes.MAX_RESOLUTION, step=16),
                io.Combo.Input("model_family", options=MODEL_FAMILIES, default="flux"),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, width, height, model_family) -> io.NodeOutput:
        return io.NodeOutput(adapt_model(model, width, height, model_family))


class RALUConditioningAdapter(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RALUConditioningAdapter",
            category="advanced/conditioning/ralu",
            inputs=[
                io.Conditioning.Input("conditioning"),
                io.Float.Input("guidance", default=3.5, min=0.0, max=100.0, step=0.1),
                io.Combo.Input("mode", options=CONDITIONING_MODES, default="passthrough"),
                io.Combo.Input("family", options=MODEL_FAMILIES, default="flux"),
            ],
            outputs=[io.Conditioning.Output()],
        )

    @classmethod
    def execute(cls, conditioning, guidance, mode, family) -> io.NodeOutput:
        return io.NodeOutput(adapt_conditioning(conditioning, guidance, mode, family))


class RALUNoiseSource(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RALUNoiseSource",
            category="sampling/custom_sampling/noise/ralu",
            inputs=[
                io.Int.Input("width", default=1024, min=16, max=nodes.MAX_RESOLUTION, step=16),
                io.Int.Input("height", default=1024, min=16, max=nodes.MAX_RESOLUTION, step=16),
                io.Int.Input("batch_size", default=1, min=1, max=4096),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Combo.Input("noise_mode", options=NOISE_MODES, default="gaussian"),
            ],
            outputs=[io.Noise.Output()],
        )

    @classmethod
    def execute(cls, width, height, batch_size, seed, noise_mode) -> io.NodeOutput:
        return io.NodeOutput(
            prepare_placeholder_noise(
                seed=seed,
                noise_mode=noise_mode,
                width=width,
                height=height,
                batch_size=batch_size,
            )
        )


class RALUSamplerCore(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RALUSamplerCore",
            category="sampling/custom_sampling/ralu",
            inputs=[
                io.Model.Input("model"),
                io.Conditioning.Input("conditioning"),
                io.Conditioning.Input("negative_conditioning", optional=True, advanced=True),
                io.Latent.Input("latent"),
                io.Noise.Input("noise_state"),
                io.Vae.Input("vae", optional=True, advanced=True),
                io.Int.Input("steps", default=25, min=1, max=10000),
                io.Combo.Input("scheduler_mode", options=SCHEDULER_MODES, default="placeholder"),
                io.Combo.Input("sampler_name", options=SAMPLER_NAMES, default="placeholder"),
                io.Combo.Input("family", options=MODEL_FAMILIES, default="flux"),
                io.Boolean.Input("use_ralu_default", default=True, advanced=True),
                io.Int.Input("level", default=4, min=4, max=7, advanced=True),
                io.Float.Input("up_ratio", default=0.3, min=0.0, max=1.0, step=0.01, advanced=True),
                io.String.Input("N_json", default="", multiline=False, advanced=True),
                io.String.Input("e_json", default="", multiline=False, advanced=True),
                io.Boolean.Input("debug_save_intermediates", default=False, advanced=True),
                io.Float.Input("cfg_scale", default=1.0, min=0.0, max=100.0, step=0.05, advanced=True),
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.Latent.Output(display_name="upscaled_preview_latent"),
                io.Latent.Output(display_name="noised_preview_latent"),
                io.String.Output(display_name="debug_info"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        conditioning,
        negative_conditioning,
        latent,
        noise_state,
        vae,
        steps,
        scheduler_mode,
        sampler_name,
        family,
        use_ralu_default,
        level,
        up_ratio,
        N_json,
        e_json,
        debug_save_intermediates,
        cfg_scale,
    ) -> io.NodeOutput:
        latent, debug_info = run_placeholder_sampler(
            model=model,
            conditioning=conditioning,
            negative_conditioning=negative_conditioning,
            latent=latent,
            noise_state=noise_state,
            steps=steps,
            scheduler_mode=scheduler_mode,
            sampler_name=sampler_name,
            family=family,
            use_ralu_default=use_ralu_default,
            level=level,
            up_ratio=up_ratio,
            n_json=N_json,
            e_json=e_json,
            vae=vae,
            debug_save_intermediates=debug_save_intermediates,
            cfg_scale=cfg_scale,
        )
        return io.NodeOutput(latent, debug_info)


class RALUFluxWorkflowBridge(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="RALUFluxWorkflowBridge",
            category="latent/ralu",
            inputs=[
                io.Model.Input("model"),
                io.Conditioning.Input("conditioning"),
                io.Vae.Input("vae", optional=True, advanced=True),
                io.Int.Input("width", default=1024, min=16, max=nodes.MAX_RESOLUTION, step=16),
                io.Int.Input("height", default=1024, min=16, max=nodes.MAX_RESOLUTION, step=16),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Combo.Input("family", options=MODEL_FAMILIES, default="flux"),
                io.Boolean.Input("use_ralu_default", default=True, advanced=True),
                io.Int.Input("level", default=4, min=4, max=7, advanced=True),
                io.Float.Input("up_ratio", default=0.3, min=0.0, max=1.0, step=0.01, advanced=True),
                io.Int.Input("steps", default=18, min=1, max=10000, advanced=True),
                io.String.Input("N_json", default="", multiline=False, advanced=True),
                io.String.Input("e_json", default="", multiline=False, advanced=True),
                io.Boolean.Input("debug_save_intermediates", default=False, advanced=True),
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.Latent.Output(display_name="upscaled_preview_latent"),
                io.Latent.Output(display_name="noised_preview_latent"),
                io.String.Output(display_name="debug_info"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        conditioning,
        vae=None,
        width=1024,
        height=1024,
        seed=0,
        family="flux",
        use_ralu_default=True,
        level=4,
        up_ratio=0.3,
        steps=18,
        N_json="",
        e_json="",
        debug_save_intermediates=False,
    ) -> io.NodeOutput:
        model = adapt_model(model, width, height, family)
        # Preserve upstream FluxGuidance metadata when the user feeds the bridge
        # directly from the standard FLUX conditioning chain. Fall back to a
        # default annotation only if guidance is missing entirely.
        if conditioning and conditioning[0][1].get("guidance") is None:
            conditioning = adapt_conditioning(conditioning, 3.5, "annotate_placeholder", family)
        latent = build_empty_latent(width, height, 1, 16)
        noise_state = prepare_placeholder_noise(
            seed=seed,
            noise_mode="correlated_ralu",
            width=width,
            height=height,
            batch_size=1,
        )
        latent, sampler_debug = run_placeholder_sampler(
            model=model,
            conditioning=conditioning,
            latent=latent,
            noise_state=noise_state,
            steps=steps,
            scheduler_mode="ralu",
            sampler_name="custom",
            family=family,
            use_ralu_default=use_ralu_default,
            level=level,
            up_ratio=up_ratio,
            n_json=N_json,
            e_json=e_json,
            vae=vae,
            debug_save_intermediates=debug_save_intermediates,
        )
        debug_info = build_debug_info(
            "RALUFluxWorkflowBridge",
            family,
            "RALU workflow bridge executed through the shared family runtime and internalized model/noise/latent setup.",
            implemented=(family in SUPPORTED_RALU_FAMILIES),
            path="bridge",
            seed=seed,
            sampler_debug=sampler_debug,
        )
        return io.NodeOutput(latent, debug_info)


class SD3LowResDenoise(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SD3LowResDenoise",
            category="sampling/custom_sampling/sd3_ralu",
            inputs=[
                io.Model.Input("model"),
                io.Conditioning.Input("conditioning"),
                io.Conditioning.Input("negative_conditioning", optional=True, advanced=True),
                io.Latent.Input("latent"),
                io.Noise.Input("noise_state"),
                io.Int.Input("lowres_steps", default=10, min=1, max=10000),
                io.Float.Input("e_transition", default=0.35, min=0.01, max=0.99, step=0.01),
                io.Int.Input("downscale_factor", default=2, min=2, max=2),
                io.Float.Input("cfg_scale", default=5.0, min=0.0, max=100.0, step=0.05, advanced=True),
                io.Boolean.Input("use_ralu_default", default=True, advanced=True),
                io.Int.Input("highres_steps_hint", default=20, min=1, max=10000, advanced=True),
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.String.Output(display_name="debug_info"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        conditioning,
        negative_conditioning,
        latent,
        noise_state,
        lowres_steps,
        e_transition,
        downscale_factor,
        cfg_scale,
        use_ralu_default,
        highres_steps_hint,
    ) -> io.NodeOutput:
        latent, stage_debug = run_sd3_lowres_denoise(
            model=model,
            conditioning=conditioning,
            negative_conditioning=negative_conditioning,
            latent=latent,
            noise_state=noise_state,
            lowres_steps=lowres_steps,
            e_transition=e_transition,
            downscale_factor=downscale_factor,
            cfg_scale=cfg_scale,
            use_ralu_default=use_ralu_default,
            highres_steps_hint=highres_steps_hint,
        )
        debug_info = build_debug_info(
            "SD3LowResDenoise",
            "sd3",
            "SD3 RALU-aligned low-resolution denoising completed.",
            implemented=True,
            path="component",
            **stage_debug,
        )
        return io.NodeOutput(latent, debug_info)


class SD3HighResDenoise(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SD3HighResDenoise",
            category="sampling/custom_sampling/sd3_ralu",
            inputs=[
                io.Model.Input("model"),
                io.Conditioning.Input("conditioning"),
                io.Conditioning.Input("negative_conditioning", optional=True, advanced=True),
                io.Latent.Input("latent"),
                io.Int.Input("highres_steps", default=20, min=1, max=10000),
                io.Float.Input("cfg_scale", default=5.0, min=0.0, max=100.0, step=0.05, advanced=True),
                io.Float.Input("end_sigma", default=0.0, min=0.0, max=1.0, step=0.01),
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.String.Output(display_name="debug_info"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        conditioning,
        negative_conditioning,
        latent,
        highres_steps,
        cfg_scale,
        end_sigma,
    ) -> io.NodeOutput:
        latent, stage_debug = run_sd3_highres_denoise(
            model=model,
            conditioning=conditioning,
            negative_conditioning=negative_conditioning,
            latent=latent,
            highres_steps=highres_steps,
            cfg_scale=cfg_scale,
            end_sigma=end_sigma,
        )
        debug_info = build_debug_info(
            "SD3HighResDenoise",
            "sd3",
            "SD3 RALU-aligned upsample + Cholesky noise injection + high-resolution denoising completed.",
            implemented=True,
            path="component",
            **stage_debug,
        )
        return io.NodeOutput(latent, debug_info)


class SD3TwoStageDenoise(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SD3TwoStageDenoise",
            category="sampling/custom_sampling/sd3_ralu",
            inputs=[
                io.Model.Input("model"),
                io.Conditioning.Input("conditioning"),
                io.Conditioning.Input("negative_conditioning", optional=True, advanced=True),
                io.Latent.Input("latent"),
                io.Noise.Input("noise_state"),
                io.Int.Input("lowres_steps", default=10, min=1, max=10000),
                io.Int.Input("highres_steps", default=20, min=1, max=10000),
                io.Float.Input("e_transition", default=0.35, min=0.01, max=0.99, step=0.01),
                io.Int.Input("downscale_factor", default=2, min=2, max=2),
                io.Float.Input("cfg_scale", default=5.0, min=0.0, max=100.0, step=0.05, advanced=True),
                io.Boolean.Input("use_ralu_default", default=True, advanced=True),
                io.Float.Input("end_sigma", default=0.0, min=0.0, max=1.0, step=0.01, advanced=True),
            ],
            outputs=[
                io.Latent.Output(display_name="latent"),
                io.String.Output(display_name="debug_info"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        conditioning,
        negative_conditioning,
        latent,
        noise_state,
        lowres_steps,
        highres_steps,
        e_transition,
        downscale_factor,
        cfg_scale,
        use_ralu_default,
        end_sigma,
    ) -> io.NodeOutput:
        resolved_lowres_steps = int(SD3_2STAGE_DEFAULT_N[0]) if use_ralu_default else int(lowres_steps)
        resolved_highres_steps = int(SD3_2STAGE_DEFAULT_N[1]) if use_ralu_default else int(highres_steps)
        resolved_e_transition = float(SD3_2STAGE_DEFAULT_E1) if use_ralu_default else float(e_transition)

        lowres_latent, lowres_debug = run_sd3_lowres_denoise(
            model=model,
            conditioning=conditioning,
            negative_conditioning=negative_conditioning,
            latent=latent,
            noise_state=noise_state,
            lowres_steps=resolved_lowres_steps,
            e_transition=resolved_e_transition,
            downscale_factor=downscale_factor,
            cfg_scale=cfg_scale,
            use_ralu_default=use_ralu_default,
            highres_steps_hint=resolved_highres_steps,
        )
        final_latent, highres_debug = run_sd3_highres_denoise(
            model=model,
            conditioning=conditioning,
            negative_conditioning=negative_conditioning,
            latent=lowres_latent,
            highres_steps=resolved_highres_steps,
            cfg_scale=cfg_scale,
            end_sigma=end_sigma,
        )

        debug_info = build_debug_info(
            "SD3TwoStageDenoise",
            "sd3",
            "SD3 RALU two-stage denoising completed in a single node.",
            implemented=True,
            path="component",
            use_ralu_default=bool(use_ralu_default),
            steps_locked_by_default=bool(use_ralu_default),
            user_lowres_steps=int(lowres_steps),
            user_highres_steps=int(highres_steps),
            user_e_transition=float(e_transition),
            resolved_lowres_steps=resolved_lowres_steps,
            resolved_highres_steps=resolved_highres_steps,
            resolved_e_transition=resolved_e_transition,
            lowres_debug=lowres_debug,
            highres_debug=highres_debug,
        )
        return io.NodeOutput(final_latent, debug_info)


class RALUSamplingExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            RALUModelAdapter,
            RALUConditioningAdapter,
            RALUNoiseSource,
            RALUSamplerCore,
            RALUFluxWorkflowBridge,
            SD3LowResDenoise,
            SD3HighResDenoise,
            SD3TwoStageDenoise,
        ]


async def comfy_entrypoint() -> RALUSamplingExtension:
    return RALUSamplingExtension()
