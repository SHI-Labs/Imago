#!/usr/bin/env python
"""Generate images with an Imago model.

Every Imago release is a fine-tuned DiT transformer that plugs into its base model's ``diffusers`` pipeline. This
script loads the base pipeline, swaps in the transformer and samples with the base model's standard settings.

    python scripts/sample.py --model imago-6b --prompt "a red cube on top of a blue sphere" --output out.png
    python scripts/sample.py --model imago-2b --prompt_file prompts.txt --output samples/ --seed 0

``--transformer`` selects other weights for the same architecture: a Hugging Face repo id, a checkpoint directory
written by training (``saves/<run>/checkpoints/checkpoint-500``), or ``base`` for the unmodified base model.
"""

import argparse
import os

import torch

MODELS = {
    "imago-2b": {
        "base": "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
        "weights": "shi-labs/Imago-2B",
        "pipeline": "SanaPipeline",
        "transformer": "SanaTransformer2DModel",
        "num_inference_steps": 20,
        "guidance_scale": 4.5,
    },
    "imago-4b": {
        "base": "black-forest-labs/FLUX.2-klein-base-4B",
        "weights": "shi-labs/Imago-4B",
        "pipeline": "Flux2KleinPipeline",
        "transformer": "Flux2Transformer2DModel",
        "num_inference_steps": 50,
        "guidance_scale": 4.0,
    },
    "imago-6b": {
        "base": "Tongyi-MAI/Z-Image",
        "weights": "shi-labs/Imago-6B",
        "pipeline": "ZImagePipeline",
        "transformer": "ZImageTransformer2DModel",
        "num_inference_steps": 50,
        "guidance_scale": 4.0,
    },
    "imago-8b": {
        "base": "baidu/ERNIE-Image",
        "weights": "shi-labs/Imago-8B",
        "pipeline": "ErnieImagePipeline",
        "transformer": "ErnieImageTransformer2DModel",
        "num_inference_steps": 50,
        "guidance_scale": 4.0,
        # The prompt enhancer of the base pipeline is neither loaded nor used; classifier-free
        # guidance runs against the empty prompt.
        "pipeline_kwargs": {"pe": None, "pe_tokenizer": None},
        "sampling_kwargs": {"negative_prompt": "", "use_pe": False},
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model", required=True, choices=sorted(MODELS), help="Which Imago model to sample from."
    )
    parser.add_argument(
        "--transformer",
        default=None,
        help="Repo id / checkpoint directory / 'base' (default: the release).",
    )
    parser.add_argument(
        "--prompt", action="append", default=[], help="Prompt; repeat the flag for several prompts."
    )
    parser.add_argument("--prompt_file", default=None, help="Text file with one prompt per line.")
    parser.add_argument(
        "--output", default="samples", help="Output .png (single image) or a directory."
    )
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument(
        "--num_inference_steps", type=int, default=None, help="Default: the base model's setting."
    )
    parser.add_argument(
        "--guidance_scale", type=float, default=None, help="Default: the base model's setting."
    )
    parser.add_argument(
        "--num_images", type=int, default=1, help="Images per prompt (seeds seed, seed+1, ...)."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def load_pipeline(spec: dict, transformer: str | None, device: str):
    import diffusers

    pipeline_cls = getattr(diffusers, spec["pipeline"])
    kwargs = {"torch_dtype": torch.bfloat16, **spec.get("pipeline_kwargs", {})}
    source = spec["weights"] if transformer is None else transformer
    if source is None:
        raise SystemExit(
            "This model has no released weights: pass --transformer with a checkpoint "
            "directory, or 'base' for the unmodified base model."
        )
    if source != "base":
        transformer_cls = getattr(diffusers, spec["transformer"])
        kwargs["transformer"] = transformer_cls.from_pretrained(source, torch_dtype=torch.bfloat16)
    return pipeline_cls.from_pretrained(spec["base"], **kwargs).to(device)


def main() -> None:
    args = parse_args()
    prompts = list(args.prompt)
    if args.prompt_file:
        with open(args.prompt_file, encoding="utf-8") as handle:
            prompts += [line.strip() for line in handle if line.strip()]
    if not prompts:
        raise SystemExit("Give at least one --prompt or a --prompt_file.")

    spec = MODELS[args.model]
    pipe = load_pipeline(spec, args.transformer, args.device)
    steps = args.num_inference_steps or spec["num_inference_steps"]
    guidance = spec["guidance_scale"] if args.guidance_scale is None else args.guidance_scale

    single_file = args.output.lower().endswith(".png")
    if single_file and (len(prompts) > 1 or args.num_images > 1):
        raise SystemExit("--output must be a directory when generating more than one image.")
    out_dir = os.path.dirname(args.output) if single_file else args.output
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    for index, prompt in enumerate(prompts):
        for copy in range(args.num_images):
            seed = args.seed + copy
            image = pipe(
                prompt=prompt,
                height=args.height,
                width=args.width,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=torch.Generator(args.device).manual_seed(seed),
                **spec.get("sampling_kwargs", {}),
            ).images[0]
            path = (
                args.output
                if single_file
                else os.path.join(args.output, f"{index:04d}_seed{seed}.png")
            )
            image.save(path)
            print(f"saved {path}")


if __name__ == "__main__":
    main()
