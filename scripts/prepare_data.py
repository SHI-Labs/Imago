#!/usr/bin/env python
"""Download the Imago training corpora and write them as plain-text prompt files.

The trainer reads ``<dataset_dir>/<split>.txt`` with one prompt per line. This script
creates the two splits used by the two-stage curriculum:

    data/imago/short.txt   <- shi-labs/Imago-Short  (~30-word prompts, Stage 1)
    data/imago/long.txt    <- shi-labs/Imago-Long   (~200-word balanced expansions, Stage 2)

Row ``i`` of both files describes the same scene (``prompt_id == i``).
"""

import argparse
import os

from datasets import load_dataset

CORPORA = {
    "short": "shi-labs/Imago-Short",
    "long": "shi-labs/Imago-Long",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--output_dir", default="data/imago", help="Directory for <split>.txt files."
    )
    parser.add_argument("--splits", nargs="+", default=list(CORPORA), choices=list(CORPORA))
    parser.add_argument(
        "--max_prompts",
        type=int,
        default=None,
        help="Keep only the first N prompts (for a quick trial run).",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    for split in args.splits:
        dataset = load_dataset(CORPORA[split], split="train")
        prompts = dataset["prompt"]
        if args.max_prompts is not None:
            prompts = prompts[: args.max_prompts]
        if any("\n" in prompt for prompt in prompts):
            raise ValueError(
                f"{CORPORA[split]} contains multi-line prompts; one prompt per line is required."
            )
        path = os.path.join(args.output_dir, f"{split}.txt")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(prompts) + "\n")
        print(f"wrote {len(prompts):,} prompts -> {path}")


if __name__ == "__main__":
    main()
