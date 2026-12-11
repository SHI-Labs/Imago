#!/usr/bin/env python
"""Score images with ProbScore, the reward used for training.

Needs a running reward server (``scripts/serve_probscore.sh``). Handy for checking that the server works
before a training run, and for inspecting what the reward thinks of a sample:

    python scripts/score_probscore.py --image out.png --prompt "a red cube on top of a blue sphere"
    python scripts/score_probscore.py --image a.png b.png --prompt "..." --server_url http://host:8080/v1

The printed value is the reward in [0.1, 1]: the expected 1-10 alignment score divided by 10.
"""

import argparse

from PIL import Image

from imago.hparams import RewardArguments
from imago.rewards.probscore import ProbScore


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--image", nargs="+", required=True, help="Image file(s) to score.")
    parser.add_argument("--prompt", required=True, help="Text prompt the image(s) should depict.")
    parser.add_argument("--server_url", default="http://localhost:8080/v1")
    parser.add_argument("--model_name", default="Qwen/Qwen3.5-9B")
    parser.add_argument(
        "--resolution",
        type=int,
        default=None,
        help="Resize to a square of this size first (training scores 512px images).",
    )
    args = parser.parse_args()

    reward = ProbScore(
        RewardArguments.from_dict(
            {
                "name": "probscore",
                "reward_model": "probscore",
                "server_url": args.server_url,
                "model_name": args.model_name,
                "device": "cpu",
                "dtype": "float32",
                "max_wait_s": 60,
            }
        ),
        accelerator=None,
    )
    images = [Image.open(path).convert("RGB") for path in args.image]
    if args.resolution:
        images = [image.resize((args.resolution, args.resolution)) for image in images]
    scores = reward(prompt=[args.prompt] * len(images), image=images).rewards
    for path, score in zip(args.image, scores):
        print(f"{float(score):.4f}  {path}")


if __name__ == "__main__":
    main()
