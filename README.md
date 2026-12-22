<p align="center">
  <img src="assets/gallery.jpg" alt="Base models and their Imago models, same prompt and same initial noise" width="100%">
</p>

<h1 align="center">Unlocking Compositional Visual Generation via Reinforcement Learning</h1>

<p align="center">
  Jialuo Li &nbsp;·&nbsp; Chieh-Yun Chen &nbsp;·&nbsp; Jiannan Huang &nbsp;·&nbsp; Min Shi &nbsp;·&nbsp; Fengzhe Zhou &nbsp;·&nbsp; Humphrey Shi
  <br>
  Georgia Tech
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.16496"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2612.16496-b31b1b?logo=arxiv&logoColor=white"></a>
  <a href="https://jialuo-li.github.io/Imago-Web/"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-3B82F6?logo=googlechrome&logoColor=white"></a>
  <a href="https://huggingface.co/collections/shi-labs/imago"><img alt="Models and data" src="https://img.shields.io/badge/%F0%9F%A4%97%20Models%20%26%20Data-Imago-FFD21E"></a>
  <a href="https://github.com/SHI-Labs/ImgEval"><img alt="Evaluation" src="https://img.shields.io/badge/Evaluation-ImgEval-7B61FF?logo=github"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache_2.0-blue.svg"></a>
</p>

**Imago** is an online reinforcement-learning post-training recipe that turns a pretrained text-to-image model into a
reliably compositional one, without changing its architecture. This repository contains the training code for the
recipe and everything needed to reproduce **Imago-2B**, **Imago-4B**, **Imago-6B** and **Imago-8B**.

<p align="center">
  <img src="assets/overview.png" alt="One Imago training step: prompt, rollout sampling, reward, policy update" width="92%">
</p>

The recipe has four parts:

| | Component | What it does |
|---|---|---|
| ⭐ | **ProbScore reward** | A frozen Qwen3.5-9B rates prompt–image alignment on a 1–10 rubric; the reward is the probability-weighted score read from one forward pass. Zero-shot, no reward training. |
| 📚 | **Short → Long curriculum** | Stage 1 trains on *Imago-Short* (~30-word prompts), Stage 2 restarts from the Stage-1 weights on *Imago-Long* (~200-word prompts) with fresh optimizer and EMA states. |
| 🌿 | **Tree sampling + DAVE** | The `G` rollouts of a prompt share one denoising prefix and branch at a random high-noise step; DAVE attenuates the token-mean of early features so the branches explore different layouts. |
| 🎯 | **DiffusionNFT + NormReg** | The policy is updated in flow-matching space at the shared branch state; a scalar velocity norm regularization (NormReg) keeps the velocity norm close to the reference model's. |

## Results

Compositional score is the mean of seven benchmarks (normalized to 0–100) judged by Kimi-K2.6; visual appeal is
PickScore on DrawBench. All numbers are produced with [ImgEval](https://github.com/SHI-Labs/ImgEval).

<p align="center">
  <img src="assets/teaser.png" alt="Compositional score versus release date for open-source and proprietary T2I models" width="100%">
</p>

| Model | Size | Mean | T2I-CompBench | TIIF-Bench | SpatialGenEval | T2I-CoReBench | LPD-Bench | Arena-T2I-Hard | LongBench-T2I | PickScore |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| SANA-1.5 | 2B | 63.5 | 3.71 | 69.2 | 63.2 | 53.3 | 83.1 | 51.5 | 2.49 | 22.7 |
| **Imago-2B** | 2B | **72.1** | **3.93** | **75.1** | **73.5** | **63.7** | **91.4** | **61.9** | **3.03** | 22.7 |
| FLUX.2-Klein-Base | 4B | 73.8 | 3.84 | 77.1 | 71.6 | 77.2 | 88.8 | 67.7 | 2.88 | 22.4 |
| **Imago-4B** | 4B | **82.7** | **4.09** | **84.7** | **80.9** | **88.7** | **93.0** | **80.0** | **3.50** | **22.8** |
| Z-Image | 6B | 81.2 | 3.98 | 85.7 | 77.9 | 90.8 | 91.1 | 78.0 | 3.26 | 22.4 |
| **Imago-6B** | 6B | **85.3** | **4.14** | **88.8** | **83.0** | **94.5** | **93.6** | **82.4** | **3.61** | **23.0** |
| ERNIE-Image | 8B | 84.2 | 4.11 | 86.3 | 80.4 | 92.1 | 92.8 | 84.2 | 3.58 | 23.0 |
| **Imago-8B** | 8B | **87.7** | **4.14** | **88.4** | **84.9** | 92.1 | **95.2** | **88.6** | **4.10** | **23.4** |

## Model zoo

Each release is the fine-tuned DiT transformer; text encoder, VAE and scheduler come from the base model.

| Model | Weights | Base model | Pipeline |
|---|---|---|---|
| Imago-2B | [`shi-labs/Imago-2B`](https://huggingface.co/shi-labs/Imago-2B) | [`Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers`](https://huggingface.co/Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers) | `SanaPipeline` |
| Imago-4B | [`shi-labs/Imago-4B`](https://huggingface.co/shi-labs/Imago-4B) | [`black-forest-labs/FLUX.2-klein-base-4B`](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) | `Flux2KleinPipeline` |
| Imago-6B | [`shi-labs/Imago-6B`](https://huggingface.co/shi-labs/Imago-6B) | [`Tongyi-MAI/Z-Image`](https://huggingface.co/Tongyi-MAI/Z-Image) | `ZImagePipeline` |
| Imago-8B | [`shi-labs/Imago-8B`](https://huggingface.co/shi-labs/Imago-8B) | [`baidu/ERNIE-Image`](https://huggingface.co/baidu/ERNIE-Image) | `ErnieImagePipeline` |

Training corpora: [`shi-labs/Imago-Short`](https://huggingface.co/datasets/shi-labs/Imago-Short) and
[`shi-labs/Imago-Long`](https://huggingface.co/datasets/shi-labs/Imago-Long) (151,232 prompts each; row `i` of both
describes the same scene).

## Quick start: generate with Imago

```bash
pip install "diffusers>=0.41.0" transformers accelerate sentencepiece protobuf
python scripts/sample.py --model imago-6b --prompt "A brass telescope on a wooden tripod next to an open star atlas on a stone balcony overlooking a moonlit harbor." --output imago-6b.png
```

Or directly with `diffusers`:

```python
import torch
from diffusers import ZImagePipeline, ZImageTransformer2DModel

transformer = ZImageTransformer2DModel.from_pretrained("shi-labs/Imago-6B", torch_dtype=torch.bfloat16)
pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image", transformer=transformer, torch_dtype=torch.bfloat16).to("cuda")

image = pipe(
    prompt="A brass telescope on a wooden tripod next to an open star atlas on a stone balcony overlooking a moonlit harbor.",
    height=1024, width=1024, num_inference_steps=50, guidance_scale=4.0,
    generator=torch.Generator("cuda").manual_seed(0),
).images[0]
image.save("imago-6b.png")
```

`scripts/sample.py` uses each base model's standard inference settings and also accepts a local checkpoint directory
produced by training (`--transformer saves/<run>/checkpoints/checkpoint-500`).

## Training

### 1. Install

```bash
git clone https://github.com/SHI-Labs/Imago.git && cd Imago
python -m venv .venv && source .venv/bin/activate          # Python 3.10 - 3.12
pip install -r requirements.txt
pip install -e .
```

The reward model is served by [vLLM](https://github.com/vllm-project/vllm), which needs its own environment:

```bash
python -m venv .venv-vllm && .venv-vllm/bin/pip install vllm
```

### 2. Prepare the prompts

```bash
python scripts/prepare_data.py            # writes data/imago/short.txt and data/imago/long.txt
```

### 3. Start the ProbScore reward server

```bash
source .venv-vllm/bin/activate
CUDA_VISIBLE_DEVICES=6,7 bash scripts/serve_probscore.sh    # one Qwen3.5-9B replica per GPU, port 8080
```

### 4. Train

```bash
# Stage 1: 500 steps on Imago-Short
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 imago-train configs/imago_2b/stage1_short.yaml

# Stage 2: 500 steps on Imago-Long, starting from the Stage-1 weights
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 imago-train configs/imago_2b/stage2_long.yaml
```

Replace `imago_2b` with `imago_4b`, `imago_6b` or `imago_8b` for the other models (Imago-8B trains 800 steps per
stage). `imago-train` uses every visible GPU; Imago-2B / 4B / 6B / 8B need at least 1 / 3 / 4 / 4 GPUs with 80 GB.
Checkpoints are written to `saves/<run_name>/checkpoints/`, and the last Stage-2 checkpoint is the final model.
Running the same command again resumes an interrupted run. Metrics go to Weights & Biases; set
`log.logging_backend: none` in the config to train without it.

**Several nodes.** On a Slurm cluster, start one launcher per node; it finds the other nodes by itself:

```bash
srun --nodes=4 --ntasks-per-node=1 --gres=gpu:8 --cpus-per-task=32 imago-train configs/imago_6b/stage1_short.yaml
```

Without Slurm, run the command on every node with `MASTER_ADDR=<first node>`, `NUM_MACHINES=<number of nodes>`
and `MACHINE_RANK=<0, 1, ...>` set. The nodes need the repository, `data/` and `saves/` on a shared path, a
fast interconnect such as InfiniBand, and access to the reward server (`rewards[0].server_url` in the config).

### 5. Sample and evaluate

```bash
python scripts/sample.py --model imago-2b --transformer saves/imago-2b-stage2-long/checkpoints/checkpoint-500 \
    --prompt "A red cube on top of a blue sphere, next to a green cone." --output sample.png
```

Benchmark evaluation is done with [ImgEval](https://github.com/SHI-Labs/ImgEval).

## Citation

```bibtex
@misc{li2026unlockingcompositionalvisualgeneration,
      title={Unlocking Compositional Visual Generation via Reinforcement Learning},
      author={Jialuo Li and Chieh-Yun Chen and Jiannan Huang and Min Shi and Fengzhe Zhou and Humphrey Shi},
      year={2026},
      eprint={2612.16496},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.16496},
}
```

## Acknowledgements

The training framework is derived from [Flow-Factory](https://github.com/X-GenGroup/Flow-Factory) (Apache-2.0).
The RL objective is [DiffusionNFT](https://arxiv.org/abs/2509.16117); rollout diversity uses
[DAVE](https://arxiv.org/abs/2606.06813). We thank the authors of [SANA](https://github.com/NVlabs/Sana),
[FLUX.2](https://github.com/black-forest-labs/flux2), [Z-Image](https://github.com/Tongyi-MAI/Z-Image),
[ERNIE-Image](https://huggingface.co/baidu/ERNIE-Image), [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-9B),
[`diffusers`](https://github.com/huggingface/diffusers) and [vLLM](https://github.com/vllm-project/vllm) for
releasing their models and code. The released Imago weights are derivatives of their base models and follow the
base models' licenses.

This work was supported in part by Google Cloud credits from a Gemini Academic Program Award.

## License

Code in this repository is released under the [Apache License 2.0](LICENSE).
