# Copyright 2026 Jayce-Ping
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ProbScore: a point-wise prompt-image alignment reward from a multimodal LLM's token probabilities.

The model (served by vLLM behind an OpenAI-compatible API) is asked to rate the alignment between
the prompt and the image from 1 to 10 and to answer in JSON. Its reply is pre-filled up to the
score, and the reward is the expected score under the distribution of the next token:

    reward = E[s] / 10,   E[s] = sum_s s * p(s) / sum_s p(s),   s = 1..10

Request 1 pre-fills ``{\\n    "score":`` and reads the top-20 log-probabilities of the first digit,
which gives ``p(d)`` for ``d = 1..9``. The tokenizer splits "10" into "1" + "0", so when ``p("1")``
is not negligible, request 2 pre-fills ``{\\n    "score": 1`` and splits ``p("1")`` between a score
of 10 (next token "0") and a score of 1 (any non-numeric next token).

Reward arguments (``rewards[]`` entry of the training config):
    server_url: Base URL of the server (``/v1`` is appended when missing).
    server_url_file: Optional file holding the current URL. It is read when ``server_url`` is not
        set and re-read after every failed request, so a restarted server is picked up.
    model_name: Served model name (default ``Qwen/Qwen3.5-9B``).
    api_key: API key (default ``EMPTY``).
    max_concurrent_requests: Number of images scored concurrently (default 128).
    max_wait_s: A request is retried with back-off for this long before training stops
        (default 1800).
    jpeg_quality: JPEG quality of the uploaded images (default 85).
"""

from __future__ import annotations

import asyncio
import base64
import logging
import math
import os
import time
from io import BytesIO
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from accelerate import Accelerator
from openai import AsyncOpenAI
from PIL import Image

from ..hparams import RewardArguments
from ..utils.logger_utils import setup_logger
from .abc import PointwiseRewardModel, RewardModelOutput

logger = setup_logger(__name__)

# One line per request would flood the training log.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

SYSTEM_PROMPT = (
    "You are an expert image evaluator. Please assess how accurately the provided image matches "
    "the text prompt. Apply maximum strictness.\n"
    "Score the alignment on a scale from 1 to 10, where 1 means completely mismatched and 10 "
    "means perfectly matched. \n"
    "Output your response strictly in the following JSON format:\n"
    "{\n"
    '    "score": <integer_between_1_and_10>\n'
    "}\n"
)
PREFILL = '{\n    "score":'
TOP_LOGPROBS = 20
DIGITS = "123456789"
# Below this probability of a leading "1", telling 10 from 1 cannot change the reward noticeably.
P1_MIN = 1e-4
# Score assigned to a reply that cannot be parsed.
FALLBACK_SCORE = 1.0

# Log-probabilities of one generated token: [(candidate token, log-probability)], most likely first.
TopLogprobs = List[Tuple[str, float]]
# A reply: [(generated token, its TopLogprobs)].
Reply = Sequence[Tuple[str, TopLogprobs]]


def jpeg_data_uri(image: Image.Image, quality: int) -> str:
    """Encode an image as a base64 JPEG data URI."""
    buffered = BytesIO()
    image.convert("RGB").save(buffered, format="JPEG", quality=int(quality))
    return "data:image/jpeg;base64," + base64.b64encode(buffered.getvalue()).decode("utf-8")


def build_messages(image_uri: str, prompt: str, prefill: str) -> list:
    """Chat messages of one request: instructions, image + prompt, and the pre-filled reply."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_uri}},
                {"type": "text", "text": f'Text Prompt: "{prompt}"'},
            ],
        },
        {"role": "assistant", "content": prefill},
    ]


def _mass(top: TopLogprobs, tokens_match) -> float:
    """Total probability of the candidate tokens selected by ``tokens_match``."""
    return sum(math.exp(lp) for tok, lp in top if tokens_match(tok))


def parse_first_digit(reply: Reply) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
    """Read ``p(d)`` of the score's first digit from the 2-token reply to request 1.

    The chat template trims the trailing space of the pre-filled text, so a well-formed reply
    continues with ``" "`` followed by the first digit.

    Returns:
        ``({digit: probability}, None)``, or ``(None, reason)`` for a reply of another form.
    """
    if not reply:
        return None, "empty reply"
    if reply[0][0] != " " or len(reply) < 2:
        return None, f"reply {[token for token, _ in reply]!r}"
    top = reply[1][1]
    return {d: _mass(top, lambda t, d=d: t == d) for d in DIGITS}, None


def parse_after_one(reply: Reply) -> Tuple[float, float]:
    """Read from the 1-token reply to request 2 how a leading "1" continues.

    Returns:
        ``(p_ten, p_one)``: the probability of "0" (the score is 10) and of any token that ends
        the number (the score is 1). Other continuations ("11", "1.5") are ignored.
    """
    top = reply[0][1] if reply else []
    p_ten = _mass(top, lambda t: t == "0")
    p_one = _mass(top, lambda t: not (t[:1].isdigit() or t[:1] == "."))
    return p_ten, p_one


def expected_score(
    first_digit: Dict[str, float], after_one: Optional[Tuple[float, float]] = None
) -> Optional[float]:
    """Expected score ``E[s]`` over ``s = 1..10``.

    Args:
        first_digit: ``p(d)`` of the first digit, from :func:`parse_first_digit`.
        after_one: ``(p_ten, p_one)`` from :func:`parse_after_one`; without it a leading "1"
            counts as the score 1.

    Returns:
        ``E[s]``, or ``None`` when no digit has any probability.
    """
    dist = [0.0] * 10
    for d in DIGITS:
        dist[int(d) - 1] = first_digit[d]
    if after_one is not None:
        p_ten, p_one = after_one
        z = p_ten + p_one
        if z > 0:
            dist[0], dist[9] = first_digit["1"] * p_one / z, first_digit["1"] * p_ten / z
    z = sum(dist)
    if not z > 0:
        return None
    dist = [p / z for p in dist]
    return sum((i + 1) * p for i, p in enumerate(dist))


class ProbScore(PointwiseRewardModel):
    """ProbScore reward in ``[0.1, 1]``; see the module docstring."""

    def __init__(self, config: RewardArguments, accelerator: Optional[Accelerator]):
        super().__init__(config, accelerator)
        self.server_url_file = getattr(config, "server_url_file", None)
        self.base_url = self._normalize(
            getattr(config, "server_url", None) or self._read_url_file()
        )
        self.api_key = getattr(config, "api_key", "") or "EMPTY"
        self.model_name = getattr(config, "model_name", "Qwen/Qwen3.5-9B")
        self.max_concurrent_requests = int(getattr(config, "max_concurrent_requests", 128))
        self.max_wait_s = float(getattr(config, "max_wait_s", 1800))
        self.jpeg_quality = int(getattr(config, "jpeg_quality", 85))
        self.client: Optional[AsyncOpenAI] = None
        self._clients: List[AsyncOpenAI] = []
        logger.info(
            f"Initialized ProbScore with server: {self.base_url}, model: {self.model_name}, "
            f"jpeg_quality: {self.jpeg_quality}, concurrency: {self.max_concurrent_requests}"
        )

    @staticmethod
    def _normalize(url: Optional[str]) -> str:
        if not url:
            raise ValueError("ProbScore needs server_url or server_url_file")
        url = url.strip()
        return url if url.endswith("/v1") else f"{url.rstrip('/')}/v1"

    def _read_url_file(self) -> Optional[str]:
        if self.server_url_file and os.path.isfile(self.server_url_file):
            with open(self.server_url_file) as f:
                return f.read().strip() or None
        return None

    def _make_client(self) -> AsyncOpenAI:
        client = AsyncOpenAI(
            base_url=self.base_url, api_key=self.api_key, max_retries=0, timeout=600
        )
        self._clients.append(client)
        return client

    def _refresh_url(self) -> None:
        """Switch to the URL in ``server_url_file`` if the server has moved."""
        url = self._read_url_file()
        if url and self._normalize(url) != self.base_url:
            logger.warning(f"Reward server moved: {self.base_url} -> {self._normalize(url)}")
            self.base_url = self._normalize(url)
            self.client = self._make_client()

    async def _request(self, messages: list, max_tokens: int) -> Reply:
        """Continue the pre-filled reply greedily and return its tokens with their log-probs.

        A failing request (server restart, overload) is retried with exponential back-off, picking
        up a new server URL in between, until it has been failing for ``max_wait_s`` seconds.
        """
        kwargs = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": TOP_LOGPROBS,
            "extra_body": {
                "chat_template_kwargs": {"enable_thinking": False},
                "add_generation_prompt": False,
                "continue_final_message": True,
            },
        }
        t0, attempt = time.time(), 0
        while True:
            try:
                response = await self.client.chat.completions.create(**kwargs)
                lp = response.choices[0].logprobs
                if lp is None or not lp.content:
                    raise RuntimeError("server returned no logprobs")
                return [
                    (e.token, [(t.token, t.logprob) for t in (e.top_logprobs or [])])
                    for e in lp.content
                ]
            except Exception as e:
                attempt += 1
                if time.time() - t0 > self.max_wait_s:
                    raise RuntimeError(
                        f"ProbScore: reward server failing for {self.max_wait_s:.0f}s: {e}"
                    )
                if attempt in (1, 5) or attempt % 20 == 0:
                    logger.warning(
                        f"ProbScore request failed (attempt {attempt}): {type(e).__name__}: {e}"
                    )
                await asyncio.sleep(min(60.0, 2.0 ** min(attempt, 6)))
                self._refresh_url()

    async def _score(self, prompt: str, image_uri: str) -> Tuple[float, Optional[str]]:
        """Score one image: ``(reward, None)``, or ``(fallback reward, reason)`` if unparsable."""
        first_digit, problem = parse_first_digit(
            await self._request(build_messages(image_uri, prompt, PREFILL), max_tokens=2)
        )
        score = None
        if first_digit is not None:
            after_one = None
            if first_digit["1"] >= P1_MIN:
                after_one = parse_after_one(
                    await self._request(
                        build_messages(image_uri, prompt, PREFILL + " 1"), max_tokens=1
                    )
                )
            score = expected_score(first_digit, after_one)
            if score is None:
                problem = "no score digit among the top log-probs"
        if score is None:
            return FALLBACK_SCORE / 10.0, problem
        return score / 10.0, None

    async def _score_batch(
        self, prompts: List[str], images: List[Image.Image]
    ) -> List[Tuple[float, Optional[str]]]:
        # Every call runs in a fresh event loop (asyncio.run), and pooled HTTP connections cannot
        # be reused across loops, so each call gets its own client(s), closed at the end.
        self._clients = []
        self.client = self._make_client()
        semaphore = asyncio.Semaphore(self.max_concurrent_requests)

        async def bounded(prompt: str, image: Image.Image) -> Tuple[float, Optional[str]]:
            async with semaphore:
                return await self._score(prompt, jpeg_data_uri(image, self.jpeg_quality))

        try:
            return list(await asyncio.gather(*[bounded(p, im) for p, im in zip(prompts, images)]))
        finally:
            for client in self._clients:
                await client.close()
            self._clients, self.client = [], None

    @torch.no_grad()
    def __call__(
        self,
        prompt: List[str],
        image: List[Image.Image],
    ) -> RewardModelOutput:
        """Score a batch of generated images against their prompts."""
        if len(prompt) != len(image):
            raise ValueError(f"Batch size mismatch: {len(prompt)} prompts vs {len(image)} images.")
        results = asyncio.run(self._score_batch(list(prompt), list(image)))
        scores = [reward for reward, _ in results]
        problems = [problem for _, problem in results if problem is not None]
        if problems:
            logger.warning(
                f"ProbScore: {len(problems)} of {len(results)} replies not of the expected form, "
                f"fallback reward used: {problems[:3]}"
            )
        return RewardModelOutput(
            rewards=torch.tensor(scores, dtype=torch.float32, device=self.device)
        )
