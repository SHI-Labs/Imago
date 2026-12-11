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

"""Instantiate the model adapter selected by ``model.model_type``."""

from accelerate import Accelerator

from ..hparams import Arguments
from ..utils.logger_utils import setup_logger
from .abc import BaseAdapter
from .registry import get_model_adapter_class

logger = setup_logger(__name__)


def load_model(config: Arguments, accelerator: Accelerator) -> BaseAdapter:
    """Build the adapter for ``config.model_args.model_type``."""
    model_type = config.model_args.model_type
    logger.info(f"Loading model architecture: {model_type}...")
    adapter = get_model_adapter_class(model_type)(config=config, accelerator=accelerator)
    logger.info(f"Successfully loaded {type(adapter).__name__}")
    return adapter
