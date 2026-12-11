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

"""Create the logging backend of a run."""

from typing import Optional

from .abc import Logger
from .registry import get_logger_class


def load_logger(config) -> Optional[Logger]:
    """Instantiate the backend selected by ``config.log_args.logging_backend``.

    Returns:
        The logger, or ``None`` when the backend is ``"none"`` (console output only).

    Raises:
        ImportError: If the backend cannot be loaded.
    """
    logger_class = get_logger_class(config.log_args.logging_backend)
    if logger_class is None:
        return None
    return logger_class(config=config)
