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

"""Resolve ``log.logging_backend`` to a logger class."""

from typing import Dict, Optional, Type

from ..utils.registry import resolve_registered_class

# Registered names -> python path of the class
_LOGGER_REGISTRY: Dict[str, str] = {
    "wandb": "imago.logger.wandb.WandbLogger",
}


def get_logger_class(identifier: Optional[str]) -> Optional[Type]:
    """Return the logger class for a backend name or a python path.

    Args:
        identifier: ``"wandb"``, the python path of a :class:`Logger` subclass
            (e.g. ``"my_package.loggers.CustomLogger"``), or ``"none"`` / ``None`` to disable
            the tracking platform.

    Returns:
        The logger class, or ``None`` when logging to a platform is disabled.

    Raises:
        ImportError: If the backend cannot be loaded.
    """
    if identifier is None or identifier.lower() == "none":
        return None
    return resolve_registered_class(
        identifier,
        _LOGGER_REGISTRY,
        component="logger backend",
        path_example="my_package.loggers.CustomLogger",
        extra_hints=("'none' to disable logging",),
    )
