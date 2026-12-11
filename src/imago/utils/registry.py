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

"""Resolve registry names and python paths to classes."""

import importlib
from collections.abc import Mapping, Sequence
from typing import Type


def import_class(class_path: str) -> Type:
    """Import and return a class from a fully qualified python path."""
    module_path, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def resolve_registered_class(
    identifier: str,
    registry: Mapping[str, str],
    *,
    component: str,
    path_example: str,
    extra_hints: Sequence[str] = (),
) -> Type:
    """Resolve a case-insensitive registry key, or else a fully qualified class path.

    Args:
        identifier: Registered name or python path.
        registry: Registered names (lower case) mapped to python paths.
        component: What is being resolved, for the error message.
        path_example: Example python path, for the error message.
        extra_hints: Further accepted values, for the error message.

    Raises:
        ImportError: If the class cannot be imported.
    """
    class_path = registry.get(identifier.lower(), identifier)
    try:
        return import_class(class_path)
    except (ImportError, AttributeError, ValueError) as error:
        hints = [
            f"A registered {component}: {list(registry)}",
            f"A valid Python path (e.g., '{path_example}')",
            *extra_hints,
        ]
        formatted_hints = "\n".join(
            f"  {index}. {hint}" for index, hint in enumerate(hints, start=1)
        )
        raise ImportError(
            f"Could not load {component} '{identifier}'. Ensure it is either:\n"
            f"{formatted_hints}\nError: {error}"
        ) from error
