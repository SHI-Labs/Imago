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

"""Registry of the model adapters, keyed by ``model.model_type``."""

from typing import Dict, Type

from ..utils.registry import resolve_registered_class

_MODEL_ADAPTER_REGISTRY: Dict[str, str] = {
    "sana": "imago.models.sana.sana.SanaAdapter",
    "flux2-klein": "imago.models.flux.flux2_klein.Flux2KleinAdapter",
    "z-image": "imago.models.z_image.z_image.ZImageAdapter",
    "ernie-image": "imago.models.ernie_image.ernie_image.ErnieImageAdapter",
}


def get_model_adapter_class(identifier: str) -> Type:
    """Return the adapter class for a registered model type or a ``package.module.Class`` path."""
    return resolve_registered_class(
        identifier,
        _MODEL_ADAPTER_REGISTRY,
        component="model adapter",
        path_example="my_package.models.CustomAdapter",
    )
