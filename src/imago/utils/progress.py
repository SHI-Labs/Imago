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

"""Progress bars."""

from typing import Any, Iterable, TypeVar

import tqdm as tqdm_

T = TypeVar("T")

# Training creates many short-lived progress bars. tqdm's background monitor thread is
# unnecessary for them and can contend with the training thread on tqdm's process-wide lock.
tqdm_.tqdm.monitor_interval = 0


def progress(iterable: Iterable[T], *, enabled: bool, **kwargs: Any) -> Iterable[T]:
    """Wrap an iterable with tqdm only when this process should display it."""
    if not enabled:
        return iterable
    return tqdm_.tqdm(iterable, dynamic_ncols=True, **kwargs)
