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

"""Base class of logging backends."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List

from ..hparams import Arguments
from .formatting import LogFormatter, LogImage


class Logger(ABC):
    """Logs metrics and sample images of a run to a tracking platform.

    A backend implements :meth:`_init_platform`, :meth:`_convert_to_platform` and
    :meth:`_log_impl`.
    """

    platform: Any

    def __init__(self, config: Arguments):
        self.config = config
        # Number of most recent log calls whose temporary image files are kept on disk, so the
        # platform can still read them after the call returned.
        self.clean_up_freq = 10
        self._pending_cleanup: List[Dict] = []
        self._init_platform()

    @abstractmethod
    def _init_platform(self) -> None:
        """Start the run on the platform."""

    def log_data(self, data: Dict[str, Any], step: int) -> None:
        """Log a dict of metrics and samples at ``step``.

        Scalars are logged as numbers; a list of samples is logged as their images, each
        captioned with its reward and prompt.
        """
        formatted_dict = LogFormatter.format_dict(data)
        final_dict = {k: self._recursive_convert(v) for k, v in formatted_dict.items()}
        if final_dict:
            self._log_impl(final_dict, step)

        if len(self._pending_cleanup) >= self.clean_up_freq:
            self._cleanup_temp_files(self._pending_cleanup.pop(0))
        self._pending_cleanup.append(formatted_dict)

    def _recursive_convert(self, value: Any) -> Any:
        """Convert a value, or every item of a list, to the platform's objects."""
        if isinstance(value, (list, tuple)):
            return [self._recursive_convert(v) for v in value if v is not None]
        return self._convert_to_platform(value)

    @staticmethod
    def _cleanup_temp_files(data: Dict) -> None:
        for value in data.values():
            for item in value if isinstance(value, (list, tuple)) else (value,):
                if isinstance(item, LogImage):
                    item.cleanup()

    @abstractmethod
    def _convert_to_platform(self, value: Any) -> Any:
        """Convert a :class:`LogImage` to the platform's image object; pass other values through."""

    @abstractmethod
    def _log_impl(self, data: Dict, step: int) -> None:
        """Send converted data to the platform."""
