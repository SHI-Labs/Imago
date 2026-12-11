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

"""Build the SDE scheduler that replaces a pipeline's scheduler."""

from diffusers.schedulers.scheduling_utils import SchedulerMixin

from ..hparams import SchedulerArguments
from ..utils.logger_utils import setup_logger
from .abc import SDESchedulerMixin
from .registry import get_sde_scheduler_class

logger = setup_logger(__name__)


def load_scheduler(
    pipeline_scheduler: SchedulerMixin,
    scheduler_args: SchedulerArguments,
) -> SDESchedulerMixin:
    """Create the SDE counterpart of a pipeline scheduler.

    The new scheduler keeps the pipeline scheduler's configuration and adds the rollout settings.

    Args:
        pipeline_scheduler: Scheduler of the loaded ``diffusers`` pipeline.
        scheduler_args: Rollout settings (``scheduler`` section of the training config).

    Returns:
        The SDE scheduler.
    """
    sde_class = get_sde_scheduler_class(pipeline_scheduler)

    base_config = dict(pipeline_scheduler.config)
    base_config.update(scheduler_args.to_dict())

    scheduler = sde_class(**base_config)
    logger.info(f"Loaded SDE scheduler: {sde_class.__name__}")
    return scheduler
