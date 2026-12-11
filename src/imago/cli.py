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

"""``imago-train``: launch a training run described by a YAML config.

A single process is started directly; several processes, on one node or on several, are started
through ``accelerate launch``. The launcher settings are resolved in the order
command line > environment (multi-node only) > YAML config.
"""

import argparse
import logging
import os
import re
import signal
import subprocess
import sys

import torch
import yaml

logging.basicConfig(
    level=logging.INFO, format="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s"
)
logger = logging.getLogger(__name__)


# Environment variables that describe a multi-node job, under the names used by different
# cluster schedulers (the first one that is set wins).
_ENV_VAR_MAPPINGS = {
    "master_ip": ["MASTER_IP", "MASTER_ADDR", "CHIEF_IP"],
    "master_port": ["MASTER_PORT"],
    "machine_rank": ["MACHINE_RANK", "NODE_RANK", "INDEX"],
    "num_machines": ["NUM_MACHINES", "NUM_NODES", "HOST_NUM"],
    "gpus_per_node": ["GPUS_PER_NODE", "HOST_GPU_NUM"],
}


def _env_lookup(key: str) -> str | None:
    """Return the first non-empty environment variable mapped to ``key``."""
    for env_name in _ENV_VAR_MAPPINGS.get(key, []):
        val = os.environ.get(env_name)
        if val is not None and val != "":
            return val
    return None


def _first_slurm_host(nodelist: str) -> str:
    """First host of a Slurm node list such as ``gpu[03-05,09],cpu1``."""
    try:
        hosts = subprocess.run(
            ["scontrol", "show", "hostnames", nodelist],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.split()
        if hosts:
            return hosts[0]
    except (OSError, subprocess.SubprocessError):
        pass
    # Without scontrol: expand the first entry of the list by hand.
    prefix, ranges, suffix = re.match(r"([^,\[]*)(?:\[([^\]]*)\])?([^,]*)", nodelist).groups()
    if ranges is None:
        return prefix
    return f"{prefix}{re.split('[,-]', ranges)[0]}{suffix}"


def resolve_slurm_env() -> dict:
    """Launcher settings of a multi-node Slurm job step, or an empty dict outside one.

    ``srun --ntasks-per-node=1 imago-train <config>`` starts this launcher once on every node of
    the step. The first node of the step is the main node, and ``SLURM_NODEID`` numbers the
    nodes from zero.
    """
    num_nodes = os.environ.get("SLURM_STEP_NUM_NODES")
    nodelist = os.environ.get("SLURM_STEP_NODELIST")
    node_id = os.environ.get("SLURM_NODEID")
    if not num_nodes or not nodelist or not node_id or int(num_nodes) <= 1:
        return {}
    num_tasks = os.environ.get("SLURM_STEP_NUM_TASKS")
    if num_tasks and int(num_tasks) != int(num_nodes):
        logger.error(
            f"The Slurm step runs {num_tasks} tasks on {num_nodes} nodes, but imago-train must "
            "be started once per node: it starts one process per GPU itself. "
            "Use `srun --ntasks-per-node=1`."
        )
        sys.exit(1)
    return {
        "main_process_ip": _first_slurm_host(nodelist),
        "num_machines": int(num_nodes),
        "machine_rank": int(node_id),
    }


def resolve_multinode_env() -> dict:
    """Read the multi-node launcher settings from the environment.

    Explicit variables (a master node and more than one machine, see ``_ENV_VAR_MAPPINGS``)
    come first, then a multi-node Slurm step. Returns an empty dict for a single-node run.
    """
    master_ip = _env_lookup("master_ip")
    num_machines_str = _env_lookup("num_machines")
    if master_ip and num_machines_str and int(num_machines_str) > 1:
        num_machines = int(num_machines_str)
        env_config = {
            "main_process_ip": master_ip,
            "num_machines": num_machines,
        }
        rank_str = _env_lookup("machine_rank")
        if rank_str is not None:
            env_config["machine_rank"] = int(rank_str)
    else:
        env_config = resolve_slurm_env()
        if not env_config:
            return {}
        num_machines = env_config["num_machines"]

    port_str = _env_lookup("master_port")
    if port_str is not None:
        env_config["main_process_port"] = int(port_str)
    gpus_str = _env_lookup("gpus_per_node")
    if gpus_str is not None:
        env_config["num_processes"] = num_machines * int(gpus_str)
    return env_config


def apply_runtime_defaults() -> None:
    """Environment defaults for the training processes; a value that is already set wins.

    ``expandable_segments`` lets the CUDA allocator grow its segments instead of holding
    fragmented blocks. The released models were trained with it, and without it the fp32 master
    weights, optimizer state, EMA and reference weights leave too little room on an 80 GB GPU.
    """
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def get_gpu_count() -> int:
    """Number of GPUs visible on this node."""
    try:
        return torch.cuda.device_count()
    except RuntimeError:
        return 0


def parse_args():
    """Parse the command line."""
    parser = argparse.ArgumentParser(description="Imago launcher")
    parser.add_argument("config", type=str, help="Path to YAML config")
    parser.add_argument(
        "--num_processes",
        type=int,
        default=None,
        help="Total number of processes (overrides YAML and env)",
    )
    parser.add_argument("--num_machines", type=int, default=None, help="Number of nodes")
    parser.add_argument("--machine_rank", type=int, default=None, help="Rank of the current node")
    parser.add_argument(
        "--main_process_ip", type=str, default=None, help="IP address of the master node"
    )
    parser.add_argument(
        "--main_process_port", type=int, default=None, help="Port of the master node"
    )
    return parser.parse_args()


def train_cli():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    config_file = config.get("config_file")

    env_overrides = resolve_multinode_env()
    if env_overrides:
        logger.info(f"Detected multi-node environment variables: {env_overrides}")

    def _resolve(key: str, default=None):
        """Value of a launcher setting: command line > environment > YAML config > default."""
        cli_val = getattr(args, key, None)
        if cli_val is not None:
            return cli_val
        if key in env_overrides:
            return env_overrides[key]
        if config.get(key) is not None:
            return config[key]
        return default

    gpu_count = get_gpu_count()
    num_machines = _resolve("num_machines", 1)
    machine_rank = _resolve("machine_rank", 0)
    main_process_ip = _resolve("main_process_ip")
    main_process_port = _resolve("main_process_port", 29500)

    # Without an explicit process count, use every GPU of every node.
    num_procs = _resolve("num_processes")
    if num_procs is None:
        num_procs = max(1, num_machines * gpu_count) if gpu_count > 0 else 1

    if num_procs > gpu_count * max(num_machines, 1) and gpu_count > 0:
        logger.warning(
            f"Requested {num_procs} processes but {num_machines} node(s) x "
            f"{gpu_count} GPU(s)/node = {num_machines * gpu_count} GPUs available."
        )

    # LOCAL_RANK is set for every worker that a distributed launcher (torchrun, accelerate)
    # starts, so its presence means this process already is such a worker.
    already_a_worker = os.environ.get("LOCAL_RANK") is not None
    if already_a_worker or num_procs <= 1:
        if not already_a_worker:
            # Some cluster schedulers export a job-wide RANK / WORLD_SIZE (the index and the
            # number of the job's nodes). The single training process would read them as its
            # own rank and process count.
            for name in ("RANK", "WORLD_SIZE"):
                os.environ.pop(name, None)
        cmd = [sys.executable, "-m", "imago.train", args.config]
        logger.info(f"Direct launch: {' '.join(cmd)}")
    else:
        cmd = [
            "accelerate",
            "launch",
            "--num_processes",
            str(num_procs),
            "--num_machines",
            str(num_machines),
            "--machine_rank",
            str(machine_rank),
            "--main_process_port",
            str(main_process_port),
            "--mixed_precision",
            "bf16",
        ]

        if num_machines > 1:
            if not main_process_ip:
                logger.error(
                    f"main_process_ip is required for multi-node training. "
                    f"Provide it via one of:\n"
                    f"  1. Environment variable: {', '.join(_ENV_VAR_MAPPINGS['master_ip'])}\n"
                    f"  2. CLI argument: --main_process_ip <ip>\n"
                    f"  3. `main_process_ip` in the YAML config"
                )
                sys.exit(1)
            cmd.extend(["--main_process_ip", main_process_ip])

        if config_file:
            cmd.extend(["--config_file", config_file])

        cmd.extend(["-m", "imago.train", args.config])

        logger.info("=" * 60)
        logger.info("Imago Launch Configuration")
        logger.info(f"  Num machines:       {num_machines}")
        logger.info(f"  Machine rank:       {machine_rank}")
        logger.info(f"  Num processes:      {num_procs}")
        logger.info(f"  Master node:        {main_process_ip or 'localhost'}:{main_process_port}")
        logger.info(f"  Accelerate config:  {config_file or 'None (using defaults)'}")
        logger.info("=" * 60)

    apply_runtime_defaults()
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        if e.returncode in (-signal.SIGINT, 128 + signal.SIGINT):
            logger.info("Training interrupted.")
            sys.exit(128 + signal.SIGINT)
        raise
    except KeyboardInterrupt:
        logger.info("Training interrupted.")
        sys.exit(128 + signal.SIGINT)


if __name__ == "__main__":
    train_cli()
