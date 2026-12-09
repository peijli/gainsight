#! /usr/bin/env python3
# -*- coding: utf-8 -*-

# Copyright 2025 Peijing Li and Stanford University
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Importing Nsight Compute Python API
import os
import sys


def import_ncu_report():
    """Import and return the NCU report module.

    Attempts to import the `ncu_report` module from `PYTHONPATH` first, then
    from known locations (Docker container or local Conda environment).

    Args:
        None

    Returns:
        module: The imported `ncu_report` module.

    Raises:
        ImportError: If the `ncu_report` module cannot be found.
    """
    # Use ncu_report directly if it is already importable, e.g. because
    # <nsight-compute>/extras/python is on PYTHONPATH (needed with uv's .venv)
    try:
        import ncu_report  # type: ignore
        return ncu_report
    except ImportError:
        pass

    # Docker NCU import path
    # get NCU version from NCU_VERSION environment variable
    ncu_version = os.environ.get('NCU_VERSION', '2024.3.2')
    # docker_ncu_python = "/opt/nvidia/nsight-compute/2025.1.0/extras/python"
    docker_ncu_python = os.path.join("/opt", "nvidia", "nsight-compute",
                                        ncu_version, "extras", "python")
    docker_ncu_report_path = os.path.join(docker_ncu_python, "ncu_report.py")

    # Server NCU import path
    # Get the CONDA_PREFIX environment variable
    conda_prefix = os.environ.get('CONDA_PREFIX', '')
    local_ncu = os.path.join(conda_prefix, 'nsight-compute',
                             '2022.3.0', 'extras', 'python')
    local_ncu_report_path = os.path.join(local_ncu, "ncu_report.py")

    # Check if the ncu_report module is available
    if os.path.exists(docker_ncu_report_path):
        # Import the module
        sys.path.append(docker_ncu_python)
        import ncu_report  # type: ignore
    elif os.path.exists(local_ncu_report_path):
        # Import the module
        sys.path.append(local_ncu)
        import ncu_report  # type: ignore
    else:
        raise ImportError("ncu_report module not found")

    return ncu_report


# For backwards compatibility, import the module at the module level
try:
    ncu_report = import_ncu_report()
except ImportError as e:
    print(f"Warning: {e}")
