"""Use the CUDA stub package's test GPU in both the resolver and its child processes."""

import os
from pathlib import Path
from unittest import mock

from strata_control import engine_component as ec


def install_windows_probe(case, root: Path) -> None:
    if os.name != "nt":
        return
    probe_dir = root / "gpu-probe"
    probe_dir.mkdir()
    # engine_component resolves the command on PATH before starting it, including .cmd on Windows.
    # cmd treats '=' and ',' in the query as argument separators.
    (probe_dir / "nvidia-smi.cmd").write_text(
        '@echo off\n'
        'if "%~1"=="-L" (echo GPU 0: NVIDIA GeForce RTX 3090 & exit /b 0)\n'
        'if not "%~1"=="--query-gpu" exit /b 1\n'
        'if "%~2"=="compute_cap" (echo 8.6 & exit /b 0)\n'
        'if "%~2"=="driver_version" (echo 610.47 & exit /b 0)\n'
        'if "%~2"=="index" if "%~3"=="compute_cap" (echo 0, 8.6 & exit /b 0)\n'
        'if "%~2"=="memory.total" (echo 24576 MiB & exit /b 0)\n'
        'if "%~2"=="name" (echo NVIDIA GeForce RTX 3090 & exit /b 0)\n'
        'exit /b 1\n',
        encoding="ascii",
    )
    case.enterContext(mock.patch.dict(os.environ, {"PATH": str(probe_dir) + os.pathsep + os.environ.get("PATH", "")}))
    case.enterContext(mock.patch.object(ec, "_SMI_CACHE", {}))
