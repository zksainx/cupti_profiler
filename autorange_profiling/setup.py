#!/usr/bin/env python3
"""Setup script for autorange_profiling package."""

import os
import sys
from pathlib import Path
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import subprocess


class CustomBuildExt(build_ext):
    """Custom build extension to use NVCC compiler."""

    def build_extensions(self):
        # Get CUDA path
        cuda_path = os.environ.get('CUDA_INSTALL_PATH', '/usr/local/cuda')
        nvcc = os.path.join(cuda_path, 'bin', 'nvcc')

        # Check if NVCC exists
        if not os.path.exists(nvcc):
            raise RuntimeError(f"NVCC not found at {nvcc}. Please set CUDA_INSTALL_PATH environment variable.")

        # Get pybind11 includes
        try:
            import pybind11
            pybind11_includes = pybind11.get_include()
        except ImportError:
            raise RuntimeError("pybind11 is required. Install it with: pip install pybind11")

        # Get Python extension suffix
        import sysconfig
        ext_suffix = sysconfig.get_config_var('EXT_SUFFIX')

        for ext in self.extensions:
            # Build the extension using NVCC
            output_file = self.get_ext_fullpath(ext.name)
            output_dir = os.path.dirname(output_file)
            os.makedirs(output_dir, exist_ok=True)

            # Prepare NVCC command
            nvcc_cmd = [
                nvcc,
                '-shared',
                '-o', output_file,
                'src/profiler_core.cpp',
                'src/profiler_binding.cpp',
                f'-I{cuda_path}/include',
                f'-I{cuda_path}/extras/CUPTI/include',
                '-Isrc',
                f'-I{pybind11_includes}',
                f'-I{sysconfig.get_path("include")}',
                f'-L{cuda_path}/lib64',
                f'-L{cuda_path}/extras/CUPTI/lib64',
                '-lcuda',
                '-lcupti',
                '-lnvperf_host',
                '-lnvperf_target',
                '-Xcompiler', '-std=c++14,-fPIC,-O2'
            ]

            print(f"Building extension with command:")
            print(' '.join(nvcc_cmd))

            # Run NVCC
            result = subprocess.run(nvcc_cmd, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"STDOUT: {result.stdout}")
                print(f"STDERR: {result.stderr}")
                raise RuntimeError(f"Failed to build extension: {result.stderr}")

            print(f"Successfully built {output_file}")


setup(
    ext_modules=[
        Extension(
            'autorange_profiling',
            sources=[
                'src/profiler_core.cpp',
                'src/profiler_binding.cpp',
            ],
        )
    ],
    cmdclass={
        'build_ext': CustomBuildExt,
    },
    zip_safe=False,
)
