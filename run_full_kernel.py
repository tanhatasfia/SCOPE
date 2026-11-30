#!/usr/bin/env python3
"""Run the existing experiment CLI with the native four-slot CUDA kernel."""

import runpy

from scope.full_kernel import install


if __name__ == "__main__":
    install()
    runpy.run_module("run", run_name="__main__")
