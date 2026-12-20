"""Reproduce the numerical companion, or verify its saved artifacts."""
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only",action="store_true")
    parser.add_argument("--notebooks",action="store_true",
                        help="Execute four notebooks: saved benchmark audit, small shape/geometry reruns, and two fresh CSV transfer fits.")
    arguments=parser.parse_args()
    if arguments.notebooks:
        from execute_notebooks import main as notebooks
        notebooks()
        return
    from verify_experiments import run as verify
    if not arguments.verify_only:
        from comparative_benchmark import run as real
        from shape_study import run as shape
        from geometric_study import run as geometry
        from inference_check import run as inference
        from application_study import run as application
        real();shape();geometry();inference();application()
    verify()


if __name__=="__main__": main()
