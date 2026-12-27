"""Repository paths used by every script.

DATA: folder with the HAI files (layout in README.md); override with the environment variable HAI_DATA.
RESULTS: generated result files. FIGURES: generated figures. CODE: this folder.
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CODE = str(REPO / 'code')
DATA = os.environ.get('HAI_DATA', str(REPO / 'data'))
RESULTS = str(REPO / 'results')
FIGURES = str(REPO / 'figures')
for _d in (RESULTS, FIGURES):
    os.makedirs(_d, exist_ok=True)
