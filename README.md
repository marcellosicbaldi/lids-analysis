# LIDS analysis

![LIDS analysis figure](figures/LIDS.png)

Analysis code for the LIDS component of:

**Rhythmic characterization of extreme circadian preferences in everyday life**

Lorenzo Tonetti, Federica Giudetti, Edoardo Maria Rossi, Marcello Sicbaldi, and Vincenzo Natale.

## Repository contents

- `cosine_fit.py`: projection-based cosine fitting and LIDS fit-quality metrics.
- `main.ipynb`: reproducible notebook for loading actigraphy exports, computing LIDS, fitting cosine periods, and exporting per-subject results.
- `tests/test_cosine_fit.py`: lightweight checks for the fitting utilities.

## Data layout

Raw actigraphy workbooks are not included in this repository. To run the notebook, place the subject `.xls` or `.xlsx` files in:

```text
mattutini2026/
```

The notebook expects the input files to include these columns:

```text
Date, Time, ZCM, sdate, stime, edate, etime
```

Generated tables and figures are written to:

```text
mattutini2026/results_mattutini_2026/
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

Open `main.ipynb` in JupyterLab or VS Code and run the cells from top to bottom after adding the source workbooks.

To run the utility tests:

```bash
python -m unittest discover -s tests
```
