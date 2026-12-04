# SRBMIM demos

This repository contains example code for the paper *A Soft Reconstruction Bayesian Matrix Inversion Method for Remote Sensing Retrieval of Inherent Optical Properties*.

## Installation

Tested with Python 3.12. Install the dependencies from the repository root.

~~~bash
python -m pip install -r requirements.txt
~~~

## Run the demos

~~~bash
python soft_iop_reconstruction.py
python residual_covariance_opt.py
~~~

| Script | Purpose |
| --- | --- |
| [soft_iop_reconstruction.py](soft_iop_reconstruction.py) | Train the soft spectral reconstruction model. |
| [residual_covariance_opt.py](residual_covariance_opt.py) | Use the bundled soft models to fit a residual precision matrix for each IOP. |

## Data and models

The Joblib files contain the demo observations, the optical coefficients of pure water, and the soft models used by the inversion demo.

## Citation and license

If you use this code in your research, please cite this repository.

Ruihao Zhang, December 2026.
