# PySMC on University of Liverpool HPC
**Date**: 02 July 2023

## Introduction
The following document outlines how to use PySMC to sample from Stan models in parallel on a Slurm cluster (specifically, the University of Liverpool HPC, Barkla).

## Installation
### Step 1. Load relevant modules
We will configure our environment by loading the relevant gcc, MPI and Python modules:

```
module load compilers/gcc/9.3.0
module load mpi/openmpi/4.1.1/gcc-9.3.0
module load apps/anaconda3/5.2.0-python37
```

### Step 2. Configure Python environment
Create a new Python 3.10 conda environment:

```
conda create --prefix /users/$USER/pysmc_env python=3.10
```

Install the required dependencies

```
conda install numpy autograd scipy seaborn matplotlib tqdm
```

Pip install mpi4py, BridgeStan and pysmc (YOU *MUST* USE PIP TO INSTALL MPI4PY)

```
pip install mpi4py
pip install bridgestan
pip install -e PYSMC_ROOT_DIR
```

### Step 3. Specify model to sample from
Update `examples/stan_bridgestan.py` to specify the model you wish to sample from

### Step 4. Submit to Slurm cluster
```
sbatch -n NUM_CORES sample_stan_model.sh
```