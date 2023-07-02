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

### Step 2. Install PyBindStan
Download, build and install PyBindStan with the following:

```
git clone https://github.com/mjcarter95/PyBindStan
cd PyBindStan
make -j 4
python3 -m pip install --user -e .
```

OR

Submit `install_pybindstan.sh` to the compute nodes:

```
sbatch -n 40 ./install_pybindstan.sh
```


### Step 3. Install PySMC
```
git clone https://github.com/mjcarter95/PySMC
cd PySMC
python3 -m pip install --user -e .
```

## Sampling
Modify `model_name` in `sample_stan_model.py` to be the name of the Stan model you wish to sample from, then, submit `sample_stan_model.sh` to the computer nodes:

```
sbatch -n 40 ./sample_stan_model.sh
```

To test scaling, this script will iterate over {n=1, ..., n=40} in powers of two, sampling from the Stan model using this number of ranks.