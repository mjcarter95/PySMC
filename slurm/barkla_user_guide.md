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
