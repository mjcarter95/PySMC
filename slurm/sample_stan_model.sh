#!/bin/bash

#SBATCH -D /users/sgmcart3/volatile4/pysmc/examples
#SBATCH --export=ALL
#SBATCH -J sample_stan_model
#SBATCH -p bighyp,nodes,course
#SBATCH -t 0-1:00:00

NUM_CORES=${SLURM_NTASKS:-1}

module load compilers/gcc/9.3.0
module load mpi/openmpi/4.1.1/gcc-9.3.0
module load apps/anaconda3/5.2.0-python37

module list

source activate /users/sgmcart3/volatile4/pysmc_env

# mpirun -np $NUM_CORES python3 stan_bridgestan.py

for ((i=1; i<=$NUM_CORES; i*=2))
do
    echo "--- Sampling with $i cores"
    echo
    mpirun -np $i python3 stan_bridgestan.py
    echo
done