#!/bin/bash -l
#SBATCH -D /users/sgmcart3/volatile4/pysmc/papers/parallel_mcmc
#SBATCH -J stan_test_suite
#SBATCH --export=ALL
#SBATCH --array=1-240
#SBATCH -n 32
#SBATCH -t 1:00:00
#SBATCH --mail-user=m.j.carter2@liverpool.ac.uk
#SBATCH --mail-type=ALL
#SBATCH -p bighyp,nodes,course
#SBATCH -o ./slurm_out/slurm-%A_%a.out
#SBATCH --exclusive

module load compilers/gcc/9.3.0
module load mpi/openmpi/4.1.1/gcc-9.3.0
module load apps/anaconda3/5.2.0-python37

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

source activate /users/sgmcart3/volatile4/pysmc_env

srun $(head -n $SLURM_ARRAY_TASK_ID ./experiments.txt | tail -n 1)