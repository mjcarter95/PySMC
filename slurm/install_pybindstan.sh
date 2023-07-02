#!/bin/bash

#SBATCH -D ../
#SBATCH --export=ALL
#SBATCH -J install_pybindstan
#SBATCH -p bighyp,nodes
#SBATCH -t 0-01:00:00

NUM_CORES=${SLURM_NTASKS:-1}

module load compilers/gcc/9.3.0
module load mpi/openmpi/4.1.1/gcc-9.3.0
module load apps/anaconda3/5.2.0-python37

echo --Changing to volatile storage
cd /users/$USER/
pwd

echo --Removing previous installs
python3 -m pip uninstall -y pybindstan
rm -rf PyBindStan

echo --Cloning and building PyBindStan
git clone https://github.com/mjcarter95/PyBindStan.git
cd ./PyBindStan
make -j $NUM_CORES
echo

echo --Installing PyBindStan
python3 -m pip install --user -e .
echo

echo --Done