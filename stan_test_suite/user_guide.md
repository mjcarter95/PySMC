# Stan Test Suite
**Date**: 03rd July 2023  

The following document outlines how to use PySMC to sample from the Stan test suite on Barkla.

### Step 1. Pull large scale test suite
The Stan test suite can be found [here](https://github.com/mjcarter95/Stan-Test-Suite), you can clone the repository by:

```
git clone https://github.com/mjcarter95/Stan-Test-Suite.git
cd Stan-Test-Suite
git submodule update --init --recursive
```

### Step 4. Specify SMC hyperparameter configurations
Modify the `smcs_hyperparameters` method of `sample_stan_model.py` to specify the SMC configurations you wish to test and modify `N_MC_RUNS` to set the number of Monte Carlo runs that should be used. You can filter certain combinations of hyperparametrs by spcifying them in the `filters` array.


### Step 3. Create Slurm files and submit jobs
Modify `create_stan_jobs.sh` and ensure that `USER_EMAIL` is set to your email address and that `TEST_SUITE_DIR` and `PYSMC_DIR` point to the correct directories. You can then run `python3 create_stan_jobs.sh` to create the Slurm file to submit the experiments to the compute nodes, these will be saved in `PySMC/stan_test_suite/experiments`.

After the sripts have been created, you should compile the Stan models by submitting the compile script to the compute nodes `sbatch submit_compile.sh`, following this you can submit the experiments to the compute node `sbatch submit_experiments.sh`.


### Step 5. Analyse results
Outputs for each experiment will be saved to `PySMC/stan_test_suite/results/model_name/hyperparameter_config`