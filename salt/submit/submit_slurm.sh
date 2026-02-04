#!/bin/bash

# Job name
#SBATCH --job-name=MoG_Val

# choose the GPU queue
#SBATCH -p GPU

# requesting one node
#SBATCH --nodes=1
# Only if you really need it!
# #SBATCH --exclusive

# keep environment variables
#SBATCH --export=ALL

# (remove the "v100:" if you don't care what GPU)
#SBATCH --gres=gpu:1

# note! this needs to match --trainer.devices!
#SBATCH --ntasks-per-node=1

# number of cpus per task
# don't use this if you have exclusive access to the node
#SBATCH --cpus-per-task=6

# request enough memory
#SBATCH --mem=40G

# Change log names; %j gives job id, %x gives job name
#SBATCH --output=/home/xucabvsr/salt/salt/submit/out/slurm-%j.%x.out
# optional separate error output file
# #SBATCH --error=/home/xucabvsr/salt/salt/submit/out/slurm-%j.%x.err

# speedup (not sure if this does anything)
export OMP_NUM_THREADS=1

# print host info
echo "Hostname: $(hostname)"
echo "CPU count: $(nproc)"

# move to workdir
cd /home/xucabvsr/salt || { echo "Failed to move to workdir"; exit 1; }
echo "Moved dir, now in: ${PWD}"

# activate environment
cd /home/xucabvsr/salt
source setup/setup_conda.sh
conda activate salt
source setup/install.sh
echo "Activated environment ${CONDA_DEFAULT_ENV}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

# check if salt is in PATH
which salt || { echo "'salt' command not found in PATH"; exit 1; }

# run the training
echo "Running training script..."
srun salt test -c /home/xucabvsr/salt/logs/GN3V00_MoG_mixture_var_1/config.yaml --data.test_file /home/xzcapwsl/phd/datasets/atlas/gn3/upp_outs/lowstat_flow/output/pp_output_test_ttbar.h5 --epistemic-sampling