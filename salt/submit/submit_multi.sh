#!/bin/bash

# List of config files or suffixes
CONFIG_LIST=(
    GN3V00_MoG_Final.yaml
)

# Loop over each config
for CONFIG_FILE in "${CONFIG_LIST[@]}"; do
    JOB_NAME=$(basename "$CONFIG_FILE" .yaml)
    
    sbatch --job-name="$JOB_NAME" <<EOF
#!/bin/bash
#SBATCH --job-name=$JOB_NAME
#SBATCH -p GPU
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=80G
#SBATCH --time=4-00:00:00
#SBATCH --output=/home/xucabvsr/salt/salt/submit/out/slurm-%j.%x.out

export OMP_NUM_THREADS=1

echo "Hostname: \$(hostname)"
echo "CPU count: \$(nproc)"

cd /home/xucabvsr/salt || { echo "Failed to move to workdir"; exit 1; }
source setup/setup_conda.sh
conda activate salt
source setup/install.sh

which salt || { echo "'salt' command not found in PATH"; exit 1; }

echo "Running training for $CONFIG_FILE"
srun salt fit \
    --config /home/xucabvsr/salt/logs/GN3V00_MoG_Final_3/config.yaml \
    --ckpt_path /home/xucabvsr/salt/logs/GN3V00_MoG_Final_3/ckpts/epoch=001-val_loss=0.59862.ckpt \
    --trainer.max_epochs 30 \
    --log_suffix Final_3_Continued \
    --force
EOF

done