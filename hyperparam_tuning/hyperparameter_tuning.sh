#!/bin/bash

# Hyperparameter tuning script for SALT
# This script performs grid search over hyperparameters using the existing infrastructure

# Configuration
CONFIG_FILE="../salt/configs/GN2.yaml"  # Base configuration file
LOG_ROOT="/home/xucabvsr/salt/logs"
MAX_EPOCHS=10
NUM_TRAIN=1000000

# Hyperparameter ranges (modify these as needed)
LEARNING_RATES=(1e-4 5e-4 1e-3)
BATCH_SIZES=(500 1000 2000)
WEIGHT_DECAYS=(1e-5 1e-4 1e-3)
ALPHAS=(0.25 0.5 0.75)

# MixtureOfGaussians parameters
M_VALUES=(2 3 4)
ORDERING_LOSS_PENALTIES=(0.01 0.1 1.0)
VAR_REG_PENALTIES=(0.001 0.01 0.1)
WEIGHT_REG_PENALTIES=(0.0 0.01 0.1)
WEIGHT_ENTROPY_PENALTIES=(0.001 0.01 0.1)

# Function to create temporary config with modified parameters
create_temp_config() {
    local temp_config="$1"
    local learning_rate="$2"
    local batch_size="$3"
    local weight_decay="$4"
    local alpha="$5"
    local m_value="$6"
    local ordering_loss="$7"
    local var_reg="$8"
    local weight_reg="$9"
    local weight_entropy="${10}"
    
    # Copy base config
    cp "$CONFIG_FILE" "$temp_config"
    
    # Modify parameters using sed
    if [ -n "$learning_rate" ]; then
        sed -i "s/max: [0-9.e-]*/max: $learning_rate/" "$temp_config"
    fi
    
    if [ -n "$batch_size" ]; then
        sed -i "s/batch_size: [0-9]*/batch_size: $batch_size/" "$temp_config"
    fi
    
    if [ -n "$weight_decay" ]; then
        sed -i "s/weight_decay: [0-9.e-]*/weight_decay: $weight_decay/" "$temp_config"
    fi
    
    if [ -n "$alpha" ]; then
        # Add alpha parameter if it doesn't exist
        if ! grep -q "alpha:" "$temp_config"; then
            # Find the model section and add alpha
            sed -i '/^model:/a\  alpha: '"$alpha" "$temp_config"
        else
            sed -i "s/alpha: [0-9.]*/alpha: $alpha/" "$temp_config"
        fi
    fi
    
    # MixtureOfGaussians parameters
    if [ -n "$m_value" ]; then
        sed -i "s/m: [0-9]*/m: $m_value/" "$temp_config"
    fi
    
    if [ -n "$ordering_loss" ]; then
        sed -i "s/ordering_loss_penalty: [0-9.]*/ordering_loss_penalty: $ordering_loss/" "$temp_config"
    fi
    
    if [ -n "$var_reg" ]; then
        sed -i "s/var_reg_penalty: [0-9.]*/var_reg_penalty: $var_reg/" "$temp_config"
    fi
    
    if [ -n "$weight_reg" ]; then
        sed -i "s/weight_reg_penalty: [0-9.]*/weight_reg_penalty: $weight_reg/" "$temp_config"
    fi
    
    if [ -n "$weight_entropy" ]; then
        sed -i "s/weight_entropy_penalty: [0-9.]*/weight_entropy_penalty: $weight_entropy/" "$temp_config"
    fi
}

# Function to submit training job
submit_training_job() {
    local config_path="$1"
    local run_suffix="$2"
    local job_name="$3"
    
    # Create SLURM job script
    cat > "/tmp/job_${run_suffix}.sh" << EOF
#!/bin/bash
#SBATCH --job-name=${job_name}
#SBATCH -p GPU
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=80G
#SBATCH --time=2-00
#SBATCH --output=${LOG_ROOT}/%x-%j.out

export OMP_NUM_THREADS=1
cd /home/xucabvsr/salt || { echo "Failed to move to workdir"; exit 1; }
source setup/setup_conda.sh
conda activate salt
source setup/install.sh

echo "[INFO] Training hyperparameter tuning job (job: \$SLURM_JOB_ID)"
echo "[INFO] Config: $config_path"
echo "[INFO] Run suffix: $run_suffix"

srun salt fit \\
    --config "$config_path" \\
    --log_suffix "$run_suffix" \\
    --trainer.max_epochs $MAX_EPOCHS \\
    --data.num_train $NUM_TRAIN \\
    --force
EOF

    # Submit job
    local job_id=$(sbatch --parsable "/tmp/job_${run_suffix}.sh")
    echo "$job_id"
    
    # Clean up temporary job script
    rm "/tmp/job_${run_suffix}.sh"
}

# Main hyperparameter tuning loop
echo "Starting hyperparameter tuning..."
echo "Base config: $CONFIG_FILE"
echo "Learning rates: ${LEARNING_RATES[*]}"
echo "Batch sizes: ${BATCH_SIZES[*]}"
echo "Weight decays: ${WEIGHT_DECAYS[*]}"
echo "Alphas: ${ALPHAS[*]}"
echo "M values: ${M_VALUES[*]}"
echo "Ordering loss penalties: ${ORDERING_LOSS_PENALTIES[*]}"
echo "Var reg penalties: ${VAR_REG_PENALTIES[*]}"
echo "Weight reg penalties: ${WEIGHT_REG_PENALTIES[*]}"
echo "Weight entropy penalties: ${WEIGHT_ENTROPY_PENALTIES[*]}"

# Calculate total number of combinations
total_combinations=$((${#LEARNING_RATES[@]} * ${#BATCH_SIZES[@]} * ${#WEIGHT_DECAYS[@]} * ${#ALPHAS[@]} * ${#M_VALUES[@]} * ${#ORDERING_LOSS_PENALTIES[@]} * ${#VAR_REG_PENALTIES[@]} * ${#WEIGHT_REG_PENALTIES[@]} * ${#WEIGHT_ENTROPY_PENALTIES[@]}))
echo "Total combinations: $total_combinations"

# Create results tracking file
results_file="${LOG_ROOT}/hyperparameter_tuning_results.txt"
echo "Hyperparameter Tuning Results" > "$results_file"
echo "=============================" >> "$results_file"
echo "Started: $(date)" >> "$results_file"
echo "" >> "$results_file"

trial_count=0

for lr in "${LEARNING_RATES[@]}"; do
    for bs in "${BATCH_SIZES[@]}"; do
        for wd in "${WEIGHT_DECAYS[@]}"; do
            for alpha in "${ALPHAS[@]}"; do
                for m in "${M_VALUES[@]}"; do
                    for ol in "${ORDERING_LOSS_PENALTIES[@]}"; do
                        for vr in "${VAR_REG_PENALTIES[@]}"; do
                            for wr in "${WEIGHT_REG_PENALTIES[@]}"; do
                                for we in "${WEIGHT_ENTROPY_PENALTIES[@]}"; do
                                    trial_count=$((trial_count + 1))
                                    
                                    # Create unique run suffix
                                    run_suffix="hpt_lr${lr}_bs${bs}_wd${wd}_a${alpha}_m${m}_ol${ol}_vr${vr}_wr${wr}_we${we}"
                                    job_name="HPT_${trial_count}"
                                    
                                    echo "[INFO] Trial $trial_count/$total_combinations: lr=$lr, bs=$bs, wd=$wd, alpha=$alpha, m=$m, ol=$ol, vr=$vr, wr=$wr, we=$we"
                                    
                                    # Create temporary config file
                                    temp_config="/tmp/config_${run_suffix}.yaml"
                                    create_temp_config "$temp_config" "$lr" "$bs" "$wd" "$alpha" "$m" "$ol" "$vr" "$wr" "$we"
                
                # Submit training job
                job_id=$(submit_training_job "$temp_config" "$run_suffix" "$job_name")
                
                                    # Record job information
                                    echo "Trial $trial_count: lr=$lr, bs=$bs, wd=$wd, alpha=$alpha, m=$m, ol=$ol, vr=$vr, wr=$wr, we=$we -> Job $job_id" >> "$results_file"
                                    
                                    echo "[INFO] Submitted job $job_id for trial $trial_count"
                                    
                                    # Clean up temporary config
                                    rm "$temp_config"
                                    
                                    # Small delay to avoid overwhelming the scheduler
                                    sleep 1
                                done
                            done
                        done
                    done
                done
            done
        done
    done
done

echo "" >> "$results_file"
echo "Completed: $(date)" >> "$results_file"
echo "Total trials submitted: $trial_count" >> "$results_file"

echo ""
echo "Hyperparameter tuning completed!"
echo "Results tracking file: $results_file"
echo ""
echo "To monitor jobs:"
echo "  squeue -u \$USER"
echo ""
echo "To check results after completion:"
echo "  python experiments/hyperparameter_tuning.py --analyze --log-dir $LOG_ROOT" 