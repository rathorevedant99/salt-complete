# Hyperparameter Tuning for SALT

This directory contains tools for performing hyperparameter tuning in the SALT codebase without requiring additional package installations. The solution leverages the existing PyTorch Lightning infrastructure and SLURM job submission system.

## Overview

The hyperparameter tuning setup consists of three main components:

1. **Grid Search Scripts**: Generate and run multiple training jobs with different hyperparameters
2. **Results Analysis**: Analyze training logs to find the best performing configuration
3. **Configuration Management**: Manage hyperparameter search spaces and experiment settings

## Files

- `hyperparameter_tuning.py` - Python-based hyperparameter tuner with advanced features
- `hyperparameter_tuning.sh` - Bash script for simple grid search
- `bayesian_optimization.py` - Full Bayesian optimization with Gaussian Processes (requires scipy)
- `simple_bayesian_opt.py` - Simplified Bayesian optimization (recommended for most users)
- `analyze_results.py` - Script to analyze results and generate reports/plots
- `hyperparameter_config.yaml` - Template configuration file
- `README_hyperparameter_tuning.md` - This file

## Quick Start

### Option 1: Bayesian Optimization (Recommended)

**Why Bayesian Optimization?**
- **Efficient**: Finds good hyperparameters in fewer trials than grid search
- **Smart**: Learns from previous trials to suggest better parameters
- **Adaptive**: Focuses on promising regions of the search space

1. **Run Bayesian optimization**:

```bash
cd /home/xucabvsr/salt/hyperparam_tuning
python simple_bayesian_opt.py \
    --config ../salt/configs/GN2.yaml \
    --trials 20 \
    --max-epochs 10 \
    --num-train 1000000 \
    --lr-bounds 1e-5 1e-2 \
    --batch-size-bounds 256 2048 \
    --weight-decay-bounds 1e-6 1e-3 \
    --alpha-bounds 0.1 0.9
```

2. **Monitor progress**:

```bash
# Check job status
squeue -u $USER

# Check results file
tail -f ../logs/bayesian_optimization_results.json
```

3. **Analyze results** (after completion):

```bash
python analyze_results.py --log-dir ../logs
```

### Option 2: Grid Search (Traditional)

1. **Modify the hyperparameter ranges** in `hyperparameter_tuning.sh`:

```bash
# Edit these arrays to define your search space
LEARNING_RATES=(1e-4 5e-4 1e-3)
BATCH_SIZES=(500 1000 2000)
WEIGHT_DECAYS=(1e-5 1e-4 1e-3)
ALPHAS=(0.25 0.5 0.75)
```

2. **Run the hyperparameter tuning**:

```bash
cd /home/xucabvsr/salt/hyperparam_tuning
chmod +x hyperparameter_tuning.sh
./hyperparameter_tuning.sh
```

3. **Monitor progress**:

```bash
# Check job status
squeue -u $USER

# Check results file
tail -f ../logs/hyperparameter_tuning_results.txt
```

4. **Analyze results** (after all jobs complete):

```bash
python analyze_results.py --log-dir ../logs
```

### Option 3: Advanced Bayesian Optimization

For more sophisticated optimization with Gaussian Processes:

```bash
cd /home/xucabvsr/salt/hyperparam_tuning
python bayesian_optimization.py \
    --config ../salt/configs/GN2.yaml \
    --trials 30 \
    --max-epochs 10 \
    --num-train 1000000
```

## Configuration

### Hyperparameter Search Space

The most commonly tuned hyperparameters in SALT are:

- **Learning Rate** (`model.lrs_config.max`): Controls training speed and convergence
- **Batch Size** (`data.batch_size`): Affects memory usage and gradient estimates
- **Weight Decay** (`model.lrs_config.weight_decay`): Regularization strength
- **Alpha** (`model.alpha`): Loss weighting parameter for multi-task learning

### Adding New Hyperparameters

To add a new hyperparameter to tune:

1. **In the bash script** (`hyperparameter_tuning.sh`):

```bash
# Add new parameter array
NEW_PARAMS=(value1 value2 value3)

# Add to the nested loop
for new_param in "${NEW_PARAMS[@]}"; do
    # ... existing loops ...
    
    # Update run_suffix
    run_suffix="hpt_lr${lr}_bs${bs}_wd${wd}_a${alpha}_new${new_param}"
    
    # Update create_temp_config call
    create_temp_config "$temp_config" "$lr" "$bs" "$wd" "$alpha" "$new_param"
done
```

2. **Update the `create_temp_config` function** to handle the new parameter.

### Training Settings

For hyperparameter tuning, it's recommended to use:

- **Shorter training runs**: 5-15 epochs to quickly evaluate configurations
- **Subset of data**: Use `--data.num_train` to limit training samples
- **Early stopping**: Let the model stop early if it's not improving

## Results Analysis

### Automatic Analysis

The analysis script automatically:

1. **Finds training logs** in the log directory
2. **Extracts hyperparameters** from directory names
3. **Identifies best validation loss** for each configuration
4. **Generates reports and plots**

### Manual Analysis

You can also manually check results:

```bash
# Find the best validation loss
find logs -name "metrics.json" -exec grep -l "val_loss" {} \; | xargs cat | grep val_loss

# Check specific configuration
ls logs/hpt_lr0.0001_bs1000_wd1e-05_a0.5/
```

### Understanding Results

The analysis produces:

- **Text report**: `hyperparameter_analysis_report.txt`
- **Plots**: Scatter plots and heatmaps in the `plots/` directory
- **Best configuration**: Summary of the optimal hyperparameters

## Best Practices

### 1. Choose the Right Method

**For quick exploration (5-10 trials):**
```bash
# Bayesian optimization
cd /home/xucabvsr/salt/hyperparam_tuning
python simple_bayesian_opt.py \
    --config ../salt/configs/GN2.yaml \
    --trials 10 \
    --max-epochs 5
```

**For thorough search (20+ trials):**
```bash
# Bayesian optimization with more trials
cd /home/xucabvsr/salt/hyperparam_tuning
python simple_bayesian_opt.py \
    --config ../salt/configs/GN2.yaml \
    --trials 30 \
    --max-epochs 10
```

**For systematic exploration:**
```bash
# Grid search (but be aware of combinatorial explosion)
cd /home/xucabvsr/salt/hyperparam_tuning
./hyperparameter_tuning.sh
```

### 2. Start Small

Begin with a small search space to validate the setup:

```bash
# Minimal Bayesian optimization
cd /home/xucabvsr/salt/hyperparam_tuning
python simple_bayesian_opt.py \
    --config ../salt/configs/GN2.yaml \
    --trials 5 \
    --max-epochs 3
```

### 2. Use Logging

Monitor your experiments:

```bash
# Check job status
squeue -u $USER

# Monitor specific job
tail -f logs/HPT_1-*.out

# Check resource usage
scontrol show job <job_id>
```

### 3. Resource Management

- **Queue limits**: Check your SLURM queue limits
- **Memory usage**: Monitor memory consumption
- **GPU utilization**: Ensure efficient GPU usage

### 4. Result Validation

After finding the best configuration:

1. **Run a full training** with the best hyperparameters
2. **Use more epochs** (50-100) for final training
3. **Use full dataset** for best performance
4. **Validate on test set** to ensure generalization

## Troubleshooting

### Common Issues

1. **Jobs not starting**:
   ```bash
   # Check queue status
   sinfo -p GPU
   
   # Check job dependencies
   squeue -u $USER -o "%.18i %.9P %.20j %.8u %.2t %.10M %.6D %R"
   ```

2. **Config file errors**:
   ```bash
   # Validate YAML syntax
   python -c "import yaml; yaml.safe_load(open('config.yaml'))"
   ```

3. **Memory issues**:
   - Reduce batch size
   - Reduce number of workers
   - Use gradient accumulation

4. **No results found**:
   ```bash
   # Check if logs exist
   ls -la logs/
   
   # Check if metrics files exist
   find logs -name "metrics.json"
   ```

### Debug Mode

For debugging, you can run a single trial locally:

```bash
# Create a single config
cd /home/xucabvsr/salt/hyperparam_tuning
python hyperparameter_tuning.py \
    --config ../salt/configs/GN2.yaml \
    --learning-rate 1e-4 \
    --batch-size 1000 \
    --max-epochs 2 \
    --num-train 10000 \
    --no-gpu
```

## Integration with Existing Workflow

### Comet ML Integration

The existing Comet ML logging will automatically track all hyperparameter tuning experiments. You can:

1. **View experiments** in the Comet ML dashboard
2. **Compare configurations** side by side
3. **Export results** for further analysis

### Existing Scripts

The hyperparameter tuning integrates with existing scripts:

- **Checkpointing**: Best models are automatically saved
- **Prediction writing**: Predictions are saved for analysis
- **Metrics logging**: All metrics are logged to Comet ML

## Advanced Usage

### Bayesian vs Grid Search Comparison

| Method | Pros | Cons | Best For |
|--------|------|------|----------|
| **Bayesian Optimization** | Efficient, adaptive, fewer trials needed | More complex, requires understanding | Most use cases |
| **Grid Search** | Simple, systematic, predictable | Inefficient, exponential growth | Small search spaces |

### Custom Search Spaces

For more complex search spaces, modify the Bayesian optimization script:

```python
# In simple_bayesian_opt.py, add more parameters
optimizer.add_parameter('dropout', (0.1, 0.5), 'model.dropout')
optimizer.add_parameter('hidden_size', (64, 512), 'model.hidden_size')
```

Or for grid search, modify the bash script:

```bash
# Add new parameter arrays
DROPOUTS=(0.1 0.3 0.5)
HIDDEN_SIZES=(128 256 512)
```

### Parallel Execution

For faster execution, you can run multiple jobs in parallel:

```bash
# Submit jobs with different parameter ranges
cd /home/xucabvsr/salt/hyperparam_tuning
./hyperparameter_tuning.sh &
./hyperparameter_tuning_2.sh &
./hyperparameter_tuning_3.sh &
```

### Custom Metrics

To optimize for different metrics, modify the analysis script:

```python
# In analyze_results.py, change the metric
if 'val_accuracy' in key and isinstance(value, (int, float)):
    val_metric = value
    break
```

## Conclusion

This hyperparameter tuning setup provides a robust, scalable solution that integrates seamlessly with the existing SALT infrastructure. It requires no additional package installations and leverages the proven SLURM job submission system.

For questions or issues, refer to the existing documentation or contact the development team. 