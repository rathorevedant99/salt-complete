# Hyperparameter Tuning for SALT

This directory contains all the tools for efficient hyperparameter tuning in the SALT codebase.

## 🎯 Quick Start

### Bayesian Optimization (Recommended)

```bash
cd /home/xucabvsr/salt/hyperparam_tuning

# Run Bayesian optimization (20 trials)
python simple_bayesian_opt.py \
    --config ../salt/configs/GN2.yaml \
    --trials 20 \
    --max-epochs 10 \
    --num-train 1000000

# Monitor progress
squeue -u $USER
tail -f ../logs/bayesian_optimization_results.json

# Analyze results
python analyze_results.py --log-dir ../logs
```

### Grid Search (Traditional)

```bash
cd /home/xucabvsr/salt/hyperparam_tuning

# Run grid search
chmod +x hyperparameter_tuning.sh
./hyperparameter_tuning.sh

# Monitor progress
squeue -u $USER
tail -f ../logs/hyperparameter_tuning_results.txt
```

## 📁 Files Overview

| File | Description |
|------|-------------|
| `simple_bayesian_opt.py` | **Recommended** - Simple Bayesian optimization |
| `bayesian_optimization.py` | Advanced Bayesian optimization with Gaussian Processes |
| `hyperparameter_tuning.py` | Python-based grid search |
| `hyperparameter_tuning.sh` | Bash-based grid search |
| `analyze_results.py` | Results analysis and visualization |
| `compare_methods.py` | Compare grid search vs Bayesian optimization efficiency |
| `hyperparameter_config.yaml` | Configuration template |
| `README_hyperparameter_tuning.md` | Comprehensive documentation |
| `BAYESIAN_OPTIMIZATION_GUIDE.md` | Focused Bayesian optimization guide |

## 🚀 Why Bayesian Optimization?

**Grid Search Problems:**
- 4 parameters × 3 values = **81 trials**
- Exponential growth with more parameters
- Wastes time on poor combinations

**Bayesian Optimization Benefits:**
- **10-20 trials** typically find good parameters
- **10-100x more efficient** than grid search
- **Smart learning** from previous trials

Run the comparison to see the difference:
```bash
python compare_methods.py
```

## 📊 Efficiency Comparison

| Search Space | Grid Search | Bayesian | Efficiency |
|--------------|-------------|----------|------------|
| 2 parameters | 9 trials | 10 trials | 0.9x |
| 3 parameters | 27 trials | 15 trials | 1.8x |
| 4 parameters | 81 trials | 15 trials | **5.4x** |
| 5 parameters | 243 trials | 20 trials | **12.2x** |
| 9 parameters (with MoG) | 19,683 trials | 25 trials | **787x** |

**Time Savings (1 hour per trial):**
- 4 parameters: Save **66 hours (2.7 days!)**
- 5 parameters: Save **223 hours (9.3 days!)**
- 9 parameters (with MoG): Save **19,658 hours (819 days!)**

## 🔧 Usage Examples

### Quick Testing (5 trials)
```bash
python simple_bayesian_opt.py \
    --config ../salt/configs/GN2.yaml \
    --trials 5 \
    --max-epochs 5 \
    --num-train 100000
```

### Thorough Search (50 trials)
```bash
python simple_bayesian_opt.py \
    --config ../salt/configs/GN2.yaml \
    --trials 50 \
    --max-epochs 15 \
    --num-train 2000000
```

### Custom Parameter Bounds
```bash
python simple_bayesian_opt.py \
    --config ../salt/configs/GN2.yaml \
    --trials 30 \
    --lr-bounds 1e-6 1e-3 \
    --batch-size-bounds 128 4096 \
    --weight-decay-bounds 1e-7 1e-2 \
    --alpha-bounds 0.0 1.0 \
    --m-bounds 2 5 \
    --ordering-loss-bounds 0.01 1.0 \
    --var-reg-bounds 0.001 0.1 \
    --weight-reg-bounds 0.0 0.1 \
    --weight-entropy-bounds 0.001 0.1 \
    --classification-weight 0.7 \
    --mog-weight 0.3
```

### Multi-task Evaluation
The system evaluates both tasks:
- **Classification Task** (track_type): Primary task with configurable weight
- **MixtureOfGaussians Task** (jet_pt_regression): Secondary task with configurable weight

**Default weights**: 70% classification, 30% MixtureOfGaussians
**Custom weights**: Use `--classification-weight` and `--mog-weight` arguments

## 📈 Results Analysis

After running optimization, analyze results:

```bash
# Generate plots and reports
python analyze_results.py --log-dir ../logs

# View results
cat ../logs/hyperparameter_analysis_report.txt
```

## 🔍 Troubleshooting

### Jobs Not Starting
```bash
# Check SLURM queue
sinfo -p GPU
squeue -u $USER
```

### No Results Found
```bash
# Check logs
ls -la ../logs/
find ../logs -name "metrics.json"
```

### Poor Performance
- Increase number of trials
- Widen parameter bounds
- Check validation loss logging

## 📚 Documentation

- **`README_hyperparameter_tuning.md`** - Complete guide with all options
- **`BAYESIAN_OPTIMIZATION_GUIDE.md`** - Focused Bayesian optimization guide
- **`MIXTURE_OF_GAUSSIANS_GUIDE.md`** - Specific guide for MixtureOfGaussians tuning

## 🎯 Key Features

- **Multi-task Evaluation**: Considers both classification (primary) and MixtureOfGaussians (secondary) tasks
- **Bayesian Optimization**: Efficient hyperparameter search using Gaussian Processes
- **SLURM Integration**: Automatic job submission and monitoring
- **Progress Tracking**: Real-time progress bars with detailed parameter display
- **Configurable Weights**: Control the importance of each task in multi-task evaluation

## 🏁 Next Steps

1. **Start with 20 trials** of Bayesian optimization
2. **Monitor progress** with `squeue` and result files
3. **Analyze results** to find best parameters
4. **Validate** with full training run
5. **Scale up** if needed for better results

**Start with Bayesian optimization and see the dramatic efficiency improvement!** 