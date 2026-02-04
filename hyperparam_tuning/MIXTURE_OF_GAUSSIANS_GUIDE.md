# MixtureOfGaussians Hyperparameter Tuning Guide

This guide focuses specifically on tuning the MixtureOfGaussians task parameters in SALT.

## 🎯 MixtureOfGaussians Parameters

The MixtureOfGaussians task has several key parameters that can be tuned:

### Core Parameters
- **`m`**: Number of Gaussians in the mixture (typically 2-5)
- **`ordering_loss_penalty`**: Weight for ordering constraint loss (0.01-1.0)
- **`var_reg_penalty`**: Weight for variance regularization (0.001-0.1)
- **`weight_reg_penalty`**: Weight for mixture weight regularization (0.0-0.1)
- **`weight_entropy_penalty`**: Weight for mixture weight entropy penalty (0.001-0.1)

## 🚀 Quick Start

### Basic MixtureOfGaussians Tuning

```bash
cd /home/xucabvsr/salt/hyperparam_tuning

# Tune only MixtureOfGaussians parameters
python simple_bayesian_opt.py \
    --config ../salt/configs/GN3v01/GN3V00_BLL_Uncertain_2_Gauss.yaml \
    --trials 20 \
    --max-epochs 10 \
    --num-train 1000000 \
    --m-bounds 2 5 \
    --ordering-loss-bounds 0.01 1.0 \
    --var-reg-bounds 0.001 0.1 \
    --weight-reg-bounds 0.0 0.1 \
    --weight-entropy-bounds 0.001 0.1
```

### Comprehensive Tuning (All Parameters)

```bash
# Tune both general and MixtureOfGaussians parameters
python simple_bayesian_opt.py \
    --config ../salt/configs/GN3v01/GN3V00_BLL_Uncertain_2_Gauss.yaml \
    --trials 30 \
    --max-epochs 15 \
    --num-train 2000000 \
    --lr-bounds 1e-5 1e-2 \
    --batch-size-bounds 256 2048 \
    --weight-decay-bounds 1e-6 1e-3 \
    --alpha-bounds 0.1 0.9 \
    --m-bounds 2 5 \
    --ordering-loss-bounds 0.01 1.0 \
    --var-reg-bounds 0.001 0.1 \
    --weight-reg-bounds 0.0 0.1 \
    --weight-entropy-bounds 0.001 0.1
```

## 📊 Parameter Impact

### `m` (Number of Gaussians)
- **Range**: 2-5 (typically)
- **Impact**: More Gaussians = more complex uncertainty modeling
- **Trade-off**: More Gaussians = more parameters = harder to train
- **Recommendation**: Start with 2-3, increase if needed

### `ordering_loss_penalty`
- **Range**: 0.01-1.0
- **Impact**: Ensures Gaussians are ordered by mean
- **Effect**: Higher values = stronger ordering constraint
- **Default**: 0.1

### `var_reg_penalty`
- **Range**: 0.001-0.1
- **Impact**: Prevents variance collapse
- **Effect**: Higher values = more regularized variances
- **Default**: 0.001

### `weight_reg_penalty`
- **Range**: 0.0-0.1
- **Impact**: Regularizes mixture weights
- **Effect**: Higher values = more uniform weights
- **Default**: 0.0

### `weight_entropy_penalty`
- **Range**: 0.001-0.1
- **Impact**: Encourages diverse mixture components
- **Effect**: Higher values = more balanced weights
- **Default**: 0.001

## 🔧 Parameter Bounds Recommendations

### Conservative Bounds (Quick Testing)
```bash
--m-bounds 2 3 \
--ordering-loss-bounds 0.01 0.1 \
--var-reg-bounds 0.001 0.01 \
--weight-reg-bounds 0.0 0.01 \
--weight-entropy-bounds 0.001 0.01
```

### Wide Bounds (Comprehensive Search)
```bash
--m-bounds 2 6 \
--ordering-loss-bounds 0.001 2.0 \
--var-reg-bounds 0.0001 0.5 \
--weight-reg-bounds 0.0 0.5 \
--weight-entropy-bounds 0.0001 0.5
```

### Focused Bounds (Based on Literature)
```bash
--m-bounds 2 4 \
--ordering-loss-bounds 0.05 0.5 \
--var-reg-bounds 0.005 0.05 \
--weight-reg-bounds 0.0 0.05 \
--weight-entropy-bounds 0.005 0.05
```

## 📈 Expected Results

### Typical Best Configurations
Based on common patterns in uncertainty quantification:

```yaml
# Conservative configuration
m: 2
ordering_loss_penalty: 0.1
var_reg_penalty: 0.001
weight_reg_penalty: 0.0
weight_entropy_penalty: 0.001

# Balanced configuration
m: 3
ordering_loss_penalty: 0.05
var_reg_penalty: 0.01
weight_reg_penalty: 0.01
weight_entropy_penalty: 0.01

# Aggressive configuration
m: 4
ordering_loss_penalty: 0.2
var_reg_penalty: 0.05
weight_reg_penalty: 0.05
weight_entropy_penalty: 0.05
```

## 🎯 Optimization Strategy

### Phase 1: Quick Exploration (5-10 trials)
```bash
python simple_bayesian_opt.py \
    --config ../salt/configs/GN3v01/GN3V00_BLL_Uncertain_2_Gauss.yaml \
    --trials 10 \
    --max-epochs 5 \
    --num-train 500000 \
    --m-bounds 2 4 \
    --ordering-loss-bounds 0.01 0.5 \
    --var-reg-bounds 0.001 0.05 \
    --weight-reg-bounds 0.0 0.05 \
    --weight-entropy-bounds 0.001 0.05
```

### Phase 2: Refined Search (20-30 trials)
```bash
# Use results from Phase 1 to narrow bounds
python simple_bayesian_opt.py \
    --config ../salt/configs/GN3v01/GN3V00_BLL_Uncertain_2_Gauss.yaml \
    --trials 25 \
    --max-epochs 10 \
    --num-train 1000000 \
    --m-bounds 2 3 \
    --ordering-loss-bounds 0.05 0.2 \
    --var-reg-bounds 0.005 0.02 \
    --weight-reg-bounds 0.0 0.02 \
    --weight-entropy-bounds 0.005 0.02
```

## 🔍 Monitoring and Analysis

### Key Metrics to Watch
1. **Validation Loss**: Overall model performance
2. **Uncertainty Calibration**: How well uncertainties match reality
3. **Component Diversity**: Are all Gaussians contributing?
4. **Training Stability**: No NaN losses or diverging parameters

### Analysis Commands
```bash
# Analyze results
python analyze_results.py --log-dir ../logs

# Check specific MixtureOfGaussians metrics
grep -r "m:" ../logs/
grep -r "ordering_loss_penalty:" ../logs/
grep -r "var_reg_penalty:" ../logs/
```

## 🚨 Common Issues and Solutions

### Issue: Variance Collapse
**Symptoms**: One Gaussian dominates, others have zero weight
**Solution**: Increase `var_reg_penalty` and `weight_entropy_penalty`

### Issue: Poor Ordering
**Symptoms**: Gaussians not ordered by mean
**Solution**: Increase `ordering_loss_penalty`

### Issue: Overfitting
**Symptoms**: Training loss decreases but validation loss increases
**Solution**: Increase `weight_reg_penalty` and reduce `m`

### Issue: Underfitting
**Symptoms**: High training and validation loss
**Solution**: Increase `m` and reduce regularization penalties

## 🏁 Best Practices

1. **Start Simple**: Begin with `m=2` and minimal regularization
2. **Monitor Training**: Watch for NaN losses or parameter divergence
3. **Validate Uncertainty**: Check that uncertainties are meaningful
4. **Iterate**: Use results to guide further exploration
5. **Document**: Keep track of what works for your specific dataset

## 📚 References

- **Mixture of Gaussians**: Standard approach for uncertainty quantification
- **Ordering Constraints**: Ensures interpretable uncertainty estimates
- **Regularization**: Prevents overfitting and numerical instability
- **Bayesian Optimization**: Efficient hyperparameter search

**Start with the basic tuning example and scale up based on your results!** 