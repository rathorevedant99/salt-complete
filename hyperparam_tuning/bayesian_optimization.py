#!/usr/bin/env python3
"""
Bayesian optimization for SALT hyperparameter tuning using scipy.

This script implements Bayesian optimization using Gaussian Process regression
and acquisition functions to efficiently search the hyperparameter space.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import yaml
import numpy as np
import pickle
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
import time
import shutil
from tqdm import tqdm

# Use scipy which is already available in the environment
from scipy.optimize import minimize
from scipy.spatial.distance import pdist, squareform
from scipy.linalg import solve_triangular
from scipy.stats import norm
import warnings

# Try to import scikit-learn for GP, fallback to custom implementation
try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available, using custom GP implementation")

class GaussianProcess:
    """Simple Gaussian Process implementation using scipy."""
    
    def __init__(self, kernel='rbf', noise=1e-6):
        self.kernel = kernel
        self.noise = noise
        self.X_train = None
        self.y_train = None
        self.K = None
        self.L = None
        self.alpha = None
        
    def _rbf_kernel(self, X1, X2, length_scale=1.0, signal_variance=1.0):
        """RBF kernel function."""
        length_scale = getattr(self, "_rbf_len", length_scale)
        if X1.ndim == 1:
            X1 = X1.reshape(1, -1)
        if X2.ndim == 1:
            X2 = X2.reshape(1, -1)
            
        # Compute squared distances
        sqdist = np.sum(X1**2, 1).reshape(-1, 1) + np.sum(X2**2, 1) - 2 * np.dot(X1, X2.T)
        return signal_variance * np.exp(-0.5 / length_scale**2 * sqdist)

    
    def fit(self, X, y):
        """Fit the Gaussian Process."""
        self.X_train = np.array(X)
        self.y_train = np.array(y).flatten()
        
        # Check for numerical issues in training data
        if not np.all(np.isfinite(self.y_train)):
            raise ValueError("Training targets contain NaN or infinite values")
        if not np.all(np.isfinite(self.X_train)):
            raise ValueError("Training inputs contain NaN or infinite values")
        
        # Compute kernel matrix
        self.K = self._rbf_kernel(self.X_train, self.X_train)
        self.K += self.noise * np.eye(len(self.X_train))
        
        # Cholesky decomposition for numerical stability
        try:
            self.L = np.linalg.cholesky(self.K)
        except np.linalg.LinAlgError:
            # Add jitter if matrix is not positive definite
            jitter = 1e-6
            max_jitter = 1e-3
            while jitter <= max_jitter:
                try:
                    self.K += jitter * np.eye(len(self.X_train))
                    self.L = np.linalg.cholesky(self.K)
                    break
                except np.linalg.LinAlgError:
                    jitter *= 10
            else:
                raise ValueError("Could not make kernel matrix positive definite even with large jitter")
        
        # Solve for alpha
        self.alpha = solve_triangular(self.L.T, solve_triangular(self.L, self.y_train, lower=True))
            
    def predict(self, X):
        if self.X_train is None:
            raise ValueError("GP must be fitted before prediction")
        X = np.array(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)

        K_star = self._rbf_kernel(X, self.X_train)
        mean = K_star @ self.alpha

        v = solve_triangular(self.L, K_star.T, lower=True)
        K_ss = self._rbf_kernel(X, X)
        var_mat = K_ss - v.T @ v
        var = np.clip(np.diag(var_mat), 1e-12, None) + self.noise  # add small noise
        return mean.flatten(), var


class BayesianOptimizer:
    def __init__(self, base_config_path: str, log_dir: str = "logs"):
        """
        Initialize Bayesian optimizer.
        
        Args:
            base_config_path: Path to the base configuration file
            log_dir: Directory to store logs and results
        """
        self.base_config_path = Path(base_config_path)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Load base configuration
        with open(self.base_config_path, 'r') as f:
            self.base_config = yaml.safe_load(f)
        
        # Initialize GP
        self.gp = GaussianProcess()
        self.X_observed = []
        self.y_observed = []
        self.best_value = float('inf')
        self.best_params = None
        self.minimize_loss = True  # Flag to indicate we're minimizing (True) or maximizing (False)
        
        # Parameter bounds and names
        self.param_bounds = {}
        self.param_names = []
        self.param_scales = {}  # 'log' or 'linear' for each parameter
        
    def add_parameter(self, name: str, bounds: Tuple[float, float], param_path: str, scale: str = 'auto'):
        """
        Add a parameter to optimize.
        
        Args:
            name: Parameter name
            bounds: Min and max values in linear space
            param_path: Path in config
            scale: 'log', 'linear', or 'auto' (auto-detects based on parameter name)
        """
        lo, hi = bounds
        if lo >= hi:
            raise ValueError(f"Invalid bounds for parameter '{name}': min={lo}, max={hi}. Max must be greater than min.")
        
        self.param_bounds[name] = bounds  # linear
        self.param_names.append(name)
        setattr(self, f"{name}_path", param_path)
        
        # Auto-detect scale based on parameter name
        if scale == 'auto':
            if name in ['learning_rate', 'weight_decay']:
                scale = 'log'
            else:
                scale = 'linear'
        
        self.param_scales[name] = scale
    
    def generate_config(self, params: List[float], trial_id: int) -> Path:
        """Generate configuration file with given parameters."""
        # Generate config file path
        config_name = f"{self.base_config_path.stem}_bo_trial_{trial_id:03d}.yaml"
        config_path = self.log_dir / config_name
        
        # Copy base config (this preserves all YAML anchors)
        shutil.copy2(self.base_config_path, config_path)
        
        # Apply parameter modifications using sed (like ablation scripts)
        for i, name in enumerate(self.param_names):
            value = params[i]
            
            if name in ['learning_rate', 'batch_size', 'weight_decay', 'alpha']:
                # Use CLI parameter override
                continue  # Will be handled by CLI args
            elif name == 'm':
                # Modify the m parameter in the MixtureOfGaussians task - be more specific
                subprocess.run(['sed', '-i', f's/^                m: [0-9]*/                m: {int(value)}/', str(config_path)], check=True)
            elif name == 'ordering_loss_penalty':
                # Modify the ordering_loss_penalty parameter - be more specific
                subprocess.run(['sed', '-i', f's/^                ordering_loss_penalty: [0-9.]*/                ordering_loss_penalty: {value}/', str(config_path)], check=True)
            elif name == 'var_reg_penalty':
                # Modify the var_reg_penalty parameter - be more specific
                subprocess.run(['sed', '-i', f's/^                var_reg_penalty: [0-9.]*/                var_reg_penalty: {value}/', str(config_path)], check=True)
            elif name == 'weight_reg_penalty':
                # Modify the weight_reg_penalty parameter - be more specific
                subprocess.run(['sed', '-i', f's/^                weight_reg_penalty: [0-9.]*/                weight_reg_penalty: {value}/', str(config_path)], check=True)
            elif name == 'weight_entropy_penalty':
                # Modify the weight_entropy_penalty parameter - be more specific
                subprocess.run(['sed', '-i', f's/^                weight_entropy_penalty: [0-9.]*/                weight_entropy_penalty: {value}/', str(config_path)], check=True)
            elif name == 'gamma':
                # Modify the gamma parameter in the MixtureOfGaussians task
                subprocess.run(['sed', '-i', f's/^                gamma: [0-9.]*/                gamma: {value}/', str(config_path)], check=True)
            elif name == 'dropout':
                # Modify the dropout parameter in the dense_config
                subprocess.run(['sed', '-i', f's/^                  dropout: [0-9.]*/                  dropout: {value}/', str(config_path)], check=True)
        
        # Remove any LearningRateMonitor callbacks from the config to avoid logger conflicts
        # This is a more targeted approach than disabling all callbacks
        subprocess.run(['sed', '-i', '/LearningRateMonitor/d', str(config_path)], check=False)
        
        return config_path
    
    def run_training(self, config_path: Path, max_epochs: int = 10, 
                    num_train: int = 100000, num_val: int = 100000, gpu: bool = True, params: List[float] = None, 
                    early_stopping: bool = True, patience: int = 3) -> str:
        """Run a training job using the salt CLI."""
        # Always use local execution for now - SLURM job submission from within SLURM can be problematic
        return self._run_local_job(config_path, max_epochs, num_train, num_val, gpu, params, early_stopping, patience)
    
    def _submit_slurm_job(self, config_path: Path, max_epochs: int, num_train: int, num_val: int) -> str:
        """Submit a SLURM job for training."""
        job_name = f"bo_{config_path.stem}"
        
        # Create SLURM script
        slurm_script = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH -p GPU
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=40G
#SBATCH --time=01:30:00
#SBATCH --output={self.log_dir}/%x-%j.out

export OMP_NUM_THREADS=1
cd /home/xucabvsr/salt
source setup/setup_conda.sh
conda activate salt
source setup/install.sh

echo "[INFO] Bayesian optimization training {config_path} (job: $SLURM_JOB_ID)"

srun salt fit \\
    --config {config_path} \\
    --trainer.max_epochs {max_epochs} \\
    --data.num_train {num_train} \\
    --data.num_val {num_val} \\
    --trainer.logger=False \\
    --force
"""
        
        # SLURM on temporary script
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sh', delete=False) as f:
            f.write(slurm_script)
            script_path = f.name
        
        try:
            # Submit job
            result = subprocess.run(['sbatch', '--parsable', script_path], 
                                  capture_output=True, text=True, check=True)
            job_id = result.stdout.strip()
            print(f"Submitted SLURM job {job_id} for {config_path}")
            return job_id
        finally:
            os.unlink(script_path)
    
    def _run_local_job(self, config_path: Path, max_epochs: int, num_train: int, num_val: int, gpu: bool, params: List[float] = None, early_stopping: bool = True, patience: int = 3) -> str:
        """Run training job locally with optional early stopping."""
        cmd = [
            'salt',
            'fit',
            '--config', str(config_path.absolute()),  # Use absolute path
            '--trainer.max_epochs', str(max_epochs),
            '--data.num_train', str(num_train),
            '--data.num_val', str(num_val),
            '--trainer.logger=False',
            '--force'
        ]
        
        # Fix batch size for small datasets to prevent total_steps=0 error
        if num_train <= 1000:
            # Use a small batch size for small datasets
            small_batch_size = max(1, min(32, num_train // 2))
            cmd.extend(['--data.batch_size', str(small_batch_size)])
            print(f"Debug: Using small batch size {small_batch_size} for {num_train} training samples")
        
        # Add CLI arguments for parameters that can be overridden
        if params is not None:
            for i, name in enumerate(self.param_names):
                value = params[i]
                if name == 'learning_rate':
                    # Set the max learning rate and adjust initial/end proportionally
                    # Based on your config ratio: initial=max/10, end=max/10
                    max_lr = value
                    initial_lr = max_lr / 10  # initial = 10% of max (1e-5 vs 1e-4)
                    end_lr = max_lr / 10      # end = 10% of max (1e-5 vs 1e-4)
                    cmd.extend(['--model.lrs_config.max', str(max_lr)])
                    cmd.extend(['--model.lrs_config.initial', str(initial_lr)])
                    cmd.extend(['--model.lrs_config.end', str(end_lr)])
                elif name == 'batch_size':
                    # Ensure batch size is reasonable for the number of training samples
                    original_value = value
                    batch_size = int(round(value))  # Round to nearest integer instead of truncating
                    print(f" BATCH SIZE: GP proposed {original_value:.4f}, converted to {batch_size}")
                    
                    # Set reasonable upper limits based on dataset size
                    if num_train <= 10000:
                        max_batch_size = min(1000, num_train // 2)
                    elif num_train <= 100000:
                        max_batch_size = 5000
                    elif num_train <= 1000000:
                        max_batch_size = 10000
                    else:
                        max_batch_size = 20000
                    
                    if batch_size > max_batch_size:
                        print(f"BATCH SIZE WARNING: {batch_size} too large for {num_train} samples, using {max_batch_size}")
                        batch_size = max_batch_size
                    
                    cmd.extend(['--data.batch_size', str(batch_size)])
                    print(f"FINAL BATCH SIZE: {batch_size}")
                elif name == 'weight_decay':
                    cmd.extend(['--model.lrs_config.weight_decay', str(value)])
                elif name == 'alpha':
                    cmd.extend(['--model.alpha', str(value)])
                # m, ordering_loss_penalty, var_reg_penalty, weight_reg_penalty, weight_entropy_penalty are handled by modifying the config file with sed
        
        if not gpu:
            cmd.extend(['--trainer.accelerator', 'cpu'])
        
        print(f"Running local training: {' '.join(cmd)}")
        print(f"Debug: Training with {num_train} samples")
        
        # Debug: Show batch size in command
        batch_size_in_cmd = None
        for i, arg in enumerate(cmd):
            if arg == '--data.batch_size' and i + 1 < len(cmd):
                batch_size_in_cmd = cmd[i + 1]
                break
        if batch_size_in_cmd:
            print(f"🔍 Final batch_size in command: {batch_size_in_cmd}")
        
        if early_stopping:
            print(f"Early stopping enabled with patience={patience}")
            return self._run_with_early_stopping(cmd, patience, num_train)
        else:
            # Simple approach: just run the command directly
            print(f"Running command: {' '.join(cmd)}")
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
                return_code = result.returncode
                
                print(f"Training process finished with return code {return_code}")
                
                # Check if training completed successfully by looking for success indicators in output
                output_text = result.stdout + result.stderr
                training_completed = (
                    "`Trainer.fit` stopped" in output_text or 
                    "max_epochs" in output_text or
                    return_code == 0
                )
                
                if training_completed:
                    print("Training process completed successfully")
                    return "completed"
                else:
                    print(f"Training process failed with return code {return_code}")
                    if result.stderr:
                        print(f"Error output: {result.stderr[-500:]}")  # Last 500 chars of stderr
                    return None
                    
            except subprocess.TimeoutExpired:
                print("Training process timed out")
                return None
            except Exception as e:
                print(f"Training process failed with exception: {e}")
                return None
    
    def _run_with_early_stopping(self, cmd: List[str], patience: int = 3, num_train: int = 100000) -> str:
        """Run training with early stopping by monitoring checkpoint files."""
        import subprocess
        import time
        
        # Determine checkpoint interval based on training size
        if num_train >= 10000000:  # 10M+
            checkpoint_interval = 600  # 10 minutes
            interval_str = "10 minutes"
        elif num_train >= 5000000:   # 5M+
            checkpoint_interval = 300  # 5 minutes
            interval_str = "5 minutes"
        elif num_train >= 1000000:   # 1M+
            checkpoint_interval = 60   # 1 minute
            interval_str = "1 minute"
        else:
            checkpoint_interval = 30   # 30 seconds for smaller datasets
            interval_str = "30 seconds"
        
        print(f"Starting training with early stopping (patience={patience})")
        print(f"Training in progress... (checking progress every {interval_str})")
        
        # Start the training process
        process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        # Track validation losses for THIS trial only
        val_losses = []
        best_loss = float('inf')  # Reset for each trial
        epochs_without_improvement = 0
        last_check_time = time.time()
        trial_start_time = time.time()  # Track when this trial started
        seen_checkpoints = set()  # Track which checkpoint files we've already processed
        
        while process.poll() is None:
            # Check for new checkpoints based on training size
            if time.time() - last_check_time > checkpoint_interval:
                result = self._get_latest_validation_loss(trial_start_time)
                if result is not None:
                    current_loss, checkpoint_name = result
                    
                    # Only process this checkpoint if we haven't seen it before
                    if checkpoint_name not in seen_checkpoints:
                        seen_checkpoints.add(checkpoint_name)
                        val_losses.append(current_loss)
                        print(f"  Epoch {len(val_losses)}: val_loss = {current_loss:.6f}")
                        
                        # Check for improvement
                        if current_loss < best_loss:
                            best_loss = current_loss
                            epochs_without_improvement = 0
                            print(f"    → New best loss: {best_loss:.6f}")
                        else:
                            epochs_without_improvement += 1
                            print(f"    → No improvement for {epochs_without_improvement} epochs")
                        
                        # Early stopping check
                        if epochs_without_improvement >= patience and len(val_losses) >= 3:
                            print(f"  → Early stopping: No improvement for {patience} epochs")
                            process.terminate()
                            try:
                                process.wait(timeout=30)
                            except subprocess.TimeoutExpired:
                                process.kill()
                            return "completed"
                    else:
                        print("  → No new checkpoint found, waiting...")
                else:
                    print("  → Waiting for first checkpoint...")
                
                last_check_time = time.time()
            
            time.sleep(5)  # Check every 5 seconds
        
        # Process finished normally
        return_code = process.returncode
        
        if return_code != 0:
            print(f"  → Training failed (return code {return_code})")
            return None
        else:
            print(f"  → Training completed successfully")
            return "completed"
    
    def _get_latest_validation_loss(self, start_time: float = None) -> Optional[Tuple[float, str]]:
        """Get the latest validation loss from checkpoint files."""
        # Find the most recent log directory
        log_dirs = [d for d in self.log_dir.iterdir() if d.is_dir() and d.name.startswith('GN3V00_MoG_')]
        if not log_dirs:
            return None
        
        # Use log directory that was created after start_time (or most recent if start_time is None)
        if start_time is not None:
            # Find log directories created after start_time (with some tolerance)
            recent_log_dirs = [d for d in log_dirs if d.stat().st_mtime >= start_time - 60]  # 60 second tolerance
            if recent_log_dirs:
                latest_log_dir = max(recent_log_dirs, key=lambda x: x.stat().st_mtime)
            else:
                # If no recent log dirs, fall back to most recent overall
                latest_log_dir = max(log_dirs, key=lambda x: x.stat().st_mtime)
        else:
            latest_log_dir = max(log_dirs, key=lambda x: x.stat().st_mtime)
            
        ckpt_dir = latest_log_dir / "ckpts"
        if not ckpt_dir.exists():
            return None
        
        # Checkpoint files
        ckpt_files = list(ckpt_dir.glob("*.ckpt"))
        if not ckpt_files:
            return None
        
        # Filter checkpoint files by creation time with more lenient timing
        if start_time is not None:
            # Use a more lenient time filter (30 seconds before start_time to account for timing issues)
            tolerance = 30
            ckpt_files = [f for f in ckpt_files if f.stat().st_mtime >= start_time - tolerance]
            if not ckpt_files:
                # If still no files, just use the most recent checkpoint from this log dir
                ckpt_files = list(ckpt_dir.glob("*.ckpt"))
                if not ckpt_files:
                    return None
        
        # Latest checkpoint file (by filename, which includes epoch info)
        latest_ckpt = max(ckpt_files, key=lambda x: x.name)
        
        # Validation loss from filename (support negative losses)
        import re
        match = re.search(r'val_loss=([-0-9.]+)', latest_ckpt.name)
        if match:
            val_loss_str = match.group(1).rstrip('.')
            return float(val_loss_str), latest_ckpt.name
        
        return None
    
    def _random_sample(self) -> List[float]:
        params = []
        for name in self.param_names:
            lo, hi = self.param_bounds[name]   # linear bounds
            scale = self.param_scales[name]
            
            if scale == 'log':
                lo_log, hi_log = np.log10(lo), np.log10(hi)
                x_log = random.uniform(lo_log, hi_log)
                params.append(10.0 ** x_log)
            else:  # linear
                params.append(random.uniform(lo, hi))
        return params
    
    def _normalize_params(self, params: List[float]) -> List[float]:
        """
        Normalize parameters to [0,1] based on their scale (log or linear).
        """
        out = []
        for i, name in enumerate(self.param_names):
            lo, hi = self.param_bounds[name]   # linear bounds
            scale = self.param_scales[name]
            param_val = params[i]
            
            if scale == 'log':
                lo_log, hi_log = np.log10(lo), np.log10(hi)
                if hi_log == lo_log:
                    # If log bounds are the same, just return 0.5
                    out.append(0.5)
                else:
                    x_log = np.log10(max(param_val, 1e-16))
                    out.append((x_log - lo_log) / (hi_log - lo_log))
            else:  # linear
                # Clamp to bounds and normalize
                param_val = max(min(param_val, hi), lo)
                if hi == lo:
                    # If bounds are the same, just return 0.5 (middle of [0,1])
                    out.append(0.5)
                else:
                    out.append((param_val - lo) / (hi - lo))
        return out
    
    def _prepare_loss_for_gp(self, loss_values: List[float]) -> List[float]:
        """
        Prepare loss values for Gaussian Process optimization.
        Handles negative values by shifting to positive range and ensures numerical stability.
        """
        if not loss_values:
            return loss_values
        
        # Convert to numpy array for easier manipulation
        losses = np.array(loss_values, dtype=float)
        
        # Handle any NaN or infinite values
        valid_mask = np.isfinite(losses)
        if not np.any(valid_mask):
            # All values are invalid, return zeros
            return [0.0] * len(loss_values)
        
        # Replace invalid values with the median of valid values
        if not np.all(valid_mask):
            median_loss = np.median(losses[valid_mask])
            losses[~valid_mask] = median_loss
            print(f"Warning: Replaced {np.sum(~valid_mask)} invalid loss values with median {median_loss}")
        
        min_loss = np.min(losses)
        if min_loss < 0:
            # Shift all values to be positive, with a small buffer
            shift = abs(min_loss) + 1e-6
            losses = losses + shift
            print(f"Shifted loss values by {shift:.6f} to handle negative losses")
        
        # Ensure all values are positive and finite
        losses = np.maximum(losses, 1e-12)
        
        return losses.tolist()

    def _denormalize_params(self, norm_params: List[float]) -> List[float]:
        """
        Map [0,1] back to original parameter space based on scale.
        """
        out = []
        for i, name in enumerate(self.param_names):
            lo, hi = self.param_bounds[name]   # linear bounds
            scale = self.param_scales[name]
            norm_val = norm_params[i]
            
            if scale == 'log':
                lo_log, hi_log = np.log10(lo), np.log10(hi)
                x_log = lo_log + norm_val * (hi_log - lo_log)
                out.append(10.0 ** x_log)
            else:  # linear
                out.append(lo + norm_val * (hi - lo))
        return out
    
    def _gp_acquisition(self) -> List[float]:
        if len(self.X_observed) < 2:
            return self._random_sample()

        X_norm = np.array([self._normalize_params(x) for x in self.X_observed], dtype=float)
        
        y_prepared = self._prepare_loss_for_gp(self.y_observed)
        y_arr = np.array(y_prepared, dtype=float)
        
        y_mu, y_sd = float(np.mean(y_arr)), float(np.std(y_arr) + 1e-8)
        y_norm = (y_arr - y_mu) / y_sd

        try:
            if SKLEARN_AVAILABLE:
                gp = GaussianProcessRegressor(
                    kernel=RBF(length_scale=1.0),
                    alpha=1e-4,
                    normalize_y=False,
                    random_state=42
                )
                gp.fit(X_norm, y_norm)

                def acq(x):
                    try:
                        x = x.reshape(1, -1)
                        m, s = gp.predict(x, return_std=True)
                        s = np.maximum(s, 1e-12)
                        best_f = float(np.min(y_norm))
                        xi = 0.01
                        z = (best_f - m - xi) / s
                        ei = (best_f - m - xi) * norm.cdf(z) + s * norm.pdf(z)
                        return -float(ei)
                    except Exception as e:
                        return 1e6
            else:
                self._fit_custom_gp(X_norm, y_norm)
                gp = self.gp
                def acq(x):
                    try:
                        x = x.reshape(1, -1)
                        m, v = gp.predict(x)
                        s = np.maximum(np.sqrt(v), 1e-12)
                        best_f = float(np.min(y_norm))
                        xi = 0.01
                        z = (best_f - m - xi) / s
                        ei = (best_f - m - xi) * norm.cdf(z) + s * norm.pdf(z)
                        return -float(ei)
                    except Exception as e:
                        return 1e6
        except Exception as e:
            print(f"Warning: GP fitting failed ({e}), using random sampling")
            return self._random_sample()

        bounds = [(0.0, 1.0)] * len(self.param_names)

        if not hasattr(self, "_seen"):
            self._seen = set()
        def _uniq_key(x, eps=1e-6):
            return tuple(np.clip(np.round(np.array(x)/eps)*eps, 0.0, 1.0))

        best_val = float('inf')
        best_x = None
        for _ in range(12):
            x0 = np.random.uniform(0, 1, len(self.param_names))
            res = minimize(acq, x0=x0, bounds=bounds, method='L-BFGS-B', options={'maxiter': 100})
            if res.success:
                key = _uniq_key(res.x)
                if key in self._seen:
                    continue
                self._seen.add(key)
                if res.fun < best_val:
                    best_val, best_x = res.fun, res.x

        if best_x is None:
            for _ in range(20):
                x0 = np.random.uniform(0, 1, len(self.param_names))
                key = _uniq_key(x0)
                if key not in self._seen:
                    self._seen.add(key)
                    best_x = x0
                    break
            if best_x is None:
                return self._random_sample()

        return self._denormalize_params(best_x.tolist())
    
    def _fit_custom_gp(self, X_norm, y_norm):
        """Fit custom GaussianProcess with a simple grid search over length_scales."""
        best_ll = -np.inf
        best_ls = 1.0
        for ls in (0.25, 0.5, 1.0, 2.0, 4.0):
            gp = GaussianProcess()
            gp._rbf_len = ls
            gp.fit(X_norm, y_norm)

            K = gp.K
            ll = -0.5 * y_norm @ gp.alpha \
                 - np.sum(np.log(np.diag(gp.L))) \
                 - 0.5 * len(y_norm) * np.log(2 * np.pi)

            if ll > best_ll:
                best_ll, best_ls = ll, ls
                self.gp = gp

        self.gp._rbf_len = best_ls
    
    def get_validation_loss(self, trial_id: int) -> Optional[float]:
        """Get validation loss for a trial."""
        print(f"Debug: Looking for validation loss for trial {trial_id}")
        
        # Find the most recent log directory
        log_dirs = [d for d in self.log_dir.iterdir() if d.is_dir() and d.name.startswith('GN3V00_MoG_')]
        if not log_dirs:
            print("Debug: No log directories found")
            return None
        
        # Get the most recent log directory (by modification time, not name)
        latest_log_dir = max(log_dirs, key=lambda x: x.stat().st_mtime)
        print(f"Debug: Using log directory: {latest_log_dir.name}")
        
        # Look for checkpoint files
        ckpt_dir = latest_log_dir / "ckpts"
        if not ckpt_dir.exists():
            print("Debug: No ckpts directory found")
            return None
        
        # Find checkpoint files
        ckpt_files = list(ckpt_dir.glob("*.ckpt"))
        if not ckpt_files:
            print("Debug: No checkpoint files found")
            return None
        
        # Get the latest checkpoint file
        latest_ckpt = max(ckpt_files, key=lambda x: x.name)
        print(f"Debug: Using checkpoint: {latest_ckpt.name}")
        
        # Extract validation loss from filename
        import re
        match = re.search(r'val_loss=([-0-9.]+)', latest_ckpt.name)
        if match:
            val_loss_str = match.group(1)
            val_loss_str = val_loss_str.rstrip('.')
            val_loss = float(val_loss_str)
            print(f"Debug: Extracted validation loss: {val_loss:.6f}")
            return val_loss
        else:
            print("Debug: Could not extract validation loss from checkpoint filename")
            return None
    

    
    def optimize(self, n_trials: int = 20, max_epochs: int = 10, 
                num_train: int = 100000, num_val: int = 100000, gpu: bool = True, 
                resume: bool = False, save_intermediate: bool = True) -> Dict[str, Any]:
        """
        Run Bayesian optimization.
        
        Args:
            n_trials: Number of trials to run
            max_epochs: Maximum epochs per trial
            num_train: Number of training samples per trial
            gpu: Whether to use GPU
            resume: Whether to resume from previous results
            
        Returns:
            Dictionary with optimization results
        """
        np.random.seed(42); random.seed(42)
        
        if resume:
            if self.load_results():
                print(f"Resuming optimization with {len(self.X_observed)} previous trials")
                print(f"Continuing for {n_trials} more trials")
                remaining_trials = n_trials
                n_trials = len(self.X_observed) + remaining_trials
                print(f"   Total trials will be: {n_trials}")
            else:
                print("Resume requested but no previous results found. Starting fresh.")
        
        print(f"Starting Bayesian optimization with {n_trials} trials")
        print(f"Parameters: {self.param_names}")
        print(f"Bounds: {self.param_bounds}")
        
        trials = []
        
        if resume and len(self.X_observed) > 0:
            results_file = self.log_dir / "bayesian_optimization_results.json"
            if results_file.exists():
                with open(results_file, 'r') as f:
                    data = json.load(f)
                    trials = data.get('trials', [])
                    print(f"Loaded {len(trials)} existing trials for resuming")
        
        completed_trials = len(trials) if resume else 0
        remaining_trials = n_trials - completed_trials
        
        print(f"Progress: {completed_trials}/{n_trials} trials completed, {remaining_trials} remaining")
        
        for trial_id in tqdm(range(n_trials), desc="Optimizing", unit="trial", initial=completed_trials):
            # Resume from previous trials
            if resume and trial_id < len(trials):
                print(f"Skipping trial {trial_id + 1} (already completed)")
                continue
            if len(self.X_observed) < 2:
                params = self._random_sample()
                print(f"Using random sampling (trial {trial_id + 1}, observations: {len(self.X_observed)})")
            else:
                params = self._gp_acquisition()
                print(f"Using GP acquisition (trial {trial_id + 1}, observations: {len(self.X_observed)})")
            
            param_str = ", ".join([f"{name}={val:.4f}" if isinstance(val, float) else f"{name}={val}" 
                                 for name, val in zip(self.param_names, params)])
            
            tqdm.write(f"\nTrial {trial_id + 1}/{n_trials}: {param_str}")
            
            config_path = self.generate_config(params, trial_id)
            
            job_result = self.run_training(config_path, max_epochs, num_train, num_val, gpu, params, early_stopping=True, patience=3)
            
            if job_result is None:
                print("Training failed - skipping this trial")
                val_loss = None
            elif job_result == "completed":
                print("Training completed successfully")
                val_loss = self.get_validation_loss(trial_id)
            else:
                # Legacy case for SLURM job ID
                print(f"Waiting for SLURM job {job_result} to complete...")
                while True:
                    result = subprocess.run(['squeue', '-j', job_result], 
                                          capture_output=True, text=True)
                    if job_result not in result.stdout:
                        break
                    time.sleep(30)
                val_loss = self.get_validation_loss(trial_id)
            
            if val_loss is not None:

                self.X_observed.append(params)
                self.y_observed.append(val_loss)
                
                # Update best value
                if self.minimize_loss:
                    if val_loss < self.best_value:
                        self.best_value = val_loss
                        self.best_params = params
                        print(f"New best validation loss: {val_loss:.6f}")
                    else:
                        print(f"Validation loss: {val_loss:.6f} (best: {self.best_value:.6f})")
                else:
                    if val_loss > self.best_value:
                        self.best_value = val_loss
                        self.best_params = params
                        print(f"New best validation loss: {val_loss:.6f}")
                    else:
                        print(f"Validation loss: {val_loss:.6f} (best: {self.best_value:.6f})")
                
                # Show range of observed losses for debugging
                if len(self.y_observed) > 1:
                    min_obs = min(self.y_observed)
                    max_obs = max(self.y_observed)
                    print(f"   Loss range so far: [{min_obs:.6f}, {max_obs:.6f}]")
                
                # Save trial information (only for successful trials)
                trial_info = {
                    'trial_id': trial_id,
                    'params': dict(zip(self.param_names, params)),
                    'val_loss': val_loss,
                    'job_result': job_result,
                    'config_path': str(config_path)
                }
                trials.append(trial_info)
            else:
                print("Could not retrieve validation loss - skipping this trial in results")
                # Still save failed trial info for debugging, but mark it clearly
                trial_info = {
                    'trial_id': trial_id,
                    'params': dict(zip(self.param_names, params)),
                    'val_loss': None,
                    'job_result': job_result,
                    'config_path': str(config_path),
                    'status': 'failed'
                }
                trials.append(trial_info)
            
            # Save intermediate results (only if not part of hierarchical optimization)
            if save_intermediate:
                self.save_results(trials)
        
        # Final results
        results = {
            'best_params': self.best_params,
            'best_value': self.best_value,
            'trials': trials,
            'param_names': self.param_names,
            'param_bounds': self.param_bounds
        }
        
        # Print final summary
        print("\n" + "="*60)
        print("BAYESIAN OPTIMIZATION COMPLETE!")
        print("="*60)
        
        successful_trials = [t for t in trials if t['val_loss'] is not None]
        failed_trials = [t for t in trials if t['val_loss'] is None]
        
        print(f"Total trials: {len(trials)} (successful: {len(successful_trials)}, failed: {len(failed_trials)})")
        
        if self.best_params is not None:
            print(f"Best validation loss: {self.best_value:.6f}")
            print("Best parameters:")
            for name, value in zip(self.param_names, self.best_params):
                print(f"  {name}: {value}")
                
            # Show loss statistics for successful trials
            if len(self.y_observed) > 1:
                min_loss = min(self.y_observed)
                max_loss = max(self.y_observed)
                avg_loss = sum(self.y_observed) / len(self.y_observed)
                print(f"Loss statistics: min={min_loss:.6f}, max={max_loss:.6f}, avg={avg_loss:.6f}")
        else:
            print("No successful trials completed")
            
        print(f"Results saved to: {self.log_dir}/bayesian_optimization_results.json")
        print("="*60)
        
        return results
    
    def optimize_hierarchical(self, n_trials: int = 50, max_epochs: int = 10, 
                             num_train: int = 100000, num_val: int = 100000, gpu: bool = True, 
                             resume: bool = False) -> Dict[str, Any]:
        """
        Run hierarchical Bayesian optimization for high-dimensional problems.
        
        This approach splits parameters into groups and optimizes them sequentially:
        1. First optimize the most important parameters (learning_rate, batch_size)
        2. Then optimize secondary parameters while keeping the best primary ones fixed
        3. Finally do a joint optimization with all parameters
        
        Args:
            n_trials: Total number of trials across all stages
            max_epochs: Maximum epochs per trial
            num_train: Number of training samples per trial
            num_val: Number of validation samples per trial
            gpu: Whether to use GPU
            resume: Whether to resume from previous results
            
        Returns:
            Dictionary with optimization results
        """
        print(f"Starting hierarchical Bayesian optimization with {len(self.param_names)} parameters")
        
        if len(self.param_names) <= 4:
            print("Parameter count <= 4, using standard optimization")
            return self.optimize(n_trials, max_epochs, num_train, num_val, gpu, resume)
        
        # Define parameter groups by importance
        primary_params = ['learning_rate', 'batch_size', 'alpha', 'gamma']
        secondary_params = ['weight_decay', 'm', 'var_reg_penalty', 'weight_entropy_penalty', 'dropout']
        tertiary_params = [p for p in self.param_names if p not in primary_params + secondary_params]
        
        # Filter to only include parameters we actually have
        primary_params = [p for p in primary_params if p in self.param_names]
        secondary_params = [p for p in secondary_params if p in self.param_names]
        
        print(f"Primary parameters: {primary_params}")
        print(f"Secondary parameters: {secondary_params}")
        print(f"Tertiary parameters: {tertiary_params}")
        
        # Stage 1: Optimize primary parameters (40% of trials)
        stage1_trials = int(n_trials * 0.4)
        print(f"\n=== STAGE 1: Optimizing {len(primary_params)} primary parameters ({stage1_trials} trials) ===")
        
        # Temporarily reduce parameter space
        orig_param_names = self.param_names.copy()
        orig_param_bounds = self.param_bounds.copy()
        orig_param_scales = self.param_scales.copy()
        
        self.param_names = primary_params
        self.param_bounds = {k: v for k, v in orig_param_bounds.items() if k in primary_params}
        self.param_scales = {k: v for k, v in orig_param_scales.items() if k in primary_params}
        
        # Stage 1: Use 25% of data for fast exploration
        stage1_train = num_train // 4
        stage1_val = num_val // 4
        print(f"Stage 1 using reduced data: {stage1_train} train, {stage1_val} val (25% of full)")
        stage1_results = self.optimize(stage1_trials, max_epochs, stage1_train, stage1_val, gpu, resume=False, save_intermediate=False)
        
        # Save stage1 results separately to prevent overwriting
        stage1_trials_data = stage1_results.get('trials', [])
        best_primary = stage1_results['best_params']
        
        # Stage 2: Optimize secondary parameters with best primary fixed (30% of trials)
        stage2_trials = int(n_trials * 0.3)
        stage2_results = None
        best_primary_secondary = best_primary
        
        if secondary_params and stage2_trials > 0:
            print(f"\n=== STAGE 2: Optimizing {len(secondary_params)} secondary parameters ({stage2_trials} trials) ===")
            
            # Reset for secondary parameters
            self.X_observed = []
            self.y_observed = []
            self.best_value = float('inf')
            self.best_params = None
            
            self.param_names = primary_params + secondary_params
            self.param_bounds = {k: v for k, v in orig_param_bounds.items() if k in self.param_names}
            self.param_scales = {k: v for k, v in orig_param_scales.items() if k in self.param_names}
            
            # Use best primary parameters as starting point
            def _sample_with_fixed_primary():
                params = []
                for i, name in enumerate(self.param_names):
                    if name in primary_params:
                        # Use best value from stage 1
                        primary_idx = primary_params.index(name)
                        params.append(best_primary[primary_idx])
                    else:
                        # Sample secondary parameters
                        lo, hi = self.param_bounds[name]
                        scale = self.param_scales[name]
                        if scale == 'log':
                            lo_log, hi_log = np.log10(lo), np.log10(hi)
                            x_log = random.uniform(lo_log, hi_log)
                            params.append(10.0 ** x_log)
                        else:
                            params.append(random.uniform(lo, hi))
                return params
            
            # Override random sampling for stage 2
            original_random_sample = self._random_sample
            self._random_sample = _sample_with_fixed_primary
            
            # Stage 2: Use 50% of data for better accuracy than Stage 1
            stage2_train = num_train // 2
            stage2_val = num_val // 2
            print(f"Stage 2 using medium data: {stage2_train} train, {stage2_val} val (50% of full)")
            stage2_results = self.optimize(stage2_trials, max_epochs, stage2_train, stage2_val, gpu, resume=False, save_intermediate=False)
            best_primary_secondary = stage2_results['best_params']
            
            # Save stage2 results separately to prevent overwriting
            stage2_trials_data = stage2_results.get('trials', [])
            
            # Restore original random sampling
            self._random_sample = original_random_sample
        else:
            # No secondary parameters - reallocate stage2 trials to stage3
            print(f"No secondary parameters found - reallocating {stage2_trials} trials to Stage 3")
            stage2_trials = 0
            stage2_trials_data = []
        
        # Stage 3: Joint optimization of all parameters (remaining trials)
        stage3_trials = n_trials - stage1_trials - stage2_trials
        print(f"Trial allocation: Stage1={stage1_trials}, Stage2={stage2_trials}, Stage3={stage3_trials}")
        if stage3_trials > 0:
            print(f"\n=== STAGE 3: Joint optimization of all {len(orig_param_names)} parameters ({stage3_trials} trials) ===")
            
            # Reset for all parameters
            self.X_observed = []
            self.y_observed = []
            self.best_value = float('inf')
            self.best_params = None
            
            # Restore full parameter space
            self.param_names = orig_param_names
            self.param_bounds = orig_param_bounds
            self.param_scales = orig_param_scales
            
            # Add best configurations from previous stages as initial points
            if best_primary_secondary is not None:
                # Fill missing parameters with middle values
                full_params = []
                for name in self.param_names:
                    if name in primary_params:
                        idx = primary_params.index(name)
                        full_params.append(best_primary[idx])
                    elif name in secondary_params and len(best_primary_secondary) > len(primary_params):
                        idx = (primary_params + secondary_params).index(name)
                        full_params.append(best_primary_secondary[idx])
                    else:
                        # Use middle value for tertiary parameters
                        lo, hi = self.param_bounds[name]
                        scale = self.param_scales[name]
                        if scale == 'log':
                            lo_log, hi_log = np.log10(lo), np.log10(hi)
                            mid_log = (lo_log + hi_log) / 2
                            full_params.append(10.0 ** mid_log)
                        else:
                            full_params.append((lo + hi) / 2)
                
                # Evaluate the combined best configuration first
                print("Evaluating combined best configuration from previous stages...")
                config_path = self.generate_config(full_params, 0)
                # Use full data for combined configuration evaluation
                job_result = self.run_training(config_path, max_epochs, num_train, num_val, gpu, full_params, early_stopping=True, patience=3)
                
                if job_result == "completed":
                    val_loss = self.get_validation_loss(0)
                    if val_loss is not None:
                        self.X_observed.append(full_params)
                        self.y_observed.append(val_loss)
                        self.best_value = val_loss
                        self.best_params = full_params
                        print(f"Combined configuration loss: {val_loss:.6f}")
            
            # Stage 3: Use full data for final optimization
            print(f"Stage 3 using full data: {num_train} train, {num_val} val (100% of full)")
            stage3_results = self.optimize(stage3_trials, max_epochs, num_train, num_val, gpu, resume=False, save_intermediate=False)
            
            # Save stage3 results separately
            stage3_trials_data = stage3_results.get('trials', [])
        else:
            # Restore parameter space even if no stage 3
            self.param_names = orig_param_names
            self.param_bounds = orig_param_bounds
            self.param_scales = orig_param_scales
            stage3_results = None
            stage3_trials_data = []
        
        # Combine results
        print(f"\n=== HIERARCHICAL OPTIMIZATION COMPLETE ===")
        print(f"Stage 1 best loss: {stage1_results['best_value']:.6f}")
        if secondary_params:
            print(f"Stage 2 best loss: {stage2_results['best_value']:.6f}")
        if stage3_results:
            print(f"Stage 3 best loss: {stage3_results['best_value']:.6f}")
        
        # Combine all trials from all stages for final results
        all_trials = []
        overall_best_value = float('inf')
        overall_best_params = None
        
        # Add trials from each stage using saved data
        all_trials.extend(stage1_trials_data)
        all_trials.extend(stage2_trials_data)  
        all_trials.extend(stage3_trials_data)
        
        # Find overall best across all stages
        for trial in all_trials:
            if trial.get('val_loss') is not None:
                if trial['val_loss'] < overall_best_value:
                    overall_best_value = trial['val_loss']
                    # Only extract parameters that exist in this trial
                    trial_params = []
                    for name in orig_param_names:
                        if name in trial['params']:
                            trial_params.append(trial['params'][name])
                        else:
                            # Use middle value for missing parameters
                            lo, hi = orig_param_bounds[name]
                            scale = orig_param_scales.get(name, 'linear')
                            if scale == 'log':
                                lo_log, hi_log = np.log10(lo), np.log10(hi)
                                mid_log = (lo_log + hi_log) / 2
                                trial_params.append(10.0 ** mid_log)
                            else:
                                trial_params.append((lo + hi) / 2)
                    overall_best_params = trial_params
        
        # Update final state
        self.best_value = overall_best_value if overall_best_value != float('inf') else self.best_value
        self.best_params = overall_best_params if overall_best_params else self.best_params
        self.param_names = orig_param_names
        self.param_bounds = orig_param_bounds
        self.param_scales = orig_param_scales
        
        # Save combined results
        self.save_results(all_trials)
        
        # Return the overall best result
        final_results = {
            'best_params': self.best_params,
            'best_value': self.best_value,
            'trials': all_trials,
            'stage1_results': stage1_results,
            'stage2_results': stage2_results,
            'stage3_results': stage3_results,
            'param_names': self.param_names,
            'param_bounds': self.param_bounds,
            'method': 'hierarchical'
        }
        
        return final_results
    
    def save_results(self, trials: List[Dict[str, Any]], filename: str = "bayesian_optimization_results.json"):
        """Save optimization results."""
        # Separate successful and failed trials
        successful_trials = [t for t in trials if t['val_loss'] is not None]
        failed_trials = [t for t in trials if t['val_loss'] is None]
        
        results_file = self.log_dir / filename
        with open(results_file, 'w') as f:
            json.dump({
                'best_params': self.best_params,
                'best_value': self.best_value,
                'trials': trials,
                'successful_trials': successful_trials,
                'failed_trials': failed_trials,
                'param_names': self.param_names,
                'param_bounds': self.param_bounds,
                'timestamp': time.time(),
                'summary': {
                    'total_trials': len(trials),
                    'successful_trials': len(successful_trials),
                    'failed_trials': len(failed_trials),
                    'success_rate': len(successful_trials) / len(trials) if trials else 0
                }
            }, f, indent=2)
        
        print(f"Results saved to {results_file}")
        if failed_trials:
            print(f"Warning: {len(failed_trials)} out of {len(trials)} trials failed")
            print(f"Success rate: {len(successful_trials)/len(trials)*100:.1f}%")
    
    def load_results(self, filename: str = "bayesian_optimization_results.json") -> bool:
        """Load previous optimization results for resuming."""
        results_file = self.log_dir / filename
        if not results_file.exists():
            print(f"No previous results found at {results_file}")
            return False
        
        try:
            with open(results_file, 'r') as f:
                data = json.load(f)
            
            # Load basic info
            self.best_params = data.get('best_params')
            self.best_value = data.get('best_value', float('inf'))
            
            # Load parameter configuration
            self.param_names = data.get('param_names', [])
            self.param_bounds = data.get('param_bounds', {})
            self.param_scales = data.get('param_scales', {})
            
            # Reconstruct param_scales if not present (for backward compatibility)
            if not self.param_scales:
                self.param_scales = {}
                for name in self.param_names:
                    if name in ['learning_rate', 'weight_decay']:
                        self.param_scales[name] = 'log'
                    else:
                        self.param_scales[name] = 'linear'
                print(f"Reconstructed param_scales for backward compatibility")
            
            # Load observed data
            trials = data.get('trials', [])
            self.X_observed = []
            self.y_observed = []
            
            for trial in trials:
                if trial.get('val_loss') is not None:  # Only successful trials
                    try:
                        params = [trial['params'][name] for name in self.param_names]
                        self.X_observed.append(params)
                        self.y_observed.append(trial['val_loss'])
                    except KeyError as e:
                        print(f"Warning: Parameter {e} not found in trial {trial.get('trial_id', 'unknown')}")
                        print(f"Available parameters: {list(trial['params'].keys())}")
                        print(f"Expected parameters: {self.param_names}")
                        # Skip this trial if parameters don't match
                        continue
            
            print(f"[INFO]Loaded {len(self.X_observed)} previous trials from {results_file}")
            print(f"[INFO]Loaded losses: {self.y_observed}")
            print(f"[INFO]Best validation loss so far: {self.best_value:.6f}")
            if self.best_params:
                print("[INFO]Best parameters so far:")
                for name, value in zip(self.param_names, self.best_params):
                    print(f"     {name}: {value}")
            
            return True
            
        except Exception as e:
            print(f"Failed to load previous results: {e}")
            return False

def main():
    parser = argparse.ArgumentParser(description='Bayesian optimization for SALT')
    parser.add_argument('--config', required=True, help='Base configuration file')
    parser.add_argument('--log-dir', default='logs', help='Log directory')
    parser.add_argument('--trials', type=int, default=20, help='Number of trials')
    parser.add_argument('--max-epochs', type=int, default=10, help='Maximum epochs per trial')
    parser.add_argument('--num-train', type=int, default=100000, help='Number of training samples')
    parser.add_argument('--num-val', type=int, default=100000, help='Number of validation samples')
    parser.add_argument('--no-gpu', action='store_true', help='Disable GPU usage')
    parser.add_argument('--resume', action='store_true', help='Resume from previous results')
    parser.add_argument('--hierarchical', action='store_true', help='Use hierarchical optimization for high-dimensional problems')
    
    # Hyperparameter bounds (optional - only add if specified)
    parser.add_argument('--lr-bounds', nargs=2, type=float, 
                       help='Learning rate bounds (min max)')
    parser.add_argument('--batch-size-bounds', nargs=2, type=int, 
                       help='Batch size bounds (min max)')
    parser.add_argument('--weight-decay-bounds', nargs=2, type=float, 
                       help='Weight decay bounds (min max)')
    parser.add_argument('--alpha-bounds', nargs=2, type=float, 
                       help='Alpha bounds (min max)')
    
    # MixtureOfGaussians parameters
    parser.add_argument('--m-bounds', nargs=2, type=int, 
                       help='Number of Gaussians bounds (min max)')
    parser.add_argument('--ordering-loss-bounds', nargs=2, type=float, 
                       help='Ordering loss penalty bounds (min max)')
    parser.add_argument('--var-reg-bounds', nargs=2, type=float, 
                       help='Variance regularization penalty bounds (min max)')
    parser.add_argument('--weight-reg-bounds', nargs=2, type=float, 
                       help='Weight regularization penalty bounds (min max)')
    parser.add_argument('--weight-entropy-bounds', nargs=2, type=float, 
                       help='Weight entropy penalty bounds (min max)')
    
    # Gamma and Dropout parameters
    parser.add_argument('--gamma-bounds', nargs=2, type=float, 
                       help='Gamma bounds (min max)')
    parser.add_argument('--dropout-bounds', nargs=2, type=float, 
                       help='Dropout bounds (min max)')
    
    args = parser.parse_args()
    
    # Initialize optimizer
    optimizer = BayesianOptimizer(args.config, args.log_dir)
    
    # Add parameters only if bounds are specified
    if args.lr_bounds is not None:
        optimizer.add_parameter('learning_rate', args.lr_bounds, 'model.lrs_config.max')
    if args.batch_size_bounds is not None:
        optimizer.add_parameter('batch_size', args.batch_size_bounds, 'data.batch_size')
    if args.weight_decay_bounds is not None:
        optimizer.add_parameter('weight_decay', args.weight_decay_bounds, 'model.lrs_config.weight_decay')
    if args.alpha_bounds is not None:
        optimizer.add_parameter('alpha', args.alpha_bounds, 'model.alpha')
    
    # Add MixtureOfGaussians parameters if specified
    if args.m_bounds:
        optimizer.add_parameter('m', args.m_bounds, 'm')
    if args.ordering_loss_bounds:
        optimizer.add_parameter('ordering_loss_penalty', args.ordering_loss_bounds, 'ordering_loss_penalty')
    if args.var_reg_bounds:
        optimizer.add_parameter('var_reg_penalty', args.var_reg_bounds, 'var_reg_penalty')
    if args.weight_reg_bounds:
        optimizer.add_parameter('weight_reg_penalty', args.weight_reg_bounds, 'weight_reg_penalty')
    if args.weight_entropy_bounds:
        optimizer.add_parameter('weight_entropy_penalty', args.weight_entropy_bounds, 'weight_entropy_penalty')
    
    # Add Gamma and Dropout parameters if specified
    if args.gamma_bounds:
        optimizer.add_parameter('gamma', args.gamma_bounds, 'gamma')
    if args.dropout_bounds:
        optimizer.add_parameter('dropout', args.dropout_bounds, 'dropout')
    
    # Run optimization
    if args.hierarchical:
        results = optimizer.optimize_hierarchical(
            n_trials=args.trials,
            max_epochs=args.max_epochs,
            num_train=args.num_train,
            num_val=args.num_val,
            gpu=not args.no_gpu,
            resume=args.resume
        )
    else:
        results = optimizer.optimize(
            n_trials=args.trials,
            max_epochs=args.max_epochs,
            num_train=args.num_train,
            num_val=args.num_val,
            gpu=not args.no_gpu,
            resume=args.resume
        )
    
    # Print final results
    print("\n" + "="*50)
    print("BAYESIAN OPTIMIZATION COMPLETED")
    print("="*50)
    if results['best_params'] is not None:
        print(f"Best validation loss: {results['best_value']:.6f}")
        print("Best parameters:")
        for name, value in zip(results['param_names'], results['best_params']):
            print(f"  {name}: {value}")
    else:
        print("No successful trials completed - no best parameters found")
    print(f"Results saved to {args.log_dir}/bayesian_optimization_results.json")

if __name__ == '__main__':
    main()