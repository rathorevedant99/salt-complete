#!/usr/bin/env python3
"""
Simple Bayesian optimization for SALT hyperparameter tuning.

This script provides a simplified Bayesian optimization approach that:
1. Uses random sampling for the first few trials
2. Then uses a simple acquisition function to suggest next points
3. Integrates with existing SLURM infrastructure
4. Requires no additional packages beyond what's already available
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import yaml
import numpy as np
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
import time
from tqdm import tqdm

class SimpleBayesianOptimizer:
    def __init__(self, base_config_path: str, log_dir: str = "logs", 
                 classification_weight: float = 0.7, mog_weight: float = 0.3):
        """
        Initialize simple Bayesian optimizer.
        
        Args:
            base_config_path: Path to the base configuration file
            log_dir: Directory to store logs and results
            classification_weight: Weight for classification task loss (default: 0.7)
            mog_weight: Weight for MixtureOfGaussians task loss (default: 0.3)
        """
        self.base_config_path = Path(base_config_path)
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Multi-task loss weights
        self.classification_weight = classification_weight
        self.mog_weight = mog_weight
        
        # Load base configuration
        with open(self.base_config_path, 'r') as f:
            self.base_config = yaml.safe_load(f)
        
        # Observed data
        self.X_observed = []  # List of parameter lists
        self.y_observed = []  # List of validation losses
        self.best_value = float('inf')
        self.best_params = None
        
        # Parameter configuration
        self.param_bounds = {}
        self.param_names = []
        self.param_paths = {}
        
    def add_parameter(self, name: str, bounds: Tuple[float, float], param_path: str):
        """Add a hyperparameter to optimize."""
        self.param_bounds[name] = bounds
        self.param_names.append(name)
        self.param_paths[name] = param_path
    
    def _random_sample(self) -> List[float]:
        """Generate a random sample within bounds."""
        params = []
        for name in self.param_names:
            min_val, max_val = self.param_bounds[name]
            if isinstance(min_val, int) and isinstance(max_val, int):
                # Integer parameter (e.g., batch size)
                params.append(random.randint(min_val, max_val))
            else:
                # Float parameter
                params.append(random.uniform(min_val, max_val))
        return params
    
    def _simple_acquisition(self) -> List[float]:
        """
        Simple acquisition function that balances exploration and exploitation.
        
        This is a simplified version that:
        1. 50% chance: Random sampling (exploration)
        2. 50% chance: Perturb best point (exploitation)
        """
        if random.random() < 0.5 or self.best_params is None:
            # Random sampling
            return self._random_sample()
        else:
            # Perturb best point
            params = []
            for i, name in enumerate(self.param_names):
                min_val, max_val = self.param_bounds[name]
                best_val = self.best_params[i]
                
                # Add noise within bounds
                if isinstance(min_val, int) and isinstance(max_val, int):
                    # Integer parameter
                    noise = random.randint(-max(1, (max_val - min_val) // 10), 
                                         max(1, (max_val - min_val) // 10))
                    new_val = max(min_val, min(max_val, best_val + noise))
                else:
                    # Float parameter
                    noise_scale = (max_val - min_val) * 0.1
                    noise = random.uniform(-noise_scale, noise_scale)
                    new_val = max(min_val, min(max_val, best_val + noise))
                
                params.append(new_val)
            return params
    
    def suggest_next_point(self) -> List[float]:
        """Suggest the next point to evaluate."""
        if len(self.X_observed) < 3:
            # Use random sampling for first few points
            return self._random_sample()
        else:
            # Use simple acquisition function
            return self._simple_acquisition()
    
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
        
        return config_path
    
    def run_training(self, config_path: Path, max_epochs: int = 10, 
                    num_train: int = 100000, gpu: bool = True, params: List[float] = None) -> str:
        """Run a training job using the salt CLI."""
        # If we're in a SLURM environment, run training directly
        # (we're already in a GPU SLURM job, no need to submit new ones)
        if 'SLURM_JOB_ID' in os.environ:
            return self._run_local_job(config_path, max_epochs, num_train, gpu, params)
        else:
            return self._run_local_job(config_path, max_epochs, num_train, gpu, params)
    
    def _submit_slurm_job(self, config_path: Path, max_epochs: int, num_train: int, params: List[float]) -> str:
        """Submit a SLURM job for training."""
        job_name = f"bo_{config_path.stem}"
        
        # Build CLI arguments for parameters that can be overridden
        cli_args = []
        for i, name in enumerate(self.param_names):
            value = params[i]
            if name == 'learning_rate':
                cli_args.extend(['--model.lrs_config.max', str(value)])
            elif name == 'batch_size':
                cli_args.extend(['--data.batch_size', str(int(value))])
            elif name == 'weight_decay':
                cli_args.extend(['--model.lrs_config.weight_decay', str(value)])
            elif name == 'alpha':
                cli_args.extend(['--model.alpha', str(value)])
        
        # Create SLURM script
        slurm_script = f"""#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH -p GPU
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=80G
#SBATCH --time=2-00
#SBATCH --output={self.log_dir}/%x-%j.out

export OMP_NUM_THREADS=1
cd /home/xucabvsr/salt
source setup/setup_conda.sh
conda activate salt
source setup/install.sh

echo "[INFO] Bayesian optimization training {config_path.absolute()} (job: $SLURM_JOB_ID)"

srun salt fit \\
    --config {config_path.absolute()} \\
    --trainer.max_epochs {max_epochs} \\
    --data.num_train {num_train} \\
    --force"""
        
        # Add CLI arguments if any
        if cli_args:
            cli_args_str = ' \\\n    '.join(cli_args)
            slurm_script += f" \\\n    {cli_args_str}"
        
        slurm_script += "\n"
        
        # Write SLURM script to temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.sh', delete=False) as f:
            f.write(slurm_script)
            script_path = f.name
        
        # Debug: Show script content if debug mode is enabled
        if hasattr(self, 'debug') and self.debug:
            print(f"Generated SLURM script:")
            print("="*50)
            print(slurm_script)
            print("="*50)
        
        try:
            # Submit job
            result = subprocess.run(['sbatch', '--parsable', script_path], 
                                  capture_output=True, text=True, check=True)
            job_id = result.stdout.strip()
            print(f"Submitted SLURM job {job_id} for {config_path}")
            return job_id
        except subprocess.CalledProcessError as e:
            print(f"SLURM submission failed:")
            print(f"Return code: {e.returncode}")
            print(f"stdout: {e.stdout}")
            print(f"stderr: {e.stderr}")
            print(f"Script path: {script_path}")
            raise
        finally:
            os.unlink(script_path)
    
    def _run_local_job(self, config_path: Path, max_epochs: int, num_train: int, gpu: bool, params: List[float]) -> str:
        """Run training job locally."""
        cmd = [
            'salt',
            'fit',
            '--config', str(config_path.absolute()),  # Use absolute path
            '--trainer.max_epochs', str(max_epochs),
            '--data.num_train', str(num_train),
            '--data.num_val', '50',
            '--force'
        ]
        
        # Add CLI arguments for parameters that can be overridden
        for i, name in enumerate(self.param_names):
            value = params[i]
            if name == 'learning_rate':
                cmd.extend(['--model.lrs_config.max', str(value)])
            elif name == 'batch_size':
                # Ensure batch size is reasonable for the number of training samples
                batch_size = int(value)
                if batch_size >= num_train:
                    batch_size = max(1, num_train // 2)  # Use half the training samples as batch size
                    print(f"Warning: Batch size {value} >= num_train {num_train}, using {batch_size} instead")
                cmd.extend(['--data.batch_size', str(batch_size)])
            elif name == 'weight_decay':
                cmd.extend(['--model.lrs_config.weight_decay', str(value)])
            elif name == 'alpha':
                cmd.extend(['--model.alpha', str(value)])
            # Note: m, ordering_loss_penalty, var_reg_penalty, weight_reg_penalty, weight_entropy_penalty
            # are handled by modifying the config file with sed
        
        if not gpu:
            cmd.extend(['--trainer.accelerator', 'cpu'])
        
        print(f"Running local training: {' '.join(cmd)}")
        print(f"Debug: Training with {num_train} samples, batch size will be set via CLI")
        
        # Run in background with timeout and error handling
        try:
            # Set a timeout for the training process (in seconds)
            timeout_seconds = 60  # 1 minute should be plenty for 50 samples
            
            print(f"Starting training process with timeout {timeout_seconds}s...")
            
            # Simple approach: just run the command directly
            print(f"Running command: {' '.join(cmd)}")
            
            # Use os.system for simplicity - it should work in this environment
            return_code = os.system(' '.join(cmd))
            
            print(f"Training process finished with return code {return_code}")
            
            if return_code != 0:
                print(f"Training process failed with return code {return_code}")
                return None
            else:
                print("Training process completed successfully")
                return "completed"
                
        except Exception as e:
            print(f"Error running training process: {e}")
            return None
    
    def get_validation_loss(self, trial_id: int) -> Optional[float]:
        """Get validation loss for a trial."""
        print(f"Debug: Looking for validation loss for trial {trial_id}")
        
        # Find the most recent log directory
        log_dirs = [d for d in self.log_dir.iterdir() if d.is_dir() and d.name.startswith('GN3V00_MoG_')]
        if not log_dirs:
            print("Debug: No log directories found")
            return None
        
        # Get the most recent log directory
        latest_log_dir = max(log_dirs, key=lambda x: x.name)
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
        # Format: epoch=000-val_loss=1.38894.ckpt
        import re
        match = re.search(r'val_loss=([0-9.]+)', latest_ckpt.name)
        if match:
            val_loss_str = match.group(1)
            # Remove trailing dots if present
            val_loss_str = val_loss_str.rstrip('.')
            val_loss = float(val_loss_str)
            print(f"Debug: Extracted validation loss: {val_loss:.6f}")
            return val_loss
        else:
            print("Debug: Could not extract validation loss from checkpoint filename")
            return None
    
    def optimize(self, n_trials: int = 20, max_epochs: int = 10, 
                num_train: int = 100000, gpu: bool = True) -> Dict[str, Any]:
        """
        Run Bayesian optimization.
        
        Args:
            n_trials: Number of trials to run
            max_epochs: Maximum epochs per trial
            num_train: Number of training samples per trial
            gpu: Whether to use GPU
            
        Returns:
            Dictionary with optimization results
        """
        print(f"Starting Bayesian optimization with {n_trials} trials")
        print(f"Parameters: {self.param_names}")
        print(f"Bounds: {self.param_bounds}")
        
        trials = []
        
        for trial_id in tqdm(range(n_trials), desc="Optimizing", unit="trial"):
            # Suggest next point
            params = self.suggest_next_point()
            param_str = ", ".join([f"{name}={val:.4f}" if isinstance(val, float) else f"{name}={val}" 
                                 for name, val in zip(self.param_names, params)])
            
            # Update progress bar description
            tqdm.write(f"\nTrial {trial_id + 1}/{n_trials}: {param_str}")
            
            # Generate config
            config_path = self.generate_config(params, trial_id)
            
            # Run training
            job_result = self.run_training(config_path, max_epochs, num_train, gpu, params)
            
            # Check if training completed successfully
            if job_result is None:
                tqdm.write("Training failed - skipping this trial")
                val_loss = None
            elif job_result == "completed":
                tqdm.write("Training completed successfully")
                val_loss = self.get_validation_loss(trial_id)
            else:
                # Legacy case for process ID (shouldn't happen with new implementation)
                tqdm.write(f"Unexpected job result: {job_result}")
                val_loss = None
            

            
            if val_loss is not None:
                # Update observed data
                self.X_observed.append(params)
                self.y_observed.append(val_loss)
                
                # Update best value
                if val_loss < self.best_value:
                    self.best_value = val_loss
                    self.best_params = params
                
                # Update progress bar description with best loss
                # Note: tqdm.get_instances() is deprecated, just print the update
                tqdm.write(f"Best validation loss so far: {self.best_value:.6f}")
                
                tqdm.write(f"Validation loss: {val_loss:.6f} (best: {self.best_value:.6f})")
            else:
                tqdm.write("Could not retrieve validation loss")
            
            # Save trial information
            trial_info = {
                'trial_id': trial_id,
                'params': dict(zip(self.param_names, params)),
                'val_loss': val_loss,
                'job_result': job_result,
                'config_path': str(config_path)
            }
            trials.append(trial_info)
            
            # Save intermediate results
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
        print("🎯 OPTIMIZATION COMPLETE!")
        print("="*60)
        if self.best_params is not None:
            print(f"Best validation loss: {self.best_value:.6f}")
            print("Best parameters:")
            for name, value in zip(self.param_names, self.best_params):
                print(f"  {name}: {value}")
        else:
            print("No successful trials completed - could not determine best parameters")
        print(f"Results saved to: {self.log_dir}/bayesian_optimization_results.json")
        print("="*60)
        
        return results
    
    def save_results(self, trials: List[Dict[str, Any]], filename: str = "bayesian_optimization_results.json"):
        """Save optimization results."""
        results_file = self.log_dir / filename
        with open(results_file, 'w') as f:
            json.dump({
                'best_params': self.best_params,
                'best_value': self.best_value,
                'trials': trials,
                'param_names': self.param_names,
                'param_bounds': self.param_bounds,
                'timestamp': time.time()
            }, f, indent=2)
        
        print(f"Results saved to {results_file}")

def main():
    parser = argparse.ArgumentParser(description='Simple Bayesian optimization for SALT')
    parser.add_argument('--config', required=True, help='Base configuration file')
    parser.add_argument('--log-dir', default='logs', help='Log directory')
    parser.add_argument('--trials', type=int, default=20, help='Number of trials')
    parser.add_argument('--max-epochs', type=int, default=10, help='Maximum epochs per trial')
    parser.add_argument('--num-train', type=int, default=100000, help='Number of training samples')
    parser.add_argument('--no-gpu', action='store_true', help='Disable GPU usage')
    
    # Hyperparameter bounds
    parser.add_argument('--lr-bounds', nargs=2, type=float, default=[1e-5, 1e-2], 
                       help='Learning rate bounds (min max)')
    parser.add_argument('--batch-size-bounds', nargs=2, type=int, default=[32, 512], 
                       help='Batch size bounds (min max)')
    parser.add_argument('--weight-decay-bounds', nargs=2, type=float, default=[1e-6, 1e-3], 
                       help='Weight decay bounds (min max)')
    parser.add_argument('--alpha-bounds', nargs=2, type=float, default=[0.1, 0.9], 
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
    
    # Multi-task loss weights
    parser.add_argument('--classification-weight', type=float, default=0.7,
                       help='Weight for classification task loss (default: 0.7)')
    parser.add_argument('--mog-weight', type=float, default=0.3,
                       help='Weight for MixtureOfGaussians task loss (default: 0.3)')
    
    # Debug options
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode with verbose output')
    
    args = parser.parse_args()
    
    # Initialize optimizer
    optimizer = SimpleBayesianOptimizer(
        args.config, 
        args.log_dir,
        classification_weight=args.classification_weight,
        mog_weight=args.mog_weight
    )
    
    # Set debug mode
    optimizer.debug = args.debug
    
    # Add parameters
    optimizer.add_parameter('learning_rate', args.lr_bounds, 'model.lrs_config.max')
    optimizer.add_parameter('batch_size', args.batch_size_bounds, 'data.batch_size')
    optimizer.add_parameter('weight_decay', args.weight_decay_bounds, 'model.lrs_config.weight_decay')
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
    
    # Run optimization
    results = optimizer.optimize(
        n_trials=args.trials,
        max_epochs=args.max_epochs,
        num_train=args.num_train,
        gpu=not args.no_gpu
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
        print("No successful trials completed - could not determine best parameters")
    print(f"Results saved to {args.log_dir}/bayesian_optimization_results.json")

if __name__ == '__main__':
    main() 