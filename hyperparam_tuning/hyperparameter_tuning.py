#!/usr/bin/env python3
"""
Hyperparameter tuning script for SALT using existing infrastructure.

This script performs grid search hyperparameter tuning by:
1. Generating multiple config files with different hyperparameters
2. Running training jobs for each configuration
3. Collecting and analyzing results

Usage:
    python experiments/hyperparameter_tuning.py --config salt/configs/GN2.yaml --param learning_rate --values 1e-4 5e-4 1e-3
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
import tempfile
import yaml
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
import time
import shutil
from tqdm import tqdm

class HyperparameterTuner:
    def __init__(self, base_config_path: str, log_dir: str = "logs"):
        """
        Initialize the hyperparameter tuner.
        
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
    
    def generate_config(self, hyperparams: Dict[str, Any], suffix: str) -> Path:
        """
        Generate a new configuration file with modified hyperparameters.
        
        Args:
            hyperparams: Dictionary of hyperparameters to modify
            suffix: Suffix for the config file name
            
        Returns:
            Path to the generated config file
        """
        # Deep copy the base config
        config = yaml.safe_load(yaml.dump(self.base_config))
        
        # Apply hyperparameter modifications
        for param_path, value in hyperparams.items():
            keys = param_path.split('.')
            current = config
            for key in keys[:-1]:
                if key not in current:
                    current[key] = {}
                current = current[key]
            current[keys[-1]] = value
        
        # Generate config file path
        config_name = f"{self.base_config_path.stem}_{suffix}.yaml"
        config_path = self.log_dir / config_name
        
        # Save the modified config
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        return config_path
    
    def run_training(self, config_path: Path, max_epochs: int = 10, 
                    num_train: int = 100000, gpu: bool = True) -> str:
        """
        Run a training job using the salt CLI.
        
        Args:
            config_path: Path to the configuration file
            max_epochs: Maximum number of epochs
            num_train: Number of training samples
            gpu: Whether to use GPU
            
        Returns:
            Job ID or process ID
        """
        # Check if we're in a SLURM environment
        if 'SLURM_JOB_ID' in os.environ:
            return self._submit_slurm_job(config_path, max_epochs, num_train)
        else:
            return self._run_local_job(config_path, max_epochs, num_train, gpu)
    
    def _submit_slurm_job(self, config_path: Path, max_epochs: int, num_train: int) -> str:
        """Submit a SLURM job for training."""
        job_name = f"hpt_{config_path.stem}"
        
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

echo "[INFO] Training {config_path} (job: $SLURM_JOB_ID)"

srun salt fit \\
    --config {config_path} \\
    --trainer.max_epochs {max_epochs} \\
    --data.num_train {num_train} \\
    --force
"""
        
        # Write SLURM script to temporary file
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
    
    def _run_local_job(self, config_path: Path, max_epochs: int, num_train: int, gpu: bool) -> str:
        """Run training job locally."""
        cmd = [
            sys.executable, '-m', 'salt.main',
            'fit',
            '--config', str(config_path),
            '--trainer.max_epochs', str(max_epochs),
            '--data.num_train', str(num_train),
            '--force'
        ]
        
        if not gpu:
            cmd.extend(['--trainer.accelerator', 'cpu'])
        
        print(f"Running local training: {' '.join(cmd)}")
        
        # Run in background
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return str(process.pid)
    
    def grid_search(self, hyperparams: Dict[str, List[Any]], max_epochs: int = 10,
                   num_train: int = 100000, gpu: bool = True) -> Dict[str, Any]:
        """
        Perform grid search over hyperparameters.
        
        Args:
            hyperparams: Dictionary mapping parameter paths to lists of values
            max_epochs: Maximum number of epochs per trial
            num_train: Number of training samples per trial
            gpu: Whether to use GPU
            
        Returns:
            Dictionary with results and job information
        """
        # Generate all combinations
        param_names = list(hyperparams.keys())
        param_values = list(hyperparams.values())
        combinations = list(itertools.product(*param_values))
        
        print(f"Running grid search with {len(combinations)} combinations:")
        for i, combo in enumerate(combinations):
            print(f"  {i+1}. {dict(zip(param_names, combo))}")
        
        # Run all combinations
        jobs = []
        for i, combo in enumerate(tqdm(combinations, desc="Running trials")):
            param_dict = dict(zip(param_names, combo))
            suffix = f"trial_{i+1:03d}"
            
            # Generate config
            config_path = self.generate_config(param_dict, suffix)
            
            # Run training
            job_id = self.run_training(config_path, max_epochs, num_train, gpu)
            
            jobs.append({
                'trial': i + 1,
                'config_path': config_path,
                'hyperparams': param_dict,
                'job_id': job_id,
                'suffix': suffix
            })
        
        # Save job information
        results_file = self.log_dir / 'hyperparameter_tuning_results.json'
        with open(results_file, 'w') as f:
            json.dump({
                'base_config': str(self.base_config_path),
                'hyperparams': hyperparams,
                'jobs': jobs,
                'timestamp': time.time()
            }, f, indent=2)
        
        print(f"\nSubmitted {len(jobs)} jobs. Results saved to {results_file}")
        return {'jobs': jobs, 'results_file': results_file}
    
    def analyze_results(self, results_file: str = None) -> Dict[str, Any]:
        """
        Analyze the results of hyperparameter tuning.
        
        Args:
            results_file: Path to results file (defaults to latest)
            
        Returns:
            Analysis results
        """
        if results_file is None:
            results_file = self.log_dir / 'hyperparameter_tuning_results.json'
        
        with open(results_file, 'r') as f:
            data = json.load(f)
        
        # Find best performing configuration
        best_config = None
        best_metric = float('inf')
        
        for job in data['jobs']:
            # Look for validation loss in the log directory
            log_subdir = self.log_dir / f"lightning_logs/{job['suffix']}"
            if log_subdir.exists():
                # Find the latest version
                versions = [d for d in log_subdir.iterdir() if d.is_dir()]
                if versions:
                    latest_version = max(versions, key=lambda x: x.name)
                    metrics_file = latest_version / 'metrics.json'
                    
                    if metrics_file.exists():
                        with open(metrics_file, 'r') as f:
                            metrics = json.load(f)
                        
                        # Look for validation loss
                        val_loss = None
                        for key, value in metrics.items():
                            if 'val_loss' in key and isinstance(value, (int, float)):
                                val_loss = value
                                break
                        
                        if val_loss is not None and val_loss < best_metric:
                            best_metric = val_loss
                            best_config = job
        
        return {
            'best_config': best_config,
            'best_metric': best_metric,
            'total_trials': len(data['jobs'])
        }

def main():
    parser = argparse.ArgumentParser(description='Hyperparameter tuning for SALT')
    parser.add_argument('--config', required=True, help='Base configuration file')
    parser.add_argument('--log-dir', default='logs', help='Log directory')
    parser.add_argument('--max-epochs', type=int, default=10, help='Maximum epochs per trial')
    parser.add_argument('--num-train', type=int, default=100000, help='Number of training samples')
    parser.add_argument('--no-gpu', action='store_true', help='Disable GPU usage')
    parser.add_argument('--analyze', action='store_true', help='Analyze existing results')
    
    # Hyperparameter arguments
    parser.add_argument('--learning-rate', nargs='+', type=float, help='Learning rate values')
    parser.add_argument('--batch-size', nargs='+', type=int, help='Batch size values')
    parser.add_argument('--weight-decay', nargs='+', type=float, help='Weight decay values')
    parser.add_argument('--alpha', nargs='+', type=float, help='Alpha parameter values')
    
    # MixtureOfGaussians parameters
    parser.add_argument('--m', nargs='+', type=int, help='Number of Gaussians values')
    parser.add_argument('--ordering-loss-penalty', nargs='+', type=float, help='Ordering loss penalty values')
    parser.add_argument('--var-reg-penalty', nargs='+', type=float, help='Variance regularization penalty values')
    parser.add_argument('--weight-reg-penalty', nargs='+', type=float, help='Weight regularization penalty values')
    parser.add_argument('--weight-entropy-penalty', nargs='+', type=float, help='Weight entropy penalty values')
    
    args = parser.parse_args()
    
    # Initialize tuner
    tuner = HyperparameterTuner(args.config, args.log_dir)
    
    if args.analyze:
        # Analyze existing results
        results = tuner.analyze_results()
        print(f"Best configuration: {results['best_config']}")
        print(f"Best validation loss: {results['best_metric']}")
        return
    
    # Build hyperparameters dictionary
    hyperparams = {}
    if args.learning_rate:
        hyperparams['model.lrs_config.max'] = args.learning_rate
    if args.batch_size:
        hyperparams['data.batch_size'] = args.batch_size
    if args.weight_decay:
        hyperparams['model.lrs_config.weight_decay'] = args.weight_decay
    if args.alpha:
        hyperparams['model.alpha'] = args.alpha
    
    # Add MixtureOfGaussians parameters
    if args.m:
        hyperparams['m'] = args.m
    if args.ordering_loss_penalty:
        hyperparams['ordering_loss_penalty'] = args.ordering_loss_penalty
    if args.var_reg_penalty:
        hyperparams['var_reg_penalty'] = args.var_reg_penalty
    if args.weight_reg_penalty:
        hyperparams['weight_reg_penalty'] = args.weight_reg_penalty
    if args.weight_entropy_penalty:
        hyperparams['weight_entropy_penalty'] = args.weight_entropy_penalty
    
    if not hyperparams:
        print("No hyperparameters specified. Use --help to see available options.")
        return
    
    # Run grid search
    results = tuner.grid_search(
        hyperparams,
        max_epochs=args.max_epochs,
        num_train=args.num_train,
        gpu=not args.no_gpu
    )
    
    print(f"Grid search completed. Results saved to {results['results_file']}")

if __name__ == '__main__':
    main() 