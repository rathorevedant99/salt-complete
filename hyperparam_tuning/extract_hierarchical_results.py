#!/usr/bin/env python3
"""
Extract Bayesian optimization results from hierarchical log directories.
Reconstructs the complete trial history with hyperparameters and validation losses.
"""

import json
import re
import yaml
from pathlib import Path
from typing import Dict, List, Optional

def extract_hyperparams_from_config(config_path: Path) -> Dict[str, float]:
    """Extract hyperparameters from training config YAML file."""
    if not config_path.exists():
        return {}
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        params = {}
        
        # Extract batch_size from data config
        if 'data' in config and 'batch_size' in config['data']:
            params['batch_size'] = float(config['data']['batch_size'])
        
        # Extract learning rate from optimizer config - look for max lr
        if 'model' in config and 'lrs_config' in config['model']:
            lrs = config['model']['lrs_config']
            if 'max' in lrs:
                params['learning_rate'] = float(lrs['max'])
            # if 'weight_decay' in lrs:
            #     params['weight_decay'] = float(lrs['weight_decay'])
        
        # Extract alpha from model config
        # if 'model' in config and 'alpha' in config['model']:
        #     params['alpha'] = float(config['model']['alpha'])
        
        # Extract task-specific parameters from MixtureOfGaussiansTask
        # Path: model.model.tasks.init_args.modules
        try:
            tasks_modules = config['model']['model']['init_args']['tasks']['init_args']['modules']
            for i, task in enumerate(tasks_modules):
                if 'class_path' in task and task['class_path'] == 'salt.models.MixtureOfGaussiansTask':
                    if 'init_args' in task:
                        task_config = task['init_args']
                        
                        # Extract MoG-specific parameters
                        if 'ordering_loss_penalty' in task_config:
                            params['ordering_loss_penalty'] = float(task_config['ordering_loss_penalty'])
                        if 'var_reg_penalty' in task_config:
                            params['var_reg_penalty'] = float(task_config['var_reg_penalty'])
                        if 'weight_reg_penalty' in task_config:
                            params['weight_reg_penalty'] = float(task_config['weight_reg_penalty'])
                        if 'weight_entropy_penalty' in task_config:
                            params['weight_entropy_penalty'] = float(task_config['weight_entropy_penalty'])
                        if 'gamma' in task_config:
                            params['gamma'] = float(task_config['gamma'])
                        # if 'm' in task_config:
                        #     params['m'] = float(task_config['m'])
                        
                        # Extract dropout from MoG task's dense_config
                        if 'dense_config' in task_config and 'dropout' in task_config['dense_config']:
                            params['dropout'] = float(task_config['dense_config']['dropout'])
        except KeyError as e:
            pass  # Silently handle missing keys
        except Exception as e:
            pass  # Silently handle other errors
        
        return params
        
    except Exception as e:
        print(f"Error reading config {config_path}: {e}")
        return {}

def extract_loss_from_checkpoint(log_dir: Path) -> Optional[float]:
    """Extract validation loss from checkpoint filename."""
    ckpt_dir = log_dir / "ckpts"
    if not ckpt_dir.exists():
        return None
    
    # Find the latest checkpoint
    ckpt_files = list(ckpt_dir.glob("*.ckpt"))
    if not ckpt_files:
        return None
    
    # Get the latest checkpoint by name (they include epoch info)
    latest_ckpt = max(ckpt_files, key=lambda x: x.name)
    
    # Extract validation loss from filename
    match = re.search(r'val_loss=([-0-9.]+)', latest_ckpt.name)
    if match:
        val_loss_str = match.group(1).rstrip('.')
        return float(val_loss_str)
    
    return None

def main():
    logs_dir = Path("logs")
    
    # Get all log directories that look like training runs
    log_dirs = [d for d in logs_dir.iterdir() 
                if d.is_dir() and d.name.startswith('GN3V00_MoG_')]
    
    # Sort by creation time (chronological order)
    log_dirs.sort(key=lambda x: x.stat().st_mtime)
    
    print(f"Found {len(log_dirs)} training log directories")
    print("Extracting hyperparameters and validation losses...")
    
    # Extract results from each directory
    all_trials = []
    trial_id = 0
    
    for log_dir in log_dirs:
        print(f"\nProcessing {log_dir.name}...")
        
        # Extract validation loss from checkpoint
        val_loss = extract_loss_from_checkpoint(log_dir)
        if val_loss is None:
            print(f"  ❌ No validation loss found, skipping")
            continue
        print(f"  ✅ val_loss: {val_loss:.6f}")
        
        # Extract hyperparameters from config
        config_path = log_dir / "config.yaml"
        params = extract_hyperparams_from_config(config_path)
        print(f"  DEBUG: params = {params}")
        if not params or len(params) == 0:
            print(f"  ⚠️  No hyperparameters found in config")
            continue
            
        print(f"  ✅ Found {len(params)} hyperparameters:")
        for name, value in params.items():
            print(f"      {name}: {value}")
        
        # Create trial entry
        trial_info = {
            'trial_id': trial_id,
            'params': params,
            'val_loss': val_loss,
            'job_result': 'completed',
            'config_path': str(log_dir / "config.yaml"),
            'log_dir': str(log_dir),
            'timestamp': log_dir.stat().st_mtime
        }
        
        all_trials.append(trial_info)
        trial_id += 1
    
    if not all_trials:
        print("❌ No valid trials found!")
        return
    
    # Find best trial
    best_trial = min(all_trials, key=lambda x: x['val_loss'])
    best_loss = best_trial['val_loss']
    best_params = best_trial['params']
    
    # Get parameter names and bounds (from first trial that has all params)
    all_param_names = set()
    for trial in all_trials:
        all_param_names.update(trial['params'].keys())
    
    param_names = sorted(list(all_param_names))
    
    # Create bounds (approximate from observed values)
    param_bounds = {}
    for param_name in param_names:
        values = [trial['params'].get(param_name) for trial in all_trials if param_name in trial['params']]
        if values:
            param_bounds[param_name] = [min(values), max(values)]
    
    # Create complete results in the expected format
    complete_results = {
        'best_params': [best_params.get(name, 0.0) for name in param_names],
        'best_value': best_loss,
        'trials': all_trials,
        'successful_trials': all_trials,
        'failed_trials': [],
        'param_names': param_names,
        'param_bounds': param_bounds,
        'timestamp': max(trial['timestamp'] for trial in all_trials),
        'method': 'hierarchical_extracted',
        'summary': {
            'total_trials': len(all_trials),
            'successful_trials': len(all_trials),
            'failed_trials': 0,
            'success_rate': 1.0,
            'best_loss': best_loss,
            'loss_range': [min(t['val_loss'] for t in all_trials), 
                          max(t['val_loss'] for t in all_trials)]
        }
    }
    
    # Save complete results
    output_file = logs_dir / "bayesian_optimization_results.json"
    with open(output_file, 'w') as f:
        json.dump(complete_results, f, indent=2)
    
    print(f"\n{'='*60}")
    print("EXTRACTION COMPLETE!")
    print(f"{'='*60}")
    print(f"Total trials extracted: {len(all_trials)}")
    print(f"Best validation loss: {best_loss:.6f}")
    print("Best parameters:")
    for name, value in best_params.items():
        print(f"  {name}: {value}")
    print(f"\nLoss statistics:")
    losses = [t['val_loss'] for t in all_trials]
    print(f"  Range: [{min(losses):.6f}, {max(losses):.6f}]")
    print(f"  Mean: {sum(losses)/len(losses):.6f}")
    print(f"\nResults saved to: {output_file}")
    
    # Show trial progression
    print(f"\nTrial progression (chronological):")
    for i, trial in enumerate(all_trials[:10]):  # Show first 10
        print(f"  Trial {i+1:2d}: val_loss={trial['val_loss']:8.6f}")
    if len(all_trials) > 10:
        print(f"  ... and {len(all_trials)-10} more trials")

if __name__ == "__main__":
    main() 