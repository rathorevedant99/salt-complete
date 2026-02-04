#!/usr/bin/env python3
"""
Extract all Bayesian optimization results from log directories.
Combines Stage 1, Stage 2, and Stage 3 results into a complete trial history.
"""

import json
import re
from pathlib import Path
import yaml

def extract_params_from_config(config_path):
    """Extract parameters from YAML config file."""
    if not config_path.exists():
        return {}
    
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        params = {}
        
        # Extract parameters that might be in the config
        # This is a best-effort extraction based on known parameter paths
        
        return params
    except Exception as e:
        print(f"Error reading config {config_path}: {e}")
        return {}

def extract_params_from_command(log_dir):
    """Extract parameters from the salt command that was run."""
    # Look for any log files that might contain the command
    for log_file in log_dir.glob("*.out"):
        try:
            with open(log_file, 'r') as f:
                content = f.read()
                # Look for salt fit command
                if 'salt fit' in content:
                    # Extract parameters from command line
                    # This is a simplified extraction - we'll mainly rely on the checkpoint names
                    pass
        except Exception:
            continue
    return {}

def extract_loss_from_checkpoint(log_dir):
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

def get_trial_params_from_config_name(config_name):
    """Extract trial parameters from config filename pattern."""
    # Config files are named like: GN3V00_MOG_BO_bo_trial_XXX.yaml
    match = re.search(r'trial_(\d+)', config_name)
    if match:
        return int(match.group(1))
    return None

def main():
    logs_dir = Path("logs")
    
    # Get all log directories that look like training runs
    log_dirs = [d for d in logs_dir.iterdir() 
                if d.is_dir() and d.name.startswith('GN3V00_MoG_')]
    
    # Sort by creation time
    log_dirs.sort(key=lambda x: x.stat().st_mtime)
    
    print(f"Found {len(log_dirs)} training log directories")
    
    # Extract results from each directory
    all_trials = []
    trial_id = 0
    
    for log_dir in log_dirs:
        print(f"Processing {log_dir.name}...")
        
        # Extract validation loss
        val_loss = extract_loss_from_checkpoint(log_dir)
        if val_loss is None:
            print(f"  No validation loss found, skipping")
            continue
        
        # Try to find the corresponding config file
        config_files = list(logs_dir.glob("GN3V00_MOG_BO_bo_trial_*.yaml"))
        
        # For now, we'll create a trial entry with the loss
        # Parameters will need to be inferred or extracted from existing results
        trial_info = {
            'trial_id': trial_id,
            'val_loss': val_loss,
            'log_dir': str(log_dir),
            'timestamp': log_dir.stat().st_mtime
        }
        
        all_trials.append(trial_info)
        trial_id += 1
        print(f"  Found val_loss: {val_loss:.6f}")
    
    # Load existing results to get parameter information
    results_file = logs_dir / "bayesian_optimization_results.json"
    existing_params = {}
    if results_file.exists():
        with open(results_file, 'r') as f:
            existing_data = json.load(f)
            print(f"Loaded {len(existing_data.get('trials', []))} existing trials with full parameter info")
            
            # Map existing trials by validation loss (approximate matching)
            for trial in existing_data.get('trials', []):
                if trial.get('val_loss') is not None:
                    loss_key = round(trial['val_loss'], 5)  # Round to avoid floating point issues
                    existing_params[loss_key] = trial['params']
    
    # Match extracted trials with existing parameter information
    enhanced_trials = []
    for trial in all_trials:
        loss_key = round(trial['val_loss'], 5)
        if loss_key in existing_params:
            trial['params'] = existing_params[loss_key]
            trial['status'] = 'matched'
        else:
            trial['status'] = 'parameters_missing'
        enhanced_trials.append(trial)
    
    # Find best trial
    valid_trials = [t for t in enhanced_trials if t['val_loss'] is not None]
    if valid_trials:
        best_trial = min(valid_trials, key=lambda x: x['val_loss'])
        best_loss = best_trial['val_loss']
        best_params = best_trial.get('params', {})
    else:
        best_loss = None
        best_params = {}
    
    # Create complete results
    complete_results = {
        'extraction_info': {
            'total_log_dirs': len(log_dirs),
            'trials_with_loss': len(valid_trials),
            'trials_with_params': len([t for t in enhanced_trials if 'params' in t]),
            'extraction_timestamp': logs_dir.stat().st_mtime
        },
        'best_value': best_loss,
        'best_params': best_params,
        'trials': enhanced_trials,
        'summary': {
            'total_trials': len(enhanced_trials),
            'successful_trials': len(valid_trials),
            'best_loss': best_loss,
            'loss_range': [min(t['val_loss'] for t in valid_trials), 
                          max(t['val_loss'] for t in valid_trials)] if valid_trials else None
        }
    }
    
    # Save complete results
    output_file = logs_dir / "extracted_complete_results.json"
    with open(output_file, 'w') as f:
        json.dump(complete_results, f, indent=2)
    
    print(f"\n=== EXTRACTION COMPLETE ===")
    print(f"Total trials found: {len(enhanced_trials)}")
    print(f"Trials with validation loss: {len(valid_trials)}")
    print(f"Trials with parameters: {len([t for t in enhanced_trials if 'params' in t])}")
    if best_loss is not None:
        print(f"Best validation loss: {best_loss:.6f}")
        if best_params:
            print("Best parameters:")
            for name, value in best_params.items():
                print(f"  {name}: {value}")
    print(f"Results saved to: {output_file}")
    
    # Show loss progression
    if valid_trials:
        print(f"\nLoss progression (chronological):")
        for i, trial in enumerate(valid_trials[:10]):  # Show first 10
            print(f"  Trial {i+1}: {trial['val_loss']:.6f}")
        if len(valid_trials) > 10:
            print(f"  ... and {len(valid_trials)-10} more")

if __name__ == "__main__":
    main() 