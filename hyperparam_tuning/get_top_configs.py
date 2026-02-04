#!/usr/bin/env python3
"""
Extract top N configurations from Bayesian optimization results.
"""

import json
import argparse
from pathlib import Path

def get_top_configs(results_file, top_n=3):
    """Extract top N configurations from results file."""
    
    with open(results_file, 'r') as f:
        data = json.load(f)
    
    # Get all trials with valid validation losses
    valid_trials = [trial for trial in data['trials'] if trial['val_loss'] is not None]
    
    # Sort by validation loss (lower is better)
    sorted_trials = sorted(valid_trials, key=lambda x: x['val_loss'])
    
    print("TOP {} CONFIGURATIONS".format(top_n))
    print("=" * 60)
    
    for i, trial in enumerate(sorted_trials[:top_n]):
        print("\n#{} - Validation Loss: {:.6f}".format(i+1, trial['val_loss']))
        print("   Trial ID: {}".format(trial['trial_id']))
        print("   Parameters:")
        for param_name, value in trial['params'].items():
            print("     {}: {}".format(param_name, value))
        print("   Config file: {}".format(trial['config_path']))
    
    print("\nSummary:")
    print("   Total trials: {}".format(len(data['trials'])))
    print("   Successful trials: {}".format(len(valid_trials)))
    print("   Best validation loss: {:.6f}".format(data['best_value']))
    
    return sorted_trials[:top_n]

def main():
    parser = argparse.ArgumentParser(description='Extract top configurations from BO results')
    parser.add_argument('--results-file', default='logs/bayesian_optimization_results.json',
                       help='Path to results JSON file')
    parser.add_argument('--top-n', type=int, default=3,
                       help='Number of top configurations to show')
    
    args = parser.parse_args()
    
    if not Path(args.results_file).exists():
        print("Results file not found: {}".format(args.results_file))
        return
    
    get_top_configs(args.results_file, args.top_n)

if __name__ == '__main__':
    main() 