#!/usr/bin/env python3
"""
Extract top-k results from bayesian_optimization_results.json
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Any


def extract_top_results(results_file: str, k: int = 5, sort_by: str = "val_loss") -> List[Dict[str, Any]]:
    """
    Extract top-k results from Bayesian optimization results.
    
    Args:
        results_file: Path to bayesian_optimization_results.json
        k: Number of top results to extract
        sort_by: Field to sort by (default: "val_loss")
    
    Returns:
        List of top-k trial results
    """
    # Load results
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    # Get trials and filter out failed ones
    trials = results.get('trials', [])
    valid_trials = [trial for trial in trials if trial.get('val_loss') is not None]
    
    if not valid_trials:
        print("No valid trials found!")
        return []
    
    # Sort by validation loss (lower is better)
    valid_trials.sort(key=lambda x: x.get('val_loss', float('inf')))
    
    # Return top-k
    return valid_trials[:k]


def print_results(trials: List[Dict[str, Any]], k: int):
    """Print results in a nice format."""
    print(f"\n{'='*60}")
    print(f"TOP {k} BAYESIAN OPTIMIZATION RESULTS")
    print(f"{'='*60}")
    
    for i, trial in enumerate(trials, 1):
        val_loss = trial.get('val_loss', 'N/A')
        params = trial.get('params', {})
        trial_id = trial.get('trial_id', 'N/A')
        
        print(f"\n{i}. Trial {trial_id} - Validation Loss: {val_loss:.6f}")
        print(f"   Parameters:")
        for param_name, param_value in params.items():
            if isinstance(param_value, float):
                print(f"     {param_name}: {param_value:.6f}")
            else:
                print(f"     {param_name}: {param_value}")
    
    print(f"\n{'='*60}")


def main():
    parser = argparse.ArgumentParser(description='Extract top-k results from Bayesian optimization')
    parser.add_argument('--results-file', default='logs/bayesian_optimization_results.json',
                       help='Path to bayesian_optimization_results.json')
    parser.add_argument('--k', type=int, default=5, help='Number of top results to show')
    parser.add_argument('--sort-by', default='val_loss', help='Field to sort by')
    
    args = parser.parse_args()
    
    # Check if file exists
    if not Path(args.results_file).exists():
        print(f"Error: Results file '{args.results_file}' not found!")
        return
    
    # Extract top results
    top_results = extract_top_results(args.results_file, args.k, args.sort_by)
    
    if top_results:
        print_results(top_results, args.k)
    else:
        print("No results to display.")


if __name__ == '__main__':
    main() 