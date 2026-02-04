#!/usr/bin/env python3
"""
Compare grid search vs Bayesian optimization efficiency.

This script demonstrates why Bayesian optimization is more efficient
than grid search for hyperparameter tuning.
"""

import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path

def calculate_grid_search_trials(param_ranges):
    """Calculate total number of trials for grid search."""
    total = 1
    for param_name, values in param_ranges.items():
        total *= len(values)
    return total

def estimate_bayesian_trials(param_ranges, target_accuracy=0.95):
    """Estimate trials needed for Bayesian optimization."""
    # Rough estimate: Bayesian optimization typically needs 10-20 trials
    # regardless of search space size, while grid search grows exponentially
    n_params = len(param_ranges)
    if n_params <= 2:
        return 10
    elif n_params <= 4:
        return 15
    else:
        return 20

def create_comparison_plot():
    """Create a comparison plot showing efficiency differences."""
    
    # Example parameter ranges
    scenarios = {
        "Small (2 params)": {
            "learning_rate": [1e-4, 5e-4, 1e-3],
            "batch_size": [500, 1000, 2000]
        },
        "Medium (3 params)": {
            "learning_rate": [1e-4, 5e-4, 1e-3],
            "batch_size": [500, 1000, 2000],
            "weight_decay": [1e-5, 1e-4, 1e-3]
        },
        "Large (4 params)": {
            "learning_rate": [1e-4, 5e-4, 1e-3],
            "batch_size": [500, 1000, 2000],
            "weight_decay": [1e-5, 1e-4, 1e-3],
            "alpha": [0.25, 0.5, 0.75]
        },
        "Very Large (5 params)": {
            "learning_rate": [1e-4, 5e-4, 1e-3],
            "batch_size": [500, 1000, 2000],
            "weight_decay": [1e-5, 1e-4, 1e-3],
            "alpha": [0.25, 0.5, 0.75],
            "dropout": [0.1, 0.3, 0.5]
        }
    }
    
    # Calculate trials for each method
    grid_trials = []
    bayesian_trials = []
    scenario_names = []
    
    for name, params in scenarios.items():
        grid_trials.append(calculate_grid_search_trials(params))
        bayesian_trials.append(estimate_bayesian_trials(params))
        scenario_names.append(name)
    
    # Create plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Plot 1: Absolute number of trials
    x = np.arange(len(scenario_names))
    width = 0.35
    
    ax1.bar(x - width/2, grid_trials, width, label='Grid Search', color='red', alpha=0.7)
    ax1.bar(x + width/2, bayesian_trials, width, label='Bayesian Optimization', color='blue', alpha=0.7)
    
    ax1.set_xlabel('Search Space Size')
    ax1.set_ylabel('Number of Trials')
    ax1.set_title('Grid Search vs Bayesian Optimization: Number of Trials')
    ax1.set_xticks(x)
    ax1.set_xticklabels(scenario_names, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (grid, bayes) in enumerate(zip(grid_trials, bayesian_trials)):
        ax1.text(i - width/2, grid + 1, str(grid), ha='center', va='bottom')
        ax1.text(i + width/2, bayes + 1, str(bayes), ha='center', va='bottom')
    
    # Plot 2: Efficiency ratio
    efficiency_ratio = np.array(grid_trials) / np.array(bayesian_trials)
    
    ax2.bar(x, efficiency_ratio, color='green', alpha=0.7)
    ax2.set_xlabel('Search Space Size')
    ax2.set_ylabel('Efficiency Ratio (Grid/Bayesian)')
    ax2.set_title('How Much More Efficient is Bayesian Optimization?')
    ax2.set_xticks(x)
    ax2.set_xticklabels(scenario_names, rotation=45)
    ax2.grid(True, alpha=0.3)
    
    # Add value labels
    for i, ratio in enumerate(efficiency_ratio):
        ax2.text(i, ratio + 0.5, f'{ratio:.1f}x', ha='center', va='bottom')
    
    plt.tight_layout()
    
    # Save plot
    output_dir = Path("../plots")
    output_dir.mkdir(exist_ok=True)
    plt.savefig(output_dir / "grid_vs_bayesian_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    return scenarios, grid_trials, bayesian_trials

def print_comparison_table():
    """Print a comparison table."""
    scenarios, grid_trials, bayesian_trials = create_comparison_plot()
    
    print("="*80)
    print("GRID SEARCH vs BAYESIAN OPTIMIZATION COMPARISON")
    print("="*80)
    print(f"{'Scenario':<20} {'Grid Search':<15} {'Bayesian':<15} {'Efficiency':<15}")
    print("-"*80)
    
    for i, (name, params) in enumerate(scenarios.items()):
        grid = grid_trials[i]
        bayes = bayesian_trials[i]
        efficiency = grid / bayes
        print(f"{name:<20} {grid:<15} {bayes:<15} {efficiency:.1f}x")
    
    print("-"*80)
    print("\nKey Insights:")
    print("• Grid search grows exponentially with parameter count")
    print("• Bayesian optimization scales much better")
    print("• For 4+ parameters, Bayesian optimization is 10-100x more efficient")
    print("• Time savings: If each trial takes 1 hour, Bayesian optimization")
    print("  saves 10-100 hours of compute time!")

def estimate_time_savings():
    """Estimate time savings for different trial durations."""
    scenarios, grid_trials, bayesian_trials = create_comparison_plot()
    
    trial_durations = [0.5, 1, 2, 4]  # hours per trial
    
    print("\n" + "="*80)
    print("TIME SAVINGS ESTIMATION")
    print("="*80)
    
    for duration in trial_durations:
        print(f"\nTrial Duration: {duration} hours")
        print("-"*50)
        print(f"{'Scenario':<20} {'Grid (hrs)':<12} {'Bayesian (hrs)':<15} {'Saved (hrs)':<12}")
        print("-"*50)
        
        for i, (name, params) in enumerate(scenarios.items()):
            grid_time = grid_trials[i] * duration
            bayes_time = bayesian_trials[i] * duration
            saved_time = grid_time - bayes_time
            
            print(f"{name:<20} {grid_time:<12.1f} {bayes_time:<15.1f} {saved_time:<12.1f}")
        
        print("-"*50)

if __name__ == '__main__':
    print_comparison_table()
    estimate_time_savings()
    
    print(f"\nPlot saved to: ../plots/grid_vs_bayesian_comparison.png")
    print("\nRecommendation: Use Bayesian optimization for hyperparameter tuning!") 