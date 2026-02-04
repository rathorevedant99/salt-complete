#!/usr/bin/env python3
"""
Analyze hyperparameter tuning results for SALT.

This script reads training logs and finds the best performing configuration.
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Any, Optional
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

class ResultsAnalyzer:
    def __init__(self, log_dir: str = "logs"):
        """
        Initialize the results analyzer.
        
        Args:
            log_dir: Directory containing training logs
        """
        self.log_dir = Path(log_dir)
        self.results = []
    
    def extract_hyperparameters_from_suffix(self, suffix: str) -> Dict[str, Any]:
        """Extract hyperparameters from log directory suffix."""
        params = {}
        
        # Parse suffix like "hpt_lr0.0001_bs1000_wd1e-05_a0.5"
        if suffix.startswith("hpt_"):
            parts = suffix[4:].split("_")
            for part in parts:
                if part.startswith("lr"):
                    params['learning_rate'] = float(part[2:])
                elif part.startswith("bs"):
                    params['batch_size'] = int(part[2:])
                elif part.startswith("wd"):
                    params['weight_decay'] = float(part[2:])
                elif part.startswith("a"):
                    params['alpha'] = float(part[1:])
        
        return params
    
    def find_best_validation_loss(self, log_dir: Path) -> Optional[float]:
        """Find the best validation loss from training logs."""
        if not log_dir.exists():
            return None
        
        # Look for Lightning log directories
        lightning_dirs = [d for d in log_dir.iterdir() if d.is_dir() and d.name.startswith("lightning_logs")]
        
        if not lightning_dirs:
            return None
        
        best_loss = float('inf')
        
        for lightning_dir in lightning_dirs:
            # Find version directories
            version_dirs = [d for d in lightning_dir.iterdir() if d.is_dir()]
            
            for version_dir in version_dirs:
                # Look for metrics file
                metrics_file = version_dir / "metrics.json"
                if metrics_file.exists():
                    try:
                        with open(metrics_file, 'r') as f:
                            metrics = json.load(f)
                        
                        # Find validation loss
                        for key, value in metrics.items():
                            if 'val_loss' in key and isinstance(value, (int, float)):
                                if value < best_loss:
                                    best_loss = value
                    except (json.JSONDecodeError, KeyError):
                        continue
        
        return best_loss if best_loss != float('inf') else None
    
    def analyze_logs(self) -> List[Dict[str, Any]]:
        """Analyze all training logs and extract results."""
        results = []
        
        # Look for log directories with hyperparameter tuning suffixes
        for log_subdir in self.log_dir.iterdir():
            if not log_subdir.is_dir():
                continue
            
            # Check if this looks like a hyperparameter tuning run
            if "hpt_" in log_subdir.name or any(param in log_subdir.name for param in ["lr", "bs", "wd", "a"]):
                suffix = log_subdir.name
                params = self.extract_hyperparameters_from_suffix(suffix)
                
                if params:
                    best_loss = self.find_best_validation_loss(log_subdir)
                    
                    if best_loss is not None:
                        results.append({
                            'suffix': suffix,
                            'best_val_loss': best_loss,
                            **params
                        })
        
        return results
    
    def create_results_dataframe(self, results: List[Dict[str, Any]]) -> pd.DataFrame:
        """Create a pandas DataFrame from results."""
        if not results:
            return pd.DataFrame()
        
        df = pd.DataFrame(results)
        df = df.sort_values('best_val_loss')
        return df
    
    def plot_results(self, df: pd.DataFrame, output_dir: str = "plots"):
        """Create visualization plots of the results."""
        if df.empty:
            print("No results to plot")
            return
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Set up plotting style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 1. Learning rate vs validation loss
        if 'learning_rate' in df.columns:
            plt.figure(figsize=(10, 6))
            plt.scatter(df['learning_rate'], df['best_val_loss'], alpha=0.7, s=100)
            plt.xlabel('Learning Rate')
            plt.ylabel('Best Validation Loss')
            plt.title('Learning Rate vs Validation Loss')
            plt.xscale('log')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(output_path / 'learning_rate_vs_loss.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 2. Batch size vs validation loss
        if 'batch_size' in df.columns:
            plt.figure(figsize=(10, 6))
            plt.scatter(df['batch_size'], df['best_val_loss'], alpha=0.7, s=100)
            plt.xlabel('Batch Size')
            plt.ylabel('Best Validation Loss')
            plt.title('Batch Size vs Validation Loss')
            plt.xscale('log')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(output_path / 'batch_size_vs_loss.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 3. Weight decay vs validation loss
        if 'weight_decay' in df.columns:
            plt.figure(figsize=(10, 6))
            plt.scatter(df['weight_decay'], df['best_val_loss'], alpha=0.7, s=100)
            plt.xlabel('Weight Decay')
            plt.ylabel('Best Validation Loss')
            plt.title('Weight Decay vs Validation Loss')
            plt.xscale('log')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(output_path / 'weight_decay_vs_loss.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 4. Alpha vs validation loss
        if 'alpha' in df.columns:
            plt.figure(figsize=(10, 6))
            plt.scatter(df['alpha'], df['best_val_loss'], alpha=0.7, s=100)
            plt.xlabel('Alpha')
            plt.ylabel('Best Validation Loss')
            plt.title('Alpha vs Validation Loss')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(output_path / 'alpha_vs_loss.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 5. Heatmap of learning rate vs batch size
        if 'learning_rate' in df.columns and 'batch_size' in df.columns:
            plt.figure(figsize=(12, 8))
            pivot_table = df.pivot_table(
                values='best_val_loss', 
                index='batch_size', 
                columns='learning_rate', 
                aggfunc='mean'
            )
            sns.heatmap(pivot_table, annot=True, fmt='.4f', cmap='viridis_r')
            plt.title('Validation Loss Heatmap: Learning Rate vs Batch Size')
            plt.xlabel('Learning Rate')
            plt.ylabel('Batch Size')
            plt.tight_layout()
            plt.savefig(output_path / 'lr_bs_heatmap.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def generate_report(self, df: pd.DataFrame, output_file: str = "hyperparameter_analysis_report.txt"):
        """Generate a text report of the analysis."""
        with open(output_file, 'w') as f:
            f.write("Hyperparameter Tuning Analysis Report\n")
            f.write("=====================================\n\n")
            
            if df.empty:
                f.write("No results found.\n")
                return
            
            f.write(f"Total trials analyzed: {len(df)}\n\n")
            
            # Best configuration
            best_config = df.iloc[0]
            f.write("Best Configuration:\n")
            f.write("-------------------\n")
            f.write(f"Validation Loss: {best_config['best_val_loss']:.6f}\n")
            for col in df.columns:
                if col not in ['suffix', 'best_val_loss']:
                    f.write(f"{col}: {best_config[col]}\n")
            f.write(f"Log Directory: {best_config['suffix']}\n\n")
            
            # Summary statistics
            f.write("Summary Statistics:\n")
            f.write("------------------\n")
            f.write(f"Best validation loss: {df['best_val_loss'].min():.6f}\n")
            f.write(f"Worst validation loss: {df['best_val_loss'].max():.6f}\n")
            f.write(f"Mean validation loss: {df['best_val_loss'].mean():.6f}\n")
            f.write(f"Std validation loss: {df['best_val_loss'].std():.6f}\n\n")
            
            # Top 5 configurations
            f.write("Top 5 Configurations:\n")
            f.write("--------------------\n")
            for i, (_, row) in enumerate(df.head(5).iterrows()):
                f.write(f"{i+1}. Loss: {row['best_val_loss']:.6f} | ")
                params = []
                for col in df.columns:
                    if col not in ['suffix', 'best_val_loss']:
                        params.append(f"{col}={row[col]}")
                f.write(" | ".join(params))
                f.write(f" | {row['suffix']}\n")
            f.write("\n")
            
            # Parameter ranges
            f.write("Parameter Ranges Tested:\n")
            f.write("----------------------\n")
            for col in df.columns:
                if col not in ['suffix', 'best_val_loss']:
                    f.write(f"{col}: {df[col].min()} to {df[col].max()}\n")
        
        print(f"Report saved to {output_file}")

def main():
    parser = argparse.ArgumentParser(description='Analyze hyperparameter tuning results')
    parser.add_argument('--log-dir', default='logs', help='Directory containing training logs')
    parser.add_argument('--output-dir', default='plots', help='Directory to save plots')
    parser.add_argument('--report-file', default='hyperparameter_analysis_report.txt', 
                       help='Output file for text report')
    parser.add_argument('--no-plots', action='store_true', help='Skip generating plots')
    
    args = parser.parse_args()
    
    # Initialize analyzer
    analyzer = ResultsAnalyzer(args.log_dir)
    
    print(f"Analyzing logs in {args.log_dir}...")
    
    # Analyze logs
    results = analyzer.analyze_logs()
    
    if not results:
        print("No hyperparameter tuning results found.")
        return
    
    print(f"Found {len(results)} hyperparameter tuning runs.")
    
    # Create DataFrame
    df = analyzer.create_results_dataframe(results)
    
    # Generate report
    analyzer.generate_report(df, args.report_file)
    
    # Create plots
    if not args.no_plots:
        print(f"Generating plots in {args.output_dir}...")
        analyzer.plot_results(df, args.output_dir)
    
    # Print summary
    print("\nSummary:")
    print(f"Best validation loss: {df['best_val_loss'].min():.6f}")
    best_config = df.iloc[0]
    print("Best configuration:")
    for col in df.columns:
        if col not in ['suffix', 'best_val_loss']:
            print(f"  {col}: {best_config[col]}")
    print(f"  Log directory: {best_config['suffix']}")

if __name__ == '__main__':
    main() 