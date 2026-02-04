#!/usr/bin/env python3
"""
Standalone script to fit JES calibrator from an existing checkpoint.

This script loads a trained model from a checkpoint, runs inference on validation data,
and fits JES calibrators for MixtureOfGaussiansTask tasks.

Usage:
    python -m salt.fit_jes_calibrator --config logs/run/config.yaml
    # Calibrator saved to logs/run/jes_calibrator.pkl
    # Automatically used during: salt test --config logs/run/config.yaml
"""

import argparse
import pickle
from pathlib import Path
from collections import defaultdict

import torch
import numpy as np
import yaml
from lightning import LightningModule
from tqdm import tqdm

from scipy.interpolate import interp1d
from salt.data.datamodules import SaltDataModule
from salt.modelwrapper import ModelWrapper
from salt.models.task import MixtureOfGaussiansTask


def fit_jes_correction(r_pred, pt_truth, n_bins=20):
    """Fit JES correction based on predicted response ratios and truth pT.
    
    Parameters
    ----------
    r_pred : np.ndarray
        Predicted response ratios (truth_pT / reco_pT)
    pt_truth : np.ndarray  
        Truth pT values used for binning the calibrator
    n_bins : int
        Number of pT bins for the calibrator
        
    Returns
    -------
    callable
        JES calibrator function that takes pT and returns correction factors
    """
    # Create pT bins (log-spaced for better coverage)
    pt_min, pt_max = pt_truth.min(), pt_truth.max()
    pt_bins = np.logspace(np.log10(pt_min), np.log10(pt_max), n_bins + 1)
    pt_centers = np.sqrt(pt_bins[:-1] * pt_bins[1:])  # Geometric mean of bin edges
    
    # Calculate median response in each bin
    bin_indices = np.digitize(pt_truth, pt_bins) - 1
    bin_indices = np.clip(bin_indices, 0, n_bins - 1)  # Handle edge cases
    
    median_responses = []
    for i in range(n_bins):
        mask = bin_indices == i
        if mask.sum() > 0:
            median_responses.append(np.median(r_pred[mask]))
        else:
            # Mark empty bins for interpolation later
            median_responses.append(np.nan)
    
    median_responses = np.array(median_responses)
    
    # Handle empty bins by interpolating from neighboring bins
    if np.isnan(median_responses).any():
        valid_mask = ~np.isnan(median_responses)
        if valid_mask.sum() >= 2:
            # Interpolate empty bins from valid neighbors
            valid_centers = pt_centers[valid_mask]
            valid_responses = median_responses[valid_mask]
            
            # Use linear interpolation, with extrapolation for edge bins
            interpolator = interp1d(
                valid_centers, valid_responses, 
                kind='linear', fill_value='extrapolate'
            )
            median_responses[~valid_mask] = interpolator(pt_centers[~valid_mask])
            
            print(f"    - Interpolated {(~valid_mask).sum()} empty bins from neighbors")
        else:
            # Fallback: use global median if too few valid bins
            global_median = np.median(r_pred)
            median_responses[np.isnan(median_responses)] = global_median
            print(f"    - Filled {np.isnan(median_responses).sum()} empty bins with global median: {global_median:.3f}")
    
    # Correction factor is 1 / median_response
    # This corrects the bias: corrected_prediction = prediction * correction_factor
    correction_factors = 1.0 / median_responses
    
    # Create interpolator for smooth corrections
    jes_calibrator = interp1d(
        pt_centers, 
        correction_factors, 
        kind='linear', 
        bounds_error=False,
        fill_value=(correction_factors[0], correction_factors[-1])  # Extrapolate with edge values
    )
    
    return jes_calibrator


def load_model_from_checkpoint(config_path: str, ckpt_path: str) -> tuple[LightningModule, SaltDataModule]:
    """Load model and datamodule from config and checkpoint."""
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create datamodule but override num_val to use full validation dataset
    # This ensures we use ALL validation data for the best possible calibrator
    data_config = config['data'].copy()
    data_config['num_val'] = -1  # Use full validation dataset for calibrator fitting
    datamodule = SaltDataModule(**data_config)
    
    # Load model from checkpoint - just specify the path, let Lightning handle the config
    model = ModelWrapper.load_from_checkpoint(ckpt_path)
    
    return model, datamodule


def fit_jes_calibrator_from_checkpoint(
    config_path: str,
    ckpt_path: str = None,
    output_path: str = None,
    n_bins: int = 20,
    pt_variable: str = "pt_btagJes"
):
    """Fit JES calibrator from existing checkpoint.
    
    Parameters
    ----------
    config_path : str
        Path to the config file (logs/run/config.yaml)
    ckpt_path : str, optional
        Path to checkpoint file. If None, uses best checkpoint from config directory.
    output_path : str, optional
        Path to save calibrator. If None, saves to config directory.
    n_bins : int
        Number of pT bins for calibration
    pt_variable : str
        Name of pT variable in the data
    """
    config_path = Path(config_path)
    
    # Auto-determine checkpoint path if not provided
    if ckpt_path is None:
        from salt.utils.cli import get_best_epoch
        ckpt_path = get_best_epoch(config_path)
        print(f"[INFO] Using best checkpoint: {ckpt_path}")
    
    # Auto-determine output path if not provided
    if output_path is None:
        output_path = config_path.parent / "jes_calibrator.pkl"
    
    print(f"[INFO] Loading model from: {ckpt_path}")
    print(f"[INFO] Using config: {config_path}")
    print(f"[INFO] Output will be saved to: {output_path}")
    
    try:
        # Load model and datamodule
        model, datamodule = load_model_from_checkpoint(str(config_path), ckpt_path)
        
        # Set model to eval mode and handle precision
        model.eval()
        
        # Find MixtureOfGaussiansTask tasks
        mog_tasks = [
            task for task in model.model.tasks 
            if isinstance(task, MixtureOfGaussiansTask)
        ]
        
        if not mog_tasks:
            print("[ERROR] No MixtureOfGaussiansTask tasks found in the model")
            return
        
        print(f"[INFO] Found {len(mog_tasks)} MixtureOfGaussiansTask(s):")
        for task in mog_tasks:
            print(f"  - {task.name} (targets: {task.targets})")
        
        # Setup datamodule and get validation dataloader
        # Set a dummy trainer to avoid the is_global_zero error
        class DummyTrainer:
            is_global_zero = True
            fast_dev_run = False
        
        datamodule.trainer = DummyTrainer()
        datamodule.setup('fit')  # Use 'fit' to set up both train and val datasets
        val_dataloader = datamodule.val_dataloader()
        device = next(model.parameters()).device
        
        # Collect predictions and truth data
        all_predictions = defaultdict(list)
        all_pt_truth = []
        
        print(f"[DEBUG] Starting to process {len(val_dataloader)} validation batches...")
        
        with torch.no_grad():
            # Use autocast to match training conditions
            with torch.cuda.amp.autocast(enabled=True):
                for batch_idx, batch in enumerate(tqdm(val_dataloader, desc="Processing validation batches")):
                    inputs, pad_masks, labels = batch
                    
                    # Move to device
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    if pad_masks:
                        pad_masks = {k: v.to(device) for k, v in pad_masks.items()}
                    if labels:
                        labels = {k: {kk: vv.to(device) for kk, vv in v.items()} 
                                for k, v in labels.items()}
                    
                    # Forward pass using the Lightning module's forward method
                    model_output = model.forward(inputs, pad_masks, labels)
                    
                    # Handle different return formats (training vs inference)
                    if isinstance(model_output, tuple):
                        preds = model_output[0]  # (preds, loss) during training
                    else:
                        preds = model_output     # just preds during inference
                    
                    # Extract predictions and truth pT for each MoG task
                    batch_has_valid_predictions = False
                    if batch_idx < 5:  # Debug first few batches
                        print(f"[DEBUG] Batch {batch_idx}: preds keys = {list(preds.keys())}")
                        
                    for task in mog_tasks:
                        input_name = task.input_name
                        if batch_idx < 5:
                            print(f"[DEBUG] Batch {batch_idx}: Task {task.name}, input_name = {input_name}")
                            if input_name in preds:
                                print(f"[DEBUG] Batch {batch_idx}: preds[{input_name}] keys = {list(preds[input_name].keys())}")
                                
                        task_preds = preds[input_name][task.name]
                        
                        # Check for NaN values in predictions
                        if torch.isnan(task_preds).any():
                            if batch_idx < 5:
                                print(f"[DEBUG] Batch {batch_idx}: Task {task.name} has NaN predictions, skipping")
                            continue
                        
                        # Get H5 outputs (use weighted means instead of medians to avoid Newton solver issues)
                        try:
                            h5_outputs = task.get_h5(task_preds, labels, use_medians=False)
                            main_predictions = h5_outputs[0]  # main array with weighted means
                        except Exception:
                            continue
                        
                        # Extract the predictions for each target
                        for i, target in enumerate(task.targets):
                            field_name = f"{task.model_name}_{target}"
                            if field_name in main_predictions.dtype.names:
                                pred_values = main_predictions[field_name]
                                # Use model_name instead of task.name for consistency with column naming
                                all_predictions[f"{task.model_name}_{target}"].append(pred_values)
                                batch_has_valid_predictions = True
                                if batch_idx < 5:
                                    print(f"[DEBUG] Batch {batch_idx}: Successfully collected {len(pred_values)} predictions for {field_name}")
                            else:
                                if batch_idx < 5:
                                    print(f"[DEBUG] Batch {batch_idx}: Field {field_name} not found in dtype.names: {list(main_predictions.dtype.names)}")
                    
                    # Only collect truth pT if we collected valid predictions for this batch
                    if batch_has_valid_predictions:
                        global_object = model.model.global_object
                        if global_object in labels and pt_variable in labels[global_object]:
                            pt_truth_batch = labels[global_object][pt_variable].cpu().numpy()
                            all_pt_truth.append(pt_truth_batch)
                        
                # Break early if we're getting all NaNs to avoid endless output
                if batch_idx >= 5 and len(all_predictions) == 0:
                    print(f"[ERROR] First {batch_idx+1} batches all have NaN predictions. This checkpoint may be corrupted.")
                    print("Try:")
                    print("1. A different checkpoint:")
                    print("   ls /home/xucabvsr/salt/logs/GN3V00_MoG_GN3V00_MoG_Final/ckpts/")
                    print("2. Auto-detect best checkpoint:")
                    print(f"   python -m salt.fit_jes_calibrator --config {config_path}")
                    return
        
        # Validate collected data
        print(f"\n[DEBUG] Validation complete. Collected data:")
        print(f"  - Predictions keys: {list(all_predictions.keys())}")
        print(f"  - Number of prediction batches per key: {[len(pred_list) for pred_list in all_predictions.values()]}")
        print(f"  - Number of truth pT batches: {len(all_pt_truth)}")
        
        if not all_predictions:
            print("\n[ERROR] No predictions collected! Check that:")
            print("  1. Model has MixtureOfGaussiansTask tasks")
            print("  2. Model forward pass produces valid outputs")
            print("  3. H5 conversion succeeds")
            return
        
        if not all_pt_truth:
            print(f"\n[ERROR] No truth pT data collected! Check that '{pt_variable}' exists in labels")
            return
        
        # Concatenate all predictions and truth values
        print(f"[DEBUG] Concatenating {len(all_pt_truth)} truth pT batches...")
        all_pt_truth = np.concatenate(all_pt_truth, axis=0)
        print(f"[DEBUG] Total truth pT samples: {len(all_pt_truth)}")
        
        # Check each prediction key
        for pred_key, pred_list in all_predictions.items():
            total_pred_samples = sum(len(batch) for batch in pred_list)
            print(f"[DEBUG] {pred_key}: {len(pred_list)} batches, {total_pred_samples} total samples")
        
        print(f"\n[INFO] Fitting JES calibrators with {n_bins} pT bins...")
        print(f"[INFO] MoG outputs absolute truth pT after scaling, converting to ratios for calibration")
        
        # Fit calibrator for each MoG task and target
        calibrators = {}
        for pred_key, pred_list in all_predictions.items():
            pred_array = np.concatenate(pred_list, axis=0)  # This is predicted response ratio
            
            print(f"\n  Fitting calibrator for {pred_key}:")
            print(f"    - {len(pred_array)} validation samples")
            print(f"    - Reco pT range: {all_pt_truth.min():.1f} - {all_pt_truth.max():.1f} GeV")
            print(f"    - Predicted response ratio range: {pred_array.min():.3f} - {pred_array.max():.3f}")
            
            # Convert absolute predictions to response ratios for calibrator fitting
            response_ratios = pred_array / all_pt_truth  # pred_truth_pT / reco_pT
            print(f"    - Converted to response ratios: {response_ratios.min():.3f} - {response_ratios.max():.3f}")
            print(f"    - Median response ratio: {np.median(response_ratios):.3f}")
            
            try:
                # Fit calibrator on the response ratios
                calibrator = fit_jes_correction(response_ratios, all_pt_truth, n_bins=n_bins)
                calibrators[pred_key] = calibrator
                
                # Test calibrator on a few points
                test_pts = np.array([30, 50, 100, 200])
                test_pts = test_pts[(test_pts >= all_pt_truth.min()) & (test_pts <= all_pt_truth.max())]
                if len(test_pts) > 0:
                    corrections = calibrator(test_pts)
                    print(f"    - Sample corrections: {dict(zip(test_pts, corrections))}")
                print("    ✓ Success")
                
            except Exception as e:
                print(f"    ✗ ERROR: Failed to fit calibrator: {e}")
                continue
        
        if calibrators:
            # Save calibrators
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, "wb") as f:
                pickle.dump(calibrators, f)
            
            print(f"\n[INFO] ✓ Saved JES calibrators to: {output_path}")
            print(f"[INFO] ✓ Contains calibrators for: {list(calibrators.keys())}")
            print(f"\n[INFO] Usage during test:")
            print(f"    salt test --config {config_path} --jes-calibrator {output_path}")
            
        else:
            print("\n[ERROR] ✗ No calibrators were successfully fitted")
            
    except Exception as e:
        print(f"\n[ERROR] ✗ Failed to fit JES calibrator: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description="Fit JES calibrator from existing checkpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use best checkpoint automatically
  python -m salt.fit_jes_calibrator --config logs/run/config.yaml
  
  # Specify specific checkpoint
  python -m salt.fit_jes_calibrator --config logs/run/config.yaml --ckpt_path logs/run/ckpts/epoch=050-val_loss=0.12345.ckpt
  
  # Custom output path and bins
  python -m salt.fit_jes_calibrator --config logs/run/config.yaml --output my_calibrator.pkl --n_bins 30
        """)
    
    parser.add_argument("--config", required=True, help="Path to config file (logs/run/config.yaml)")
    parser.add_argument("--ckpt_path", help="Path to checkpoint file (auto-detects best if not provided)")
    parser.add_argument("--output", help="Output path for calibrator (default: config_dir/jes_calibrator.pkl)")
    parser.add_argument("--n_bins", type=int, default=20, help="Number of pT bins for calibration (default: 20)")
    parser.add_argument("--pt_variable", default="pt_btagJes", help="Name of pT variable in data (default: 'pt_btagJes')")
    
    args = parser.parse_args()
    
    fit_jes_calibrator_from_checkpoint(
        config_path=args.config,
        ckpt_path=args.ckpt_path,
        output_path=args.output,
        n_bins=args.n_bins,
        pt_variable=args.pt_variable
    )


if __name__ == "__main__":
    main() 