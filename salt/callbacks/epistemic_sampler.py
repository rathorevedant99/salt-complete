from __future__ import annotations

import contextlib
import time
from collections import defaultdict
from typing import Dict, List

import torch
from lightning import Callback, LightningModule, Trainer

from salt.models.task import MixtureOfGaussiansTask, GeneralizedNormalRegressionTask


class EpistemicSampler(Callback):
    """Compute Monte Carlo (MC) dropout epistemic variance at test time.

    Assumptions:
      - A standard forward (with dropout OFF) already happened in `test_step`
        and produced `outputs` (a nested dict from SALT).
      - We will run **K = n_samples** additional forwards with dropout **ON**,
        compute the mixture mean per pass, then report:
          * preds[input][task + "_epi"]      — epistemic variance  (B,T)
          * preds[input][task + "_mean_mc"]  — MC ensemble mean    (B,T)
      - Only MixtureOfGaussiansTask and GeneralizedNormalRegressionTask tasks are processed. Others are ignored.

    Notes:
      * Using ONLY stochastic passes (dropout ON) avoids mixing one deterministic
        prediction with K−1 stochastic ones, which biases the variance downward.
      * We store **variance** (not std) to match downstream code that expects variances.
      * If `use_medians=True`, we use per-pass mixture medians instead of means for MoG tasks.
      * For GeneralizedNormalRegressionTask, we always use means (medians not applicable).

    Usage (CLI):
        salt test --config myconfig.yaml --epistemic-sampling --epistemic-samples 25

    Or in config:
        callbacks:
          - class_path: path.to.EpistemicSampler
            init_args:
              n_samples: 25
              use_medians: false
    """

    def __init__(self, n_samples: int = 30, use_medians: bool = False):
        super().__init__()
        assert n_samples >= 2, "Need at least two samples for epistemic variance"
        self.n_samples = int(n_samples)
        self.use_medians = bool(use_medians)

        # Lazy-initialized on first batch
        self.task_lookup: Dict[str, MixtureOfGaussiansTask | GeneralizedNormalRegressionTask] = {}
        self._dropout_layers: List[torch.nn.Module] | None = None
        self._has_dropout: bool | None = None

    def _init_once(self, pl_module: LightningModule):
        """Build MoG and GNR task map and cache dropout layers (first use only)."""
        salt_model = pl_module.model  # underlying SaltModel

        # Task lookup by name (skip non-supported tasks)
        self.task_lookup = {
            t.name: t for t in getattr(salt_model, "tasks", [])
            if isinstance(t, (MixtureOfGaussiansTask, GeneralizedNormalRegressionTask))
        }

        # Find any dropout-like layers to toggle without touching BN/etc.
        dtypes = (
            torch.nn.Dropout
        )
        # Only include dropout layers that actually have dropout probability > 0
        self._dropout_layers = [
            m for m in pl_module.modules() 
            if isinstance(m, dtypes) and m.p > 0.0
        ]
        
        # Debug: Print which dropout layers we found with their full module path
        if self._dropout_layers:
            print(f"[EpistemicSampler] Found {len(self._dropout_layers)} dropout layers:")
            for i, layer in enumerate(self._dropout_layers):
                # Get the module name and parent info
                layer_name = getattr(layer, 'name', None)
                parent_name = None
                
                # Try to find the parent module name
                for name, module in pl_module.named_modules():
                    if module is layer:
                        parent_name = name
                        break
                
                print(f"  {i}: {layer} - {type(layer).__name__}")
                if parent_name:
                    print(f"      Location: {parent_name}")
                else:
                    print(f"      Location: unknown")
        
        self._has_dropout = len(self._dropout_layers) > 0

    def _set_dropout_state(self, enable: bool):
        """Enable/disable only the dropout layers (keep rest of model in eval)."""
        if not self._dropout_layers:
            return
        for layer in self._dropout_layers:
            layer.train(enable)

    # -------------------------------------------------------------------------
    def on_test_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: dict,
        batch,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        # SALT batches: (inputs:dict, pad_masks, labels)
        inputs, pad_masks, labels = batch

        # one-time setup
        if self._has_dropout is None:
            self._init_once(pl_module)
            if batch_idx == 0:
                n_mog = len([t for t in self.task_lookup.values() if isinstance(t, MixtureOfGaussiansTask)])
                n_gnr = len([t for t in self.task_lookup.values() if isinstance(t, GeneralizedNormalRegressionTask)])
                print(f"[EpistemicSampler] Found {n_mog} MoG tasks, {n_gnr} GNR tasks; "
                      f"dropout layers: {len(self._dropout_layers) if self._dropout_layers else 0}")

        # If no supported tasks or no dropout layers, skip
        if not self.task_lookup:
            if batch_idx == 0:
                print("[EpistemicSampler] No MixtureOfGaussiansTask or GeneralizedNormalRegressionTask tasks — skipping")
            return
        if not self._has_dropout:
            if batch_idx == 0:
                print("[EpistemicSampler] No dropout layers — skipping epistemic sampling")
            return

        # Enable ONLY dropout layers (keep BatchNorm etc. in eval)
        self._set_dropout_state(True)

        # Monte Carlo sampling
        mc_means: Dict[str, Dict[str, List[torch.Tensor]]] = defaultdict(lambda: defaultdict(list))
        forward_time, infer_time = 0.0, 0.0

        with torch.no_grad():
            autocast_on = torch.cuda.is_available()
            if batch_idx == 0:
                print(f"[EpistemicSampler] Running {self.n_samples} MC passes with dropout ON")

            for _ in range(self.n_samples):
                # Forward pass (dropout ON)
                t0 = time.time()
                ctx = torch.autocast("cuda", dtype=torch.bfloat16) if autocast_on else contextlib.nullcontext()
                with ctx:
                    preds_dict, _ = pl_module.model(inputs, pad_masks, labels)
                forward_time += time.time() - t0

                # Extract per-task predictive mixture means/medians
                t1 = time.time()
                for input_name, tasks_dict in preds_dict.items():
                    if not isinstance(tasks_dict, dict):
                        continue
                    for task_name, tensor in tasks_dict.items():
                        task = self.task_lookup.get(task_name)
                        if task is None:
                            continue  # not a supported task
                        
                        if isinstance(task, MixtureOfGaussiansTask):
                            # MoG task: extract means, weights, medians
                            means, _, weights, medians = task.run_inference(tensor, labels)
                            mix_pred = medians if self.use_medians else (weights * means).sum(-1).float()  # (B,T)
                        elif isinstance(task, GeneralizedNormalRegressionTask):
                            # GNR task: extract means (always use means for GNR)
                            means, _, _ = task.run_inference(tensor, labels)
                            mix_pred = means.float()  # (B,T)
                        else:
                            continue  # should not happen given our task_lookup filter
                        
                        mc_means[input_name][task_name].append(mix_pred)
                infer_time += time.time() - t1

        # Disable dropout again
        self._set_dropout_state(False)

        if batch_idx == 0:
            print(f"[EpistemicSampler] Times — forward: {forward_time:.3f}s, inference: {infer_time:.3f}s")

        # Aggregate across K stochastic draws and attach to ORIGINAL outputs dict
        for input_name, tasks_dict in mc_means.items():
            for task_name, samples in tasks_dict.items():
                # (K,B,T) all stochastic predictions of mixture central tendency
                full = torch.stack(samples, dim=0)
                mean_mc = full.mean(dim=0)                    # (B,T)
                epi_var = full.var(dim=0, unbiased=False)     # (B,T) variance

                outputs[input_name][task_name + "_mean_mc"] = mean_mc
                outputs[input_name][task_name + "_epi"] = epi_var