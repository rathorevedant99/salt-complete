import math
from collections.abc import Mapping
from typing import Any, Sequence

import torch
from torch import Tensor, nn

from salt.models.flow import NormalisingFlow, build_transform
from salt.models.task import RegressionTaskBase, MixtureOfGaussiansTask
from salt.stypes import Tensors

__all__ = [
    "NormalisingFlowTask",
    "MoGWithFlowTask",
]


# -----------------------------------------------------------------------------
# Stand-alone Normalising-Flow regression task
# -----------------------------------------------------------------------------

class NormalisingFlowTask(RegressionTaskBase):
    """Regression task that models *targets* with a conditional Normalising Flow.

    The backbone network produces a *context* vector that conditions the flow’s
    autoregressive subnetworks.  The flow itself is built from the compact
    ``flow_cfg`` dictionary supplied through the YAML config.
    """

    def __init__(self, *, flow_cfg: dict, **kwargs: Any):
        super().__init__(**kwargs)

        self.input_dim = len(self.targets)
        # context_dim is the dimensionality of the conditioning vector produced
        # by the dense backbone (self.net).
        context_dim = self.net.output_size

        transform = build_transform(
                input_dim=self.input_dim,
                context_dim=context_dim,
                **flow_cfg,
            )
        # Use default isotropic Normal base; *context* will be passed through
        # but currently ignored by the flow implementation.
        self.flow = NormalisingFlow(transform, context_dim=context_dim)

    # ------------------------------------------------------------------
    # Required properties
    # ------------------------------------------------------------------

    @property
    def output_names(self) -> list[str]:
        base = self.custom_output_names if self.custom_output_names is not None else self.targets
        names = [f"{self.model_name}_{x}" for x in base]
        names.extend([f"{self.model_name}_{x}_stddev" for x in base])
        return names

    # ------------------------------------------------------------------
    # Forward + loss
    # ------------------------------------------------------------------

    def forward(
        self,
        x: Tensor,
        targets_dict: Mapping | None = None,
        pad_masks: Mapping | None = None,
        context: Tensor | None = None,
    ):
        if x.ndim != 2 or pad_masks is not None:
            raise NotImplementedError(
                "NormalisingFlowTask currently supports only global object-level predictions."
            )

        if context is None and self.net.context_size and x.shape[-1] == self.net.input_size + self.net.context_size:
            context = x[..., -self.net.context_size :]
            x_head  = x[..., : self.net.input_size]
        else:
            x_head = x

        # Context vector from the backbone network
        ctx = self.net(x_head, context)

        targets = self.get_targets(targets_dict)
        loss = None

        if targets is not None:
            invalid = torch.isnan(targets)
            targets_masked = torch.where(invalid,
                                         torch.zeros_like(targets),
                                         targets)
            targets_log = torch.log(targets_masked.clamp(min=1e-8))

            log_p = self.flow.log_prob(targets_log, ctx)

            # Mask out NaN / Inf values that may arise from unstable flow params
            is_valid = torch.isfinite(log_p)
            if is_valid.any():
                loss = (-(log_p[is_valid])).mean() * self.weight
            else:
                loss = torch.tensor(0.0, device=log_p.device)

            # Attach scalar diagnostics for logger
            base = self.flow._get_base(ctx)            # Normal(μ(c), σ(c))
            self.metrics = {
                "flow/nll":           (-(log_p[is_valid])).mean().detach() if is_valid.any() else torch.tensor(0.0, device=log_p.device),
                "flow/invalid_frac":  1.0 - is_valid.float().mean().detach(),

                # new:
                "flow/base_mu_abs":   base.loc.abs().mean().detach(),
                "flow/base_logσ_min": base.scale.log().min().detach(),
                "flow/base_logσ_max": base.scale.log().max().detach(),
            }

            # latent-space moments (optional but cheap)
            with torch.no_grad():
                z, _ = self.flow.transform.forward(targets_masked, ctx)
                self.metrics["flow/z_mean"] = z.mean().detach()
                self.metrics["flow/z_std"]  = z.std().detach()
        else:
            self.metrics = {}

        # We return the *context* vector as preds so that downstream code can
        # store / export it if desired.
        return ctx, loss

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------

    def run_inference(self, preds: Tensor, labels: Tensors | None = None) -> tuple[Tensor, Tensor]:
        """Return posterior mean AND aleatoric standard deviation via Monte-Carlo sampling."""
        # preds is the context vector emitted by forward()
        N = 10  # number of MC samples – trade-off between speed and accuracy
        samples_log = self.flow.sample(N, context=preds)  # (N, batch, dims)
        samples = samples_log.exp()                      # back to ratio space

        mean = samples.mean(0)
        std  = samples.std(0)                     # (B,T)

        # Undo any scaling to get back to original space
        if self.target_denominators is not None and labels is not None:
            for i in range(len(self.targets)):
                denom = labels[self.input_name][self.target_denominators[i]]
                mean[:, i] *= denom
                std[:, i]  *= denom
        elif self.norm_params is not None:
            for i in range(len(self.norm_params["mean"])):
                mean[:, i] = mean[:, i] * self.norm_params["std"][i] + self.norm_params["mean"][i]
                std[:, i]  = std[:, i]  * self.norm_params["std"][i]
        elif self.scaler is not None:
            for i in range(len(self.targets)):
                mean[:, i] = self.scaler.inverse(self.targets[i], mean[:, i])
                std[:, i]  = self.scaler.inverse(self.targets[i], std[:, i])

        return mean, std

    def get_h5(self, preds: Tensor, labels: Tensors | None = None):
        mean, std = self.run_inference(preds, labels)
        import numpy as np
        from numpy.lib.recfunctions import unstructured_to_structured as u2s

        names = []
        for t in self.targets:
            names.append(f"{self.model_name}_{t}")
        for t in self.targets:
            names.append(f"{self.model_name}_{t}_stddev")

        stacked = np.concatenate([mean.float().cpu().numpy(), std.float().cpu().numpy()], axis=1)
        dtype = np.dtype([(n, "f4") for n in names])
        return u2s(stacked, dtype)

    def get_onnx(self, preds: Tensor, **kwargs):
        mean, std = self.run_inference(preds, kwargs.get("labels"))
        outputs = []
        for i in range(mean.shape[1]):
            outputs.append(mean[:, i].squeeze())
            outputs.append(std[:, i].squeeze())
        return tuple(outputs)


# -----------------------------------------------------------------------------
# Mixture-of-Gaussians *plus* Normalising Flow task
# -----------------------------------------------------------------------------

class MoGWithFlowTask(MixtureOfGaussiansTask):
    """Extends the existing MoG task by wrapping its mixture with a conditional normalising flow.
    
    The MoG serves as the base distribution in z-space, while the flow provides a flexible
    change of variables to model more complex target distributions in y-space.
    """

    def __init__(self, *, flow_cfg: dict, **kwargs: Any):
        super().__init__(**kwargs)

        self.input_dim = len(self.targets)
        # Conditional flow that shares the same context vector as the MoG head.
        context_dim = self.net.output_size  # dimensionality of mixture-param vector
        self.transform = build_transform(
            input_dim=self.input_dim,
            context_dim=context_dim,
            **flow_cfg,
        )

    # Override output names: mean and stddev per target
    @property
    def output_names(self) -> list[str]:
        base = self.custom_output_names if self.custom_output_names is not None else self.targets
        names = [f"{self.model_name}_{x}" for x in base]
        names.extend([f"{self.model_name}_{x}_stddev" for x in base])
        return names

    # --------------------------------------------------------------
    # Forward
    # --------------------------------------------------------------
    def forward(
        self,
        x: Tensor,
        targets_dict: Mapping | None = None,
        pad_masks: Mapping | None = None,
        context: Tensor | None = None,
    ):
        if x.ndim != 2 or pad_masks is not None:
            raise NotImplementedError(
                "MoGWithFlowTask currently supports only global object-level predictions."
            )

        # Split input if features+context were concatenated upstream
        if context is None and self.net.context_size and x.shape[-1] == self.net.input_size + self.net.context_size:
            context = x[..., -self.net.context_size :]
            x_head  = x[..., : self.net.input_size]
        else:
            x_head = x

        preds = self.net(x_head, context)   # mixture parameters (context for flow)
        targets = self.get_targets(targets_dict)

        loss = None
        if targets is not None:
            # Mask NaNs in targets
            invalid = torch.isnan(targets)              
            targets_masked = torch.where(invalid, torch.zeros_like(targets), targets)

            # Apply the flow: y -> z
            z, logabsdet = self.transform.forward(targets_masked, preds)

            # Log-probability of z under the MoG base
            log_pz = self._mixture_log_prob(preds, z)

            # Change of variables: log p(y) = log p(z) + log|det dz/dy|
            log_py = log_pz + logabsdet    # ✅ fixed sign

            # Mask invalid entries
            is_valid = torch.isfinite(log_py) & ~invalid.any(dim=-1)
            if is_valid.any():
                loss = -log_py[is_valid].mean() * self.weight
            else:
                loss = torch.tensor(0.0, device=preds.device, requires_grad=True)

        return preds, loss

    # --------------------------------------------------------------
    # Mixture log-probability in z-space
    # --------------------------------------------------------------
    def _mixture_log_prob(self, preds: Tensor, z: Tensor) -> Tensor:
        """
        Compute log-probability of z under the per-sample MoG base.

        Parameters
        ----------
        preds : Tensor
            Raw network outputs (batch, n_params).
        z : Tensor
            Transformed targets (batch, n_targets).
        """
        m = self.m
        T = len(self.targets)
        params_per_target = 3 * m - 1  # 2*m for means/vars + (m-1) logits

        # Reshape predictions -> (B, T, params_per_target)
        preds_view = preds.view(preds.shape[0], T, params_per_target)

        means      = preds_view[:, :, :m]                    # (B, T, m)
        log_vars   = preds_view[:, :, m : 2 * m]             # (B, T, m)
        mix_logits = preds_view[:, :, 2 * m :]               # (B, T, m-1)

        # Pad logits so we have m components
        mix_logits = torch.cat([mix_logits, torch.zeros_like(mix_logits[..., :1])], dim=-1)

        # Clamp for stability
        log_vars   = torch.clamp(log_vars, min=self.MIN_LOG_VAR,  max=self.MAX_LOG_VAR)
        mix_logits = torch.clamp(mix_logits, min=self.MIN_MIX_LOGIT, max=self.MAX_MIX_LOGIT)

        vars_      = log_vars.exp()
        diff       = z.unsqueeze(-1) - means                 # (B, T, m)
        log_probs  = -0.5 * (self.LOG_2PI.to(diff.device) + log_vars + diff * diff / vars_)
        log_weights = torch.log_softmax(mix_logits, dim=-1)

        log_p      = torch.logsumexp(log_weights + log_probs, dim=-1)  # (B, T)

        # With a single target T=1, this is just (B,)
        return log_p.sum(-1)

    # --------------------------------------------------------------
    # Inference – draw posterior samples and take mean
    # --------------------------------------------------------------

    def run_inference(self, preds: Tensor, labels: Tensors | None = None):
        """Posterior mean & stddev via sampling through base MoG and inverse flow."""
        N = 30
        # Draw samples (numpy) then convert to torch residing on same device
        samples_np = self.sample_posterior(preds, labels, n_samples=N)  # (batch, n_targets, N)
        samples = torch.from_numpy(samples_np).to(preds.device).permute(2, 0, 1)  # (N, batch, targets)

        # Flatten for a single inverse call (optional – could loop instead)
        flat = samples.reshape(-1, samples.shape[-1])  # (N*batch, targets)

        # Repeat context to align with flattened samples
        context_rep = preds.repeat(N, 1)
        y_flat, _ = self.transform.inverse(flat, context_rep)
        y_samples = y_flat.view(N, samples.shape[1], samples.shape[2])  # (N, batch, targets)

        mean = y_samples.mean(0)
        std  = y_samples.std(0)                        # (batch, targets)

        return mean, std

    # --------------------------------------------------------------
    # Override MixtureOfGaussiansTask.sample_posterior to avoid recursion
    # --------------------------------------------------------------

    def sample_posterior(self, preds: Tensor, labels: Tensors | None = None, *, n_samples: int = 30):
        """Draw posterior samples *directly* from the predicted MoG without
        calling self.run_inference (which would recurse).
        Returns a NumPy array of shape (batch, n_targets, n_samples).
        """

        B = preds.shape[0]
        T = len(self.targets)
        m = self.m
        params_per_target = 3 * m - 1

        # Parse predictions → (B, T, params_per_target)
        preds_view = preds.view(B, T, params_per_target)
        means      = preds_view[:, :, :m]                      # (B, T, m)
        log_vars   = preds_view[:, :, m : 2 * m]               # (B, T, m)
        mix_logits = preds_view[:, :, 2 * m :]                 # (B, T, m-1)

        # Complete logits & stabilise
        mix_logits = torch.cat([mix_logits, torch.zeros_like(mix_logits[..., :1])], dim=-1)  # (B,T,m)
        mix_logits = torch.clamp(mix_logits, min=self.MIN_MIX_LOGIT, max=self.MAX_MIX_LOGIT)
        weights    = torch.softmax(mix_logits, dim=-1)         # (B, T, m)

        stds = torch.sqrt(torch.exp(torch.clamp(log_vars, min=self.MIN_LOG_VAR, max=self.MAX_LOG_VAR)))  # (B,T,m)

        # -------- Vectorised sampling with torch.distributions --------
        cat_dist = torch.distributions.Categorical(probs=weights.float())  # handle (B,T) batch shape
        comp_ix  = cat_dist.sample((n_samples,))                            # (N, B, T)

        means_exp = means.unsqueeze(0).expand(n_samples, -1, -1, -1)        # (N,B,T,m)
        stds_exp  = stds.unsqueeze(0).expand_as(means_exp)                  # (N,B,T,m)
        gathered_idx = comp_ix.unsqueeze(-1)                                # (N,B,T,1)
        mean_sel = torch.gather(means_exp, -1, gathered_idx).squeeze(-1)    # (N,B,T)
        std_sel  = torch.gather(stds_exp,  -1, gathered_idx).squeeze(-1)    # (N,B,T)

        eps     = torch.randn_like(mean_sel)
        samples = mean_sel + std_sel * eps                                  # (N,B,T)

        # Reorder to (B, T, N) and convert to NumPy
        return samples.permute(1, 2, 0).cpu().numpy()

    # --------------------------------------------------------------
    # h5 / ONNX helpers
    # --------------------------------------------------------------

    def get_h5(self, preds: Tensor, labels: Tensors | None = None):
        mean, std = self.run_inference(preds, labels)
        import numpy as np
        from numpy.lib.recfunctions import unstructured_to_structured as u2s

        names = []
        for t in self.targets:
            names.append(f"{self.model_name}_{t}")
        for t in self.targets:
            names.append(f"{self.model_name}_{t}_stddev")

        stacked = np.concatenate([mean.float().cpu().numpy(), std.float().cpu().numpy()], axis=1)
        dtype = np.dtype([(n, "f4") for n in names])
        return u2s(stacked, dtype)

    def get_onnx(self, preds: Tensor, **kwargs):
        mean, std = self.run_inference(preds, kwargs.get("labels"))
        outputs = []
        for i in range(mean.shape[1]):
            outputs.append(mean[:, i].squeeze())
            outputs.append(std[:, i].squeeze())
        return tuple(outputs)