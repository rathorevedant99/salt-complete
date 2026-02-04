from typing import List, Sequence

import torch
import torch.nn as nn
from torch.distributions import Normal
import torch.nn.functional as F

class Transform(nn.Module):
    """Base-class for invertible transforms that may depend on an external *context*."""

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Maps *x -> z* and returns `(z, log|det ∂z/∂x|)` (optionally conditioned)."""
        raise NotImplementedError

    def inverse(
        self,
        z: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Maps *z -> x* and returns `(x, log|det ∂x/∂z|)` (optionally conditioned)."""
        raise NotImplementedError


class ReversePermutation(Transform):
    """Simply reverses the ordering of features (no learnable parameters)."""

    def __init__(self, features: int):
        super().__init__()
        self.register_buffer("_rev_idx", torch.arange(features - 1, -1, -1))

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None):
        z = x.index_select(-1, self._rev_idx)
        log_det = torch.zeros(x.shape[0], device=x.device)
        return z, log_det

    def inverse(self, z: torch.Tensor, context: torch.Tensor | None = None):
        # reversing twice restores original order
        x = z.index_select(-1, self._rev_idx)
        log_det = torch.zeros(z.shape[0], device=z.device)
        return x, log_det


class AffineCouplingTransform(Transform):
    def __init__(self, mask: torch.Tensor, hidden_features: int, context_dim: int = 0):
        super().__init__()
        self.register_buffer("mask", mask.float())
        self.context_dim = context_dim
        input_dim = mask.numel()

        # networks now see masked x + context
        in_features = input_dim + context_dim

        self.scale_net = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, input_dim),
            nn.Tanh(),
        )

        self.shift_net = nn.Sequential(
            nn.Linear(in_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, hidden_features),
            nn.ReLU(),
            nn.Linear(hidden_features, input_dim),
        )

    def _coupling(self, x, context, reverse: bool):
        mask = self.mask
        x_masked = x * mask

        if context is not None:
            h = torch.cat([x_masked, context], dim=-1)
        else:
            h = x_masked

        log_s = self.scale_net(h)
        log_s = torch.clamp(log_s, -4.0, 4.0)
        t = self.shift_net(h)

        log_s = log_s * (1.0 - mask)
        t = t * (1.0 - mask)

        if reverse:
            y = x_masked + (1.0 - mask) * (x - t) * torch.exp(-log_s)
            log_det = -log_s.sum(dim=-1)
        else:
            y = x_masked + (1.0 - mask) * (x * torch.exp(log_s) + t)
            log_det = log_s.sum(dim=-1)

        return y, log_det

    def forward(self, x: torch.Tensor, context: torch.Tensor | None = None):
        return self._coupling(x, context, reverse=False)

    def inverse(self, y: torch.Tensor, context: torch.Tensor | None = None):
        return self._coupling(y, context, reverse=True)


class CompositeTransform(Transform):
    """Chains multiple *Transform*s and accumulates log-determinants."""

    def __init__(self, transforms: Sequence[Transform]):
        super().__init__()
        self.transforms = nn.ModuleList(list(transforms))

    def forward(self, x, context: torch.Tensor | None = None):
        log_det_total = torch.zeros(x.shape[0], device=x.device)
        z = x
        for transform in self.transforms:
            z, log_det = transform.forward(z, context)
            log_det_total = log_det_total + log_det
        return z, log_det_total

    def inverse(self, z, context: torch.Tensor | None = None):
        log_det_total = torch.zeros(z.shape[0], device=z.device)
        x = z
        for transform in reversed(self.transforms):
            x, log_det = transform.inverse(x, context)
            log_det_total = log_det_total + log_det
        return x, log_det_total 

def unconstrained_rqs_params(x, K):
    """Split network output into widths, heights, derivatives for K bins"""
    w, h, d = torch.split(x, [K, K, K + 1], dim=-1)
    widths = F.softmax(w, dim=-1)
    heights = F.softmax(h, dim=-1)
    derivatives = F.softplus(d) + 1e-3
    return widths, heights, derivatives

def rational_quadratic_spline_1d(
    x: torch.Tensor,
    widths: torch.Tensor,
    heights: torch.Tensor,
    derivatives: torch.Tensor,
    inverse: bool = False,
    bound: float = 3.0,
    eps: float = 1e-6,
):
    """
    1D Rational Quadratic Spline (Durkan et al., 2019).
    - x:        (B,) or (B,1) input tensor
    - widths:   (B,K) normalized bin widths (sum=1)
    - heights:  (B,K) normalized bin heights (sum=1)
    - derivatives: (B,K+1) positive derivatives at knots
    - bound:    support interval is [-bound, bound]
    Returns: y, log|dy/dx|
    """

    # ensure shape (B,)
    if x.ndim == 2 and x.shape[1] == 1:
        x = x.squeeze(-1)

    B, K = widths.shape

    # Scale widths/heights to the support
    widths = widths * (2 * bound)
    heights = heights * (2 * bound)

    # Knot positions
    cumwidths = torch.cumsum(widths, dim=-1)           # (B,K)
    cumheights = torch.cumsum(heights, dim=-1)
    cumwidths = F.pad(cumwidths, (1,0), value=0.0)     # (B,K+1)
    cumheights = F.pad(cumheights, (1,0), value=0.0)

    # Inputs outside support: linear tails
    x_in = torch.clamp(x, -bound+eps, bound-eps)

    # Find bin index for each x
    bin_idx = torch.sum(x_in[..., None] >= cumwidths[:, :-1], dim=-1) - 1
    bin_idx = bin_idx.clamp(0, K-1)  # (B,)

    # Select bin parameters
    input_cumwidths = cumwidths.gather(1, bin_idx[:,None]).squeeze(1)
    input_bin_widths = widths.gather(1, bin_idx[:,None]).squeeze(1)
    input_cumheights = cumheights.gather(1, bin_idx[:,None]).squeeze(1)
    input_bin_heights = heights.gather(1, bin_idx[:,None]).squeeze(1)

    delta = input_bin_heights / input_bin_widths

    d0 = derivatives.gather(1, bin_idx[:,None]).squeeze(1)
    d1 = derivatives.gather(1, bin_idx[:,None]+1).squeeze(1)

    if not inverse:
        # Normalised coordinate within the bin
        theta = (x_in - input_cumwidths) / input_bin_widths

        numerator = input_bin_heights * (delta*theta**2 + d0*theta*(1-theta))
        denominator = delta + (d0+d1-2*delta)*theta*(1-theta)
        y = input_cumheights + numerator/denominator

        derivative_numer = delta**2 * (d1*theta**2 + 2*delta*theta*(1-theta) + d0*(1-theta)**2)
        derivative_denom = (delta + (d0+d1-2*delta)*theta*(1-theta))**2
        logdet = torch.log(derivative_numer) - torch.log(derivative_denom)

    else:
        # Inverse: solve quadratic for theta
        y_in = torch.clamp(x, -bound+eps, bound-eps)
        bin_cumh = input_cumheights
        bin_h = input_bin_heights

        # Normalise target
        s = (y_in - bin_cumh) / bin_h

        a = (delta - d0) + (d0 + d1 - 2*delta)*s
        b = d0
        c = -delta*s

        # Quadratic formula
        discriminant = b**2 - 4*a*c
        sqrt_disc = torch.sqrt(discriminant.clamp_min(0.0))

        theta = (2*c) / (-b - sqrt_disc)
        theta = theta.clamp(0.0+eps, 1.0-eps)

        x_val = input_cumwidths + theta*input_bin_widths

        # Derivative at theta (same as forward branch)
        derivative_numer = delta**2 * (d1*theta**2 + 2*delta*theta*(1-theta) + d0*(1-theta)**2)
        derivative_denom = (delta + (d0+d1-2*delta)*theta*(1-theta))**2
        logdet = torch.log(derivative_numer) - torch.log(derivative_denom)

        y = x_val

    return y.unsqueeze(-1), logdet


# ---------------------------
# Conditional 1D Spline Autoregressive Transform
# ---------------------------
class SplineAutoregressive1D(Transform):
    def __init__(self, hidden, K, context_dim=0):
        super().__init__()
        self.K = K
        self.D = 1
        self.context_dim = context_dim

        in_features = self.D + context_dim
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 3*K + 1)
        )

    def _params(self, x, context):
        if context is not None:
            h = torch.cat([x, context], dim=-1)
        else:
            h = x
        params = self.net(h)
        w, h, d = torch.split(params, [self.K, self.K, self.K+1], dim=-1)
        widths = F.softmax(w, dim=-1)
        heights = F.softmax(h, dim=-1)
        derivatives = F.softplus(d) + 1e-3
        return widths, heights, derivatives

    def forward(self, x, context=None):
        widths, heights, derivatives = self._params(x, context)
        y, logdet = rational_quadratic_spline_1d(x, widths, heights, derivatives, inverse=False)
        return y, logdet.squeeze(-1)

    def inverse(self, y, context=None):
        widths, heights, derivatives = self._params(y, context)
        x, logdet = rational_quadratic_spline_1d(y, widths, heights, derivatives, inverse=True)
        return x, logdet.squeeze(-1)
# -----------------------------------------------------------------------------
# Helper to build an invertible transform given a compact config dictionary
# -----------------------------------------------------------------------------

__all__ = [
    "build_transform",
    "NormalisingFlow",
]


def build_transform(
    input_dim: int,
    *,
    transform_type: str = "realnvp", # spline-ar
    num_layers: int = 5,
    hidden_features: int = 128,
    context_dim: int = 0,
) -> Transform:
    """Factory that creates an invertible *Transform* based purely on *torch*.

    Currently only a RealNVP-style architecture is supported.  Additional flow
    types can be added later by extending this function.
    """

    transform_type = transform_type.lower()
    if transform_type not in {"realnvp", "nvp", "spline-ar"}:
        raise ValueError(
            f"Unsupported transform_type '{transform_type}'. Only 'realnvp', 'nvp', and 'spline-ar' are currently implemented."
        )

    layers: List[Transform] = []

    for i in range(num_layers):
        # Alternate permutation to enhance mixing
        layers.append(ReversePermutation(features=input_dim))

        # Build alternating binary mask: 0101... / 1010...
        even = (i % 2 == 0)
        mask = torch.tensor(
            [(even ^ (j % 2 == 0)) for j in range(input_dim)], dtype=torch.float32
        )

        if transform_type == "realnvp":
            layers.append(
                AffineCouplingTransform(
                    mask=mask,
                    hidden_features=hidden_features,
                    context_dim=context_dim,
                )
            )
        elif transform_type == "spline-ar":
            layers.append(
                SplineAutoregressive1D(
                    hidden=hidden_features,
                    K=8,
                    context_dim=context_dim,
                )
            )

    return CompositeTransform(layers)


# -----------------------------------------------------------------------------
# Normalising Flow wrapper with pluggable base distribution (torch-only)
# -----------------------------------------------------------------------------


class NormalisingFlow(nn.Module):
    """Torch-only Normalising Flow with *optional* context-conditional base.

    If *context_dim* > 0 we learn μ(c) and σ(c) through a tiny MLP so that the
    base prior becomes  \(z \sim \mathcal N\bigl(μ(c), σ^2(c) I\bigr)\).  When
    *context_dim* is zero we fall back to an unconditional standard Normal.
    """

    def __init__(
        self,
        transform: Transform,
        *,
        context_dim: int = 0,
        base_hidden: int = 64,
        base_dist: Normal | None = None,
    ):
        super().__init__()

        self.transform = transform

        # ------------------------------------------------------------------
        # Conditional base (optional)
        # ------------------------------------------------------------------

        self.context_dim = context_dim
        if context_dim > 0:
            self.base_net = nn.Sequential(
                nn.Linear(context_dim, base_hidden),
                nn.ReLU(),
                nn.Linear(base_hidden, 2 * self.transform_output_dim),
            )
            # init such that μ=0, logσ=0 at start
            nn.init.zeros_(self.base_net[-1].weight)
            nn.init.zeros_(self.base_net[-1].bias)
            self.base_dist = None  # will be generated per-sample
        else:
            # unconditional base
            if base_dist is None:
                input_dim = self.transform_output_dim
                base_dist = Normal(
                    torch.zeros(input_dim),
                    torch.ones(input_dim),
                    validate_args=False,
                )
            self.base_dist = base_dist

    # helper to infer feature dim once --------------------------------------
    @property
    def transform_output_dim(self) -> int:
        try:
            return self.transform.transforms[0].mask.numel()  # type: ignore[attr-defined]
        except Exception:
            return 1

    # ------------------------------------------------------------------
    # Internal helper
    # ------------------------------------------------------------------

    def _ensure_base_device(self, device: torch.device):
        if self.base_dist is not None and self.base_dist.loc.device != device:
            self.base_dist = Normal(
                self.base_dist.loc.to(device),
                self.base_dist.scale.to(device),
                validate_args=False,
            )

    def _cast_context_dtype(self, context: torch.Tensor | None) -> torch.Tensor | None:
        if context is None:
            return None
        target_dtype = next(self.transform.parameters()).dtype
        if context.dtype != target_dtype:
            context = context.to(dtype=target_dtype)
        return context

    # obtain per-sample base -------------------------------------------------
    def _get_base(self, context: torch.Tensor | None) -> Normal:
        if self.context_dim == 0 or context is None:
            return self.base_dist  # type: ignore

        params = self.base_net(self._cast_context_dtype(context))  # (B, 2*D)
        mu, log_sigma = params.chunk(2, dim=-1)
        log_sigma = torch.clamp(log_sigma, min=-4.0, max=4.0)
        return Normal(mu, log_sigma.exp(), validate_args=False)

    # ---------------------------------------------------------------------
    # Forward KL / log-probability
    # ---------------------------------------------------------------------

    def log_prob(
        self,
        y: torch.Tensor,
        context: torch.Tensor | None = None,  # kept for API compatibility (ignored)
    ) -> torch.Tensor:
        """Return log p(y | context).  *context* is currently **ignored** but
        retained to stay drop-in compatible with earlier versions that relied on
        *nflows*.
        """

        context = self._cast_context_dtype(context)

        base = self._get_base(context)
        self._ensure_base_device(y.device)

        z, logabsdet = self.transform.forward(y, context)
        log_pz = base.log_prob(z).sum(dim=-1)
        return log_pz - logabsdet

    # ---------------------------------------------------------------------
    # Sampling
    # ---------------------------------------------------------------------

    def sample(
        self,
        num_samples: int,
        context: torch.Tensor | None = None,  # retained for compatibility (ignored)
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Draw *num_samples* samples from the flow.  *context* is currently
        ignored and only kept so that existing code does not break.
        """

        # For unconditional flows we still support *context* broadcasting to
        # match the expected output shape (N, batch, dims).

        if device is None:
            device = next(self.parameters()).device

        if context is None:
            base = self._get_base(None)
            self._ensure_base_device(device)
            z = base.sample((num_samples,)).to(device)
            y, _ = self.transform.inverse(z)
            return y

        # Context provided – replicate original nflows semantics: expand base
        # samples to (N, batch, dims) even though the transform itself is not
        # conditioned.
        batch_size = context.shape[0]
        base = self._get_base(context)
        self._ensure_base_device(device)
        # Sample shape (N,) – batch_size comes from the distribution batch dims
        z = base.sample((num_samples,)).to(device)  # (N, B, D)
        z_flat = z.reshape(num_samples * batch_size, -1)
        context_rep = self._cast_context_dtype(context).repeat(num_samples, 1)
        y_flat, _ = self.transform.inverse(z_flat, context_rep)
        y = y_flat.view(num_samples, batch_size, -1)
        return y