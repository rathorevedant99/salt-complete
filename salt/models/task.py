from abc import ABC
from collections.abc import Mapping

import numpy as np
import torch
from ftag import Flavours
from numpy.lib.recfunctions import unstructured_to_structured as u2s
from torch import Tensor, nn
from torch.nn import functional as F

from salt.models import Dense
from salt.stypes import Tensors
from salt.utils.array_utils import listify
from salt.utils.class_names import CLASS_NAMES
from salt.utils.scalers import RegressionTargetScaler
from salt.utils.tensor_utils import masked_softmax
from salt.utils.union_find import get_node_assignment_jit


class TaskBase(nn.Module, ABC):
    def __init__(
        self,
        name: str,
        input_name: str,
        dense_config: dict,
        loss: nn.Module,
        weight: float = 1.0,
    ):
        """Task head base class.

        Tasks wrap a dense network, a loss, a label, and a weight.

        Parameters
        ----------
        name : str
            Arbitrary name of the task, used for logging and inference.
        input_name : str
            Which type of object is input to the task e.g. jet/track/flow.
        dense_config : dict
            Keyword arguments for [`salt.models.Dense`][salt.models.Dense],
            the dense network producing the task outputs.
        loss : nn.Module
            Loss function applied to the dense network outputs.
        weight : float
            Weight in the overall loss.
        """
        super().__init__()

        self.name = name
        self.input_name = input_name
        self.net = Dense(**dense_config)
        self.loss = loss
        self.weight = weight

    def input_name_mask(self, pad_masks: Mapping):
        return torch.cat(
            [
                torch.ones(m.shape[1], device=m.device) * (1 if (t == self.input_name) else 0)
                for t, m in pad_masks.items()
            ],
        ).bool()


class ClassificationTask(TaskBase):
    def __init__(
        self,
        label: str,
        class_names: list[str] | None = None,
        label_map: Mapping | None = None,
        sample_weight: str | None = None,
        use_class_dict: bool = False,
        **kwargs,
    ):
        """Classification task.

        Parameters
        ----------
        label : str
            Label name for the task
        class_names : list[str] | None, optional
            List of class names, ordered by output index. If not specified attempt to
            automatically determine these from the label name.
        label_map : Mapping | None, optional
            Remap integer labels for training (e.g. 0,4,5 -> 0,1,2).
        sample_weight : str | None, optional
            Name of a per sample weighting to apply in the loss function.
        use_class_dict : bool, optional
            If True, read class weights for the loss from the class_dict file.
        **kwargs
            Keyword arguments for [`salt.models.TaskBase`][salt.models.TaskBase].

        Raises
        ------
        ValueError
            If label map is defined but corresponding class names are not.
        ValueError
            If the defined number of outputs does not match the defined number of classes.
        """
        super().__init__(**kwargs)
        self.label = label
        self.class_names = class_names
        self.label_map = label_map
        if self.label_map is not None and self.class_names is None:
            raise ValueError("Specify class names when using label_map.")
        if hasattr(self.loss, "ignore_index"):
            self.loss.ignore_index = -1
        self.sample_weight = sample_weight
        if self.sample_weight is not None:
            assert self.loss.reduction == "none", (
                "Sample weights only supported for reduction='none'"
            )
        if self.class_names is None:
            self.class_names = CLASS_NAMES[self.label]
        if len(self.class_names) != self.net.output_size:
            raise ValueError(
                f"{self.name}: "
                f"Number of outputs ({self.net.output_size}) does not match "
                f"number of class names ({len(self.class_names)}). Class names: {self.class_names}"
            )
        self.use_class_dict = use_class_dict

    @property
    def output_names(self) -> list[str]:
        assert self.class_names is not None
        pxs = [f"{Flavours[c].px}" if c in Flavours else f"p{c}" for c in self.class_names]
        return [f"{self.model_name}_{px}" for px in pxs]

    def apply_sample_weight(self, loss: Tensor, labels_dict: Mapping) -> Tensor:
        """Apply per sample weights, if specified.

        Returns
        -------
            The simple or weighted loss
        """
        if self.sample_weight is None:
            return loss
        return (loss * labels_dict[self.input_name][self.sample_weight]).mean()

    def forward(
        self,
        x: Tensor,
        labels_dict: Mapping,
        pad_masks: Mapping | None = None,
        context: Tensor = None,
    ):
        # get predictions and mask
        if pad_masks is not None:
            input_name_mask = self.input_name_mask(pad_masks)
            preds = self.net(x[:, input_name_mask], context)
            pad_mask = pad_masks[self.input_name]
        else:
            preds = self.net(x, context)
            pad_mask = None

        # get labels and remap them if necessary
        labels = labels_dict[self.input_name][self.label] if labels_dict else None
        if labels is not None and self.label_map is not None:
            mapped_labels = torch.clone(labels)
            for k, v in self.label_map.items():
                mapped_labels[labels == k] = v
            labels = mapped_labels

        # use the mask to remove padded values from the loss (ignore_index=-1 is set by default)
        if pad_mask is not None and labels is not None:
            # mask out dodgey labels
            # TODO: remove when is in the samples
            # https://gitlab.cern.ch/atlas/athena/-/merge_requests/60199
            pad_mask = torch.masked_fill(pad_mask, labels == -2, True)

            # update the labels based on the mask (in case not done already)
            labels = torch.masked_fill(labels, pad_mask, -1)

        loss = None
        if labels is not None:
            if preds.ndim == 3:
                loss = self.loss(preds.permute(0, 2, 1), labels)
            else:
                loss = self.loss(preds, labels)
            loss = self.apply_sample_weight(loss, labels_dict)
            loss *= self.weight

        return preds, loss

    def run_inference(self, preds: Tensor, pad_mask: Tensor | None = None) -> Tensor:
        if pad_mask is None:
            assert preds.ndim == 2
            probs = torch.softmax(preds, dim=-1)
        else:
            assert preds.ndim == 3
            probs = masked_softmax(preds, pad_mask.unsqueeze(-1))
        return probs

    def get_h5(self, preds: Tensor, pad_mask: Tensor | None = None) -> np.ndarray:
        probs = self.run_inference(preds, pad_mask)
        dtype = np.dtype([(n, "f4") for n in self.output_names])
        return u2s(probs.float().cpu().numpy(), dtype)

    def get_onnx(self, preds: Tensor, **kwargs) -> tuple:
        probs = self.run_inference(preds, kwargs.get("pad_mask"))
        return tuple(output.squeeze() for output in torch.split(probs, 1, -1))


class RegressionTaskBase(TaskBase, ABC):
    def __init__(
        self,
        targets: list[str] | str,
        scaler: RegressionTargetScaler | None = None,
        target_denominators: list[str] | str | None = None,
        norm_params: dict | None = None,
        custom_output_names: list[str] | str | None = None,
        **kwargs,
    ):
        """Base class for regression tasks.

        Parameters
        ----------
        targets : list[str] | str
            Regression target(s).
        scaler : RegressionTargetScaler
            Functional scaler for regression targets
                - cannot be used with other target scaling options.
        target_denominators : list[str] | str | None, optional
            Variables to divide regression target(s) by (i.e. for regressing a ratio).
                - cannot be used with other target scaling options.
        norm_params : dict | None, optional
            Mean and std normalization parameters for each target, used for scaling.
                - cannot be used with other target scaling options.
        custom_output_names : list[str] | str | None, optional
            Name(s) of regression output(s), overwrites the standard "model name + numerator"
        **kwargs
            Keyword arguments for [`salt.models.TaskBase`][salt.models.TaskBase].

        Raises
        ------
        ValueError
            If multiple flags for scaling methods are defined.
            If number of computed parameters does not match number of regression targets.
        """
        super().__init__(**kwargs)
        self.scaler = scaler
        self.targets = listify(targets)
        self.target_denominators = listify(target_denominators)
        self.custom_output_names = listify(custom_output_names)
        if norm_params:
            norm_params["mean"] = listify(norm_params["mean"])
            norm_params["std"] = listify(norm_params["std"])
        self.norm_params = norm_params

        if [scaler, target_denominators, norm_params].count(None) not in {2, 3}:
            raise ValueError("Can only use a single scaling method")

        if self.scaler:
            for target in self.targets:
                self.scaler.scale(target, torch.Tensor(1))
        if self.target_denominators and len(self.targets) != len(self.target_denominators):
            raise ValueError(
                f"{self.name}: "
                f"Number of targets ({len(self.targets)}) does not match "
                f"number of target denominators ({len(self.target_denominators)})"
            )
        if self.norm_params and len(self.norm_params["mean"]) != len(self.targets):
            raise ValueError(
                f"{self.name}: "
                f"Number of means in norm_params ({len(self.norm_params['mean'])}) does not match "
                f"number of targets ({len(self.targets)})"
            )
        if self.norm_params and len(self.norm_params["std"]) != len(self.targets):
            raise ValueError(
                f"{self.name}: "
                f"Number of stds in norm_params ({len(self.norm_params['std'])}) does not match "
                f"number of targets ({len(self.targets)})"
            )

    def nan_loss(self, preds: Tensor, targets: Tensor, **kwargs) -> Tensor:
        """Calculates the loss function, and excludes any NaNs.

        If Nans are included in the targets, then the loss should be instansiated
        with the `reduction="none"` option, and this function will take the mean
        excluding any nans.

        Returns
        -------
            The computed mean for the loss.

        Raises
        ------
        ValueError
            If model predictions are NaN.
        """
        invalid = torch.isnan(targets)
        preds = torch.where(invalid, torch.zeros_like(preds), preds)
        targets = torch.where(invalid, torch.zeros_like(targets), targets)

        if "var" in kwargs:
            kwargs["var"] = torch.where(invalid, torch.zeros_like(kwargs["var"]), kwargs["var"])

        loss = self.loss(preds, targets, **kwargs)

        if len(loss.shape) == 0:
            if torch.isnan(loss):
                raise ValueError(
                    "Regression loss is NaN. This may be due to NaN targets,"
                    " check configs/nan_regression.yaml for options to deal with this."
                )
            return loss

        nanmean = torch.nanmean(loss)
        if torch.isnan(nanmean):
            raise ValueError("NanRegression is NaN. This means all model predictions are NaN")
        return nanmean

    def get_targets(self, targets_dict: Mapping):
        targets = None
        if targets_dict:
            targets = torch.stack(
                [targets_dict[self.input_name][target] for target in self.targets], dim=1
            )

        if targets is not None:
            if self.scaler is not None:
                for i in range(len(self.targets)):
                    targets[:, i] = self.scaler.scale(self.targets[i], targets[:, i])
            if self.target_denominators is not None:
                for i in range(len(self.targets)):
                    targets[:, i] = torch.div(
                        targets[:, i], targets_dict[self.input_name][self.target_denominators[i]]
                    )
            if self.norm_params is not None:
                for i in range(len(self.norm_params["mean"])):
                    targets[:, i] = (targets[:, i] - self.norm_params["mean"][i]) / (
                        self.norm_params["std"][i]
                    )
            # We stack targets dict always over the first dimension to allow consistency
            # when scaling, but for queries we want the regression target to be in the final
            # dimension. This allows us to keep the same code for both global and query scaling
            if len(targets.shape) == 3:
                targets = targets.transpose(1, 2)
        return targets


class RegressionTask(RegressionTaskBase):
    def __init__(self, scaler=None, **kwargs):
        """Regression task.

        Parameters
        ----------
        scaler
            dummy text
        **kwargs
            Keyword arguments for
            [`salt.models.RegressionTaskBase`][salt.models.RegressionTaskBase].

        Raises
        ------
        ValueError
            If number of outputs does not match number of regression targets.
        """
        super().__init__(**kwargs)
        if self.net.output_size != len(self.targets):
            raise ValueError(
                f"{self.name}: "
                f"Number of outputs ({self.net.output_size}) does not match "
                f"number of targets ({len(self.targets)})"
            )
        self.scaler = scaler

    @property
    def output_names(self) -> list[str]:
        if self.custom_output_names is not None:
            assert len(self.custom_output_names) == len(self.targets)
            return [f"{self.model_name}_{x}" for x in self.custom_output_names]
        return [f"{self.model_name}_{x}" for x in self.targets]

    def forward(
        self,
        x: Tensor,
        targets_dict: Mapping,
        pad_masks: Mapping | None = None,
        context: Tensor = None,
    ):
        if (x.ndim != 2 or pad_masks is not None) and self.input_name != "objects":
            raise NotImplementedError(
                "Regression tasks are currently only supported for global object "
                "and object query level predictions."
            )
        if pad_masks is not None:
            pass
        preds = self.net(x, context)
        targets = self.get_targets(targets_dict)

        loss = None
        if targets is not None:
            loss = self.nan_loss(preds, targets) * self.weight

        return preds, loss

    def run_inference(self, preds: Tensor, labels: Tensors | None = None) -> Tensor:
        preds = preds.float()
        if self.target_denominators is not None and labels is not None:
            for i in range(len(self.targets)):
                preds[:, i] *= labels[self.input_name][self.target_denominators[i]]
        elif self.norm_params is not None:
            for i in range(len(self.norm_params["mean"])):
                preds[:, i] *= self.norm_params["std"][i]
                preds[:, i] += self.norm_params["mean"][i]
        elif self.scaler is not None:
            for i in range(len(self.targets)):
                preds[:, :, i] = self.scaler.inverse(self.targets[i], preds[:, :, i])
        return preds

    def get_h5(self, preds: Tensor, labels: Tensors) -> np.ndarray:
        preds = self.run_inference(preds, labels)
        dtype = np.dtype([(x, "f4") for x in self.output_names])
        return u2s(preds.float().cpu().numpy(), dtype)

    def get_onnx(self, preds: Tensor, **kwargs) -> tuple:
        means = self.run_inference(preds, kwargs.get("labels"))
        return tuple(output.squeeze() for output in torch.split(means, 1, -1))


class GaussianRegressionTask(RegressionTaskBase):
    def __init__(self, **kwargs):
        """Regression task that outputs a mean and variance for each target.
        The loss function is the negative log likelihood of a Gaussian distribution.

        Parameters
        ----------
        **kwargs
            Keyword arguments for
            [`salt.models.RegressionTaskBase`][salt.models.RegressionTaskBase].

        Raises
        ------
        ValueError
            If number of regression targets is not twice the number of class outputs.
        """
        super().__init__(**kwargs)
        if self.net.output_size != 2 * len(self.targets):
            raise ValueError(
                f"{self.name}: "
                f"Number of targets ({len(self.targets)}) is not twice the "
                f"number of outputs ({self.net.output_size})"
            )

    @property
    def output_names(self) -> list[str]:
        outputs = [*self.targets, *[f"{x}_stddev" for x in self.targets]]
        return [f"{self.model_name}_{x}" for x in outputs]

    def forward(
        self,
        x: Tensor,
        targets_dict: Mapping,
        pad_masks: Mapping | None = None,
        context: Tensor = None,
    ):
        if x.ndim != 2 or pad_masks is not None:
            raise NotImplementedError(
                "Regression tasks are currently only supported for global object level predictions."
            )

        preds = self.net(x, context)
        targets = self.get_targets(targets_dict)

        # split outputs into means and sigmas
        means, variances = preds.tensor_split(2, -1)
        variances = nn.functional.softplus(variances)  # ensure positiveness of variance

        loss = None
        if targets is not None:
            loss = self.nan_loss(means, targets, var=variances) * self.weight

        return preds, loss

    def run_inference(self, preds: Tensor, labels: Tensors | None = None) -> tuple[Tensor, Tensor]:
        if self.target_denominators is not None and labels is not None:
            for i in range(len(self.targets)):
                preds[:, i] *= labels[self.input_name][self.target_denominators[i]]
                preds[:, i + 1] *= labels[self.input_name][self.target_denominators[i]]
        elif self.norm_params is not None:
            for i in range(len(self.norm_params["mean"])):
                preds[:, i] *= self.norm_params["std"][i]
                preds[:, i] += self.norm_params["mean"][i]
                # return stddev as sqrt(var)
                preds[:, i + 1] = (
                    torch.sqrt(nn.functional.softplus(preds[:, i + 1])) * self.norm_params["std"][i]
                )
        else:
            raise ValueError("Inference for Gaussian regression requires scaling parameters.")
        means, stds = preds.tensor_split(2, -1)
        return means, stds

    def get_h5(self, preds: Tensor, labels: Tensors | None = None) -> np.ndarray:
        means, stds = self.run_inference(preds, labels)
        mean_dtype = np.dtype([(f"{self.name}_{t}", "f4") for t in self.targets])
        stds_dtype = np.dtype([(f"{self.name}_{t}_stddev", "f4") for t in self.targets])
        means = u2s(means.float().cpu().numpy(), mean_dtype)
        stds = u2s(stds.float().cpu().numpy(), stds_dtype)
        return means, stds

    def get_onnx(self, preds: Tensor, **kwargs) -> tuple:
        # This might need to be fixed
        # to run inference correctly with denominators
        means, stds = self.run_inference(preds, kwargs.get("labels"))
        return means.squeeze(), stds.squeeze()


class VertexingTask(TaskBase):
    def __init__(self, label: str, **kwargs):
        """Edge classification task for vertexing.

        Parameters
        ----------
        label : str
            Label name for the target object IDs.
        **kwargs
            Keyword arguments for [`salt.models.TaskBase`][salt.models.TaskBase].
        """
        super().__init__(**kwargs)
        self.label = label

    def forward(
        self,
        x: Tensor,
        labels_dict: Mapping,
        pad_masks: Tensor = None,
        context: Tensor = None,
    ):
        if pad_masks is not None:
            input_name_mask = self.input_name_mask(pad_masks)
            mask = pad_masks[self.input_name]
            x = x[:, input_name_mask]
        else:
            mask = None
        b, n, d = x.shape
        ex_size = (b, n, n, d)
        t_mask = torch.ones(b, n, device=x.device) if mask is None else ~mask
        t_mask = torch.cat(
            [t_mask, torch.zeros(b, 1, device=x.device)], dim=1
        )  # pad t_mask for onnx compatibility
        adjmat = t_mask.unsqueeze(-1) * t_mask.unsqueeze(-2)
        adjmat = (
            adjmat.bool() & ~torch.eye(n + 1, n + 1, device=adjmat.device).repeat(b, 1, 1).bool()
        )

        # Deal with context
        context_matrix = None
        if context is not None:
            context_d = context.shape[-1]
            context = context.unsqueeze(1).expand(b, n, context_d)
            context_matrix = torch.zeros(
                (adjmat.sum(), 2 * context_d), device=x.device, dtype=x.dtype
            )
            context_matrix = context.unsqueeze(-2).expand((b, n, n, context_d))[adjmat[:, :-1, :-1]]

        # Create the track-track matrix as a compressed tensor
        tt_matrix = torch.zeros((adjmat.sum(), d * 2), device=x.device, dtype=x.dtype)
        tt_matrix[:, :d] = x.unsqueeze(-2).expand(ex_size)[adjmat[:, :-1, :-1]]
        tt_matrix[:, d:] = x.unsqueeze(-3).expand(ex_size)[adjmat[:, :-1, :-1]]
        pred = self.net(tt_matrix, context_matrix)
        loss = None
        if labels_dict:
            loss = self.calculate_loss(pred, labels_dict, adjmat=adjmat[:, :-1, :-1])

        return pred, loss

    def calculate_loss(self, pred, labels_dict, adjmat):
        labels = labels_dict[self.input_name][self.label]

        match_matrix = labels.unsqueeze(-1) == labels.unsqueeze(-2)

        # Remove matching pairs if either of them come from the negative class
        unique_matrix = labels < 0
        unique_matrix = unique_matrix.unsqueeze(-1) | unique_matrix.unsqueeze(-2)
        match_matrix *= ~unique_matrix

        # Compress the matrix using the adjacenty matrix (no self connections)
        match_matrix = match_matrix[adjmat].float()

        # Compare the match_matrix to the vertx predictions using the BCE loss
        loss = self.loss(pred.squeeze(-1), match_matrix)

        # If reduction is none and have weight labels, weight the loss
        origin_label = self.label.replace("VertexIndex", "OriginLabel")
        weights = self.get_weights(labels_dict[self.input_name][origin_label], adjmat)
        weighted_loss = loss * weights

        # Calculate the number of non-masked elements
        num_non_masked_elements = match_matrix.sum()

        # Take average over the non-masked elements
        loss = weighted_loss.sum() / num_non_masked_elements

        return loss * self.weight

    def get_weights(self, labels, adjmat):
        weights = torch.clip(sum(labels == i for i in (3, 4, 5)), 0, 1) - (labels == 1).int()
        weights = weights.unsqueeze(-1) & weights.unsqueeze(-2)
        weights = weights[adjmat]
        return 1 + weights

    def run_inference(self, preds: Tensor, pad_mask: Tensor | None = None) -> Tensor:
        preds = get_node_assignment_jit(preds, pad_mask)
        return mask_fill_flattened(preds, pad_mask)

    def get_h5(self, preds: Tensor, pad_mask: Tensor | None = None) -> np.ndarray:
        preds = self.run_inference(preds, pad_mask)
        dtype = np.dtype([("VertexIndex", "i8")])
        return u2s(preds.int().cpu().numpy(), dtype)


# convert flattened array to shape of mask (ntracks, ...) -> (njets, maxtracks, ...)
@torch.jit.script
def mask_fill_flattened(flat_array, mask):
    filled = torch.full((mask.shape[0], mask.shape[1], flat_array.shape[1]), float("-inf"))
    mask = mask.to(torch.bool)
    start_index = end_index = 0

    for i in range(mask.shape[0]):
        if mask[i].shape[0] > 0:
            end_index += (~mask[i]).to(torch.long).sum()
            filled[i, : end_index - start_index] = flat_array[start_index:end_index]
            start_index = end_index

    return filled


class IdentityLoss(nn.Module):
    def forward(self, preds, targets=None, **kwargs):
        # preds here is expected to be the precomputed loss tensor
        # Just return it as is, so nan_loss can handle NaNs correctly
        return preds


class MixtureOfGaussiansTask(RegressionTaskBase):
    def __init__(
        self,
        m: int,
        ordering_loss_penalty: float = 0.01,
        var_reg_penalty: float = 0.01,
        weight_reg_penalty: float = 0.01,
        weight_entropy_penalty: float = 0.01,
        var_preferred_min: float = -5.0,
        var_preferred_max: float = -3.0,
        adaptive_regularization: bool = True,
        loss_reweighting: bool = False,
        gamma: float = 0.4,
        debug: bool = False,
        **kwargs,
    ):
        """Mixture of Gaussians regression task.

        Parameters
        ----------
        m : int
            Number of Gaussians in the mixture.
        loss_scale : float
            Overall scaling factor for the loss
        ordering_loss_penalty : float
            Weight for the ordering constraint loss
        var_reg_penalty : float
            Weight for variance regularization
        weight_reg_penalty : float
            Weight for mixture weight regularization
        weight_entropy_penalty : float
            Weight for mixture weight entropy penalty
        adaptive_regularization : bool
            If True, scale regularization terms relative to main loss magnitude
        loss_reweighting: bool
            If True, reweight the loss based on the magnitude of the pT
        gamma: float
            Exponent for the loss reweighting
        **kwargs
            Keyword arguments for RegressionTaskBase.
        """
        super().__init__(**kwargs)
        self.debug = debug

        self.m = m  # number of Gaussians in mixture
        self.ordering_loss_penalty = ordering_loss_penalty
        self.var_reg_penalty = var_reg_penalty
        self.weight_reg_penalty = weight_reg_penalty / np.log(m)
        self.weight_entropy_penalty = weight_entropy_penalty / np.log(m)
        self.adaptive_regularization = adaptive_regularization
        self.var_preferred_min = var_preferred_min
        self.var_preferred_max = var_preferred_max
        # Constants for numerical stability
        self.LOG_2PI = torch.log(torch.tensor(2.0 * torch.pi, dtype=torch.float32))
        self.MIN_LOG_VAR = -6.0
        self.MAX_LOG_VAR = 3.0
        self.MIN_MIX_LOGIT = -10.0
        self.MAX_MIX_LOGIT = 10.0
        self._reg_scale_ema = None

        self.loss_reweighting = loss_reweighting
        self.gamma = gamma

        # Initial conservative initialization - will be updated when we see data
        self.init_parameters()

    def init_parameters(self, data_min=None, data_max=None):
        """Initialize parameters with optional data-driven ranges.

        Parameters
        ----------
        data_min : float, optional
            Minimum value of target data. If None, use conservative defaults.
        data_max : float, optional
            Maximum value of target data. If None, use conservative defaults.
        """
        last_linear = None
        for layer in reversed(self.net.net):
            if isinstance(layer, nn.Linear):
                last_linear = layer
                break
        if last_linear is not None:
            with torch.no_grad():
                for i in range(len(self.targets)):
                    # Use data-driven ranges if provided, otherwise conservative defaults
                    if data_min is not None and data_max is not None:
                        target_min = data_min
                        target_max = data_max
                    else:
                        # Conservative defaults that work for many scenarios
                        target_min = 0.0
                        target_max = 2.0

                    # MoG - spreads means across the target range
                    means_init = torch.linspace(
                        target_min + 0.1 * (target_max - target_min),
                        target_max - 0.1 * (target_max - target_min),
                        self.m,
                    )
                    # MoG - reasonable variance initialization
                    init_var = ((target_max - target_min) / (2 * self.m)) ** 2
                    logvar_init = torch.log(torch.tensor([init_var] * self.m))
                    mix_logit_init = torch.zeros(self.m - 1)
                    output_slice = slice(
                        i * (2 * self.m + self.m - 1), (i + 1) * (2 * self.m + self.m - 1)
                    )
                    nn.init.constant_(last_linear.weight[output_slice, :], 0.0)
                    last_linear.bias[output_slice] = torch.cat([
                        means_init,
                        logvar_init,
                        mix_logit_init,
                    ])

    def nan_loss(self, loss_tensor, targets, **kwargs):
        """Custom nan_loss for MixtureOfGaussiansTask: masks out NaNs/Infs in the loss tensor and computes mean over valid entries."""
        valid_mask = ~(torch.isnan(loss_tensor) | torch.isinf(loss_tensor))
        filtered_losses = torch.where(valid_mask, loss_tensor, torch.zeros_like(loss_tensor))
        valid_counts = valid_mask.sum()
        if valid_counts > 0:
            return filtered_losses.sum() / valid_counts
        print("[DEBUG] All losses are invalid, setting loss to zero (nan_loss override)")
        return torch.tensor(0.0, device=loss_tensor.device, requires_grad=True)

    @property
    def output_names(self) -> list[str]:
        names = []
        for target in self.targets:
            names.extend([f"{self.model_name}_{target}_mean_{i}" for i in range(self.m)])  # means
            names.extend([
                f"{self.model_name}_{target}_stddev_{i}" for i in range(self.m)
            ])  # stddevs
            names.extend([
                f"{self.model_name}_{target}_weight_{i}" for i in range(self.m)
            ])  # weights
        return names

    def _get_target_params(self, preds: Tensor, target_idx: int) -> tuple[Tensor, Tensor, Tensor]:
        """Extract parameters for a single target from network predictions.

        Parameters
        ----------
        preds : Tensor
            Network predictions
        target_idx : int
            Index of target to extract parameters for

        Returns
        -------
        tuple[Tensor, Tensor, Tensor]
            means, log_vars, mix_logits for the target
        """
        params_per_target = 2 * self.m + (self.m - 1)
        start_idx = target_idx * params_per_target

        # Extract parameters for this target
        means = preds[:, start_idx : start_idx + self.m]
        log_vars = preds[:, start_idx + self.m : start_idx + 2 * self.m]
        mix_logits = preds[:, start_idx + 2 * self.m : start_idx + params_per_target]

        return means, log_vars, mix_logits

    def forward(
        self,
        x: Tensor,
        targets_dict: Mapping,
        pad_masks: Mapping | None = None,
        context: Tensor = None,
    ):
        if x.ndim != 2 or pad_masks is not None:
            raise NotImplementedError(
                "Mixture of Gaussians regression tasks are currently only supported for global object level predictions."
            )

        preds = self.net(x, context)
        targets = self.get_targets(targets_dict)

        loss = None
        if targets is not None:
            batch_losses = []

            for i in range(len(self.targets)):
                means, log_vars, mix_logits = self._get_target_params(preds, i)

                # Clamp log vars for stability
                raw_log_vars = log_vars
                log_vars = torch.clamp(log_vars, min=self.MIN_LOG_VAR, max=self.MAX_LOG_VAR)

                # Ensure mix_logits has correct size
                if mix_logits.shape[-1] == self.m - 1:
                    mix_logits = torch.cat([mix_logits, torch.zeros_like(mix_logits[:, :1])], dim=1)
                mix_logits = torch.clamp(mix_logits, min=self.MIN_MIX_LOGIT, max=self.MAX_MIX_LOGIT)
                assert means.shape[-1] == log_vars.shape[-1] == mix_logits.shape[-1] == self.m

                target = targets[:, i]
                invalid = torch.isnan(target)
                valid = ~invalid
                target = torch.where(
                    invalid, torch.zeros_like(target), target
                )  # prevent NaNs from propagating

                # Compute Gaussian log probabilities
                vars = torch.exp(log_vars)
                diff = target.unsqueeze(-1) - means
                log_probs = -0.5 * (self.LOG_2PI.to(diff.device) + log_vars + (diff * diff) / vars)

                # Mixture weights
                log_mix_weights = torch.log_softmax(mix_logits, dim=-1)
                mix_weights = torch.softmax(mix_logits, dim=-1)

                # Log-likelihood and NLL
                log_likelihood = torch.logsumexp(log_mix_weights + log_probs, dim=-1)
                batch_loss = -log_likelihood[valid]

                if self.loss_reweighting:
                    pt_truth = targets_dict[self.input_name]["ptFromTruthDressedWZJet"][valid]
                    weights = (pt_truth / pt_truth.mean()).clamp(min=1e-3) ** self.gamma
                    # rescale so that mean weight ~ 1, keep vector for rest of pipeline
                    batch_loss = batch_loss * weights / weights.mean()

                if self.training:
                    # Regularization terms
                    if self.ordering_loss_penalty > 0:
                        means_diff = means[:, 1:] - means[:, :-1]
                        ordering_loss = (
                            self.ordering_loss_penalty * torch.nn.functional.relu(-means_diff).mean()
                        )
                    else:
                        ordering_loss = torch.tensor(0.0, device=means.device)

                    if self.var_reg_penalty > 0:

                        # Component-wise penalty
                        lower = F.relu(self.var_preferred_min - raw_log_vars)**2
                        upper = F.relu(raw_log_vars - self.var_preferred_max)**2
                        var_reg = self.var_reg_penalty * (lower + upper).mean()
                    else:
                        var_reg = torch.tensor(0.0, device=log_vars.device)

                    # Mixture-weight KL regularisation (against uniform)
                    uniform_weights = torch.full_like(mix_weights, 1.0 / self.m)
                    if self.weight_reg_penalty > 0:
                        weight_reg = (
                            self.weight_reg_penalty
                            * (
                                mix_weights
                                * (torch.log(mix_weights + 1e-10) - torch.log(uniform_weights + 1e-10))
                            )
                            .sum(dim=-1)
                            .mean()
                        )
                    else:
                        weight_reg = torch.tensor(0.0, device=mix_weights.device)

                    if self.weight_entropy_penalty > 0:
                        entropy = -(mix_weights * torch.log(mix_weights + 1e-10)).sum(dim=-1).mean()
                        entropy_reg = -self.weight_entropy_penalty * entropy
                    else:
                        entropy_reg = torch.tensor(0.0, device=mix_weights.device)

                    # Optional adaptive regularization
                    if self.adaptive_regularization and batch_loss.numel() > 0:
                        cur = batch_loss.mean().detach()
                        if self._reg_scale_ema is None:
                            self._reg_scale_ema = cur
                        else:
                            self._reg_scale_ema = 0.9 * self._reg_scale_ema + 0.1 * cur
                        reg_scale = (self._reg_scale_ema / 1.0).clamp(0.33, 3.0)  # tighter caps
                        ordering_loss *= reg_scale
                        var_reg      *= reg_scale
                        weight_reg   *= reg_scale
                        entropy_reg  *= reg_scale

                    nll_loss = batch_loss.mean()
                    batch_loss = batch_loss + ordering_loss + var_reg + weight_reg + entropy_reg

                    if self.debug:
                        # Collect only the regularisers whose *penalty coefficient* is non-zero
                        active_regularizers = {}
                        if self.ordering_loss_penalty > 0:
                            active_regularizers["ordering_loss"] = ordering_loss.detach()
                        if self.var_reg_penalty > 0:
                            active_regularizers["var_reg"] = var_reg.detach()
                        if self.weight_reg_penalty > 0:
                            active_regularizers["weight_reg"] = weight_reg.detach()
                        if self.weight_entropy_penalty > 0:
                            active_regularizers["entropy_reg"] = entropy_reg.detach()
                        self.metrics = {
                            f"{self.model_name}_{self.targets[i]}_nll": nll_loss.detach(),
                            **active_regularizers
                        }

                batch_losses.append(batch_loss)

            loss = torch.stack([l.mean() for l in batch_losses]).mean() * self.weight

        return preds, loss

    def run_inference(self, preds: Tensor, labels: Tensors | None = None, use_medians: bool = False) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Return component means, stds, weights, and predictive medians.
        - means:   (B, T, M) component means
        - stds:    (B, T, M) component stds
        - weights: (B, T, M) mixture weights
        - medians: (B, T)    mixture median per target
        """
        all_means = []
        all_stds = []
        all_weights = []
        all_medians = []

        for i in range(len(self.targets)):
            means, log_vars, mix_logits = self._get_target_params(preds, i)

            log_vars = torch.clamp(log_vars, min=self.MIN_LOG_VAR, max=self.MAX_LOG_VAR)
            mix_logits = torch.clamp(mix_logits, min=self.MIN_MIX_LOGIT, max=self.MAX_MIX_LOGIT)

            stds = torch.sqrt(torch.exp(log_vars))

            # add dummy logit for last component (ensures numerics consistent)
            mix_logits = torch.cat([mix_logits, torch.zeros_like(mix_logits[:, :1])], dim=1)
            weights = torch.softmax(mix_logits, dim=-1)

            # apply scaling if needed
            if self.target_denominators is not None and labels is not None:
                denom = labels[self.input_name][self.target_denominators[i]]
                denom = denom.unsqueeze(-1)
                means = means * denom
                stds = stds * denom
            elif self.norm_params is not None:
                means = means * self.norm_params["std"][i] + self.norm_params["mean"][i]
                stds = stds * self.norm_params["std"][i]

            all_means.append(means)
            all_stds.append(stds)
            all_weights.append(weights)

            # -------- median via Newton solver --------
            if use_medians:
                B, M = means.shape
                guess = (weights * means).sum(dim=-1)  # weighted mean as init (B,)

                for _ in range(50):  # Newton iterations
                    dists = torch.distributions.Normal(means, stds)
                    cdfs = dists.cdf(guess.unsqueeze(-1))    # (B,M)
                    pdfs = dists.log_prob(guess.unsqueeze(-1)).exp()  # (B,M)

                    F = (weights * cdfs).sum(dim=-1)  # mixture CDF at guess (B,)
                    f = (weights * pdfs).sum(dim=-1)  # mixture PDF at guess (B,)

                    step = (F - 0.5) / (f + 1e-8)
                    guess = guess - step

                    if step.abs().max() < 1e-4:
                        break

                all_medians.append(guess)
            else:
                all_medians.append((weights * means).sum(dim=-1))

        # stack results
        means = torch.stack(all_means, dim=1)      # (B,T,M)
        stds = torch.stack(all_stds, dim=1)        # (B,T,M)
        weights = torch.stack(all_weights, dim=1)  # (B,T,M)
        medians = torch.stack(all_medians, dim=1)  # (B,T)

        return means, stds, weights, medians

    def get_h5(self, preds: Tensor, labels: Tensors | None = None, use_medians: bool = True, jes_calibrator=None) -> np.ndarray:
        """Return main output and mixture parameters for saving to h5.
        
        Parameters
        ----------
        preds : Tensor
            Network predictions
        labels : Tensors | None
            Labels dictionary for scaling
        use_medians : bool
            Whether to use medians as main summary (default) or weighted means
        jes_calibrator : callable | None
            Optional JES calibrator function that takes reco pT and returns correction factors.
            Should have signature: correction_factor = jes_calibrator(pt_reco)
        """
        # Apply JES calibration before run_inference to correct the raw response ratios
        if jes_calibrator is not None and labels is not None:
            # For JES calibration, we need uncalibrated reco pT (pt_btagJes)
            pt_reco = labels[self.input_name].get('pt_btagJes', None)
            if pt_reco is not None:
                # Get correction factors for each jet based on uncalibrated reco pT
                # Convert to CPU for scipy interpolator, then back to GPU
                pt_reco_cpu = pt_reco.cpu().numpy()
                correction_factors = jes_calibrator(pt_reco_cpu)  # (B,)
                correction_factors = torch.tensor(correction_factors, device=preds.device, dtype=preds.dtype)
                
                # Apply JES corrections to the raw network predictions (response ratios)
                # The network predicts response ratios, so we multiply by correction factors
                preds_corrected = preds.clone()
                for i in range(len(self.targets)):
                    # Extract parameters for this target
                    means, log_vars, mix_logits = self._get_target_params(preds, i)
                    
                    # Apply correction to means (which represent response ratios)
                    means_corrected = means * correction_factors.unsqueeze(-1)
                    
                    # Update the corrected predictions
                    params_per_target = 2 * self.m + (self.m - 1)
                    start_idx = i * params_per_target
                    preds_corrected[:, start_idx : start_idx + self.m] = means_corrected
                
                # Use corrected predictions for inference
                means, stds, weights, medians = self.run_inference(preds_corrected, labels)
            else:
                import warnings
                warnings.warn("JES calibrator provided but 'pt_btagJes' not found in labels. Skipping JES correction.")
                means, stds, weights, medians = self.run_inference(preds, labels)
        else:
            means, stds, weights, medians = self.run_inference(preds, labels, use_medians=use_medians)
        
        n_components = self.m
        
        # ---------------- Aleatoric variance ----------------
        mix_mean = (means * weights).sum(dim=-1)  # (B, T)
        diff_sq = (means - mix_mean.unsqueeze(-1)) ** 2  # (B, T, m)
        alea_var = (weights * (stds**2 + diff_sq)).sum(dim=-1)  # (B, T)

        main_summary = medians if use_medians else mix_mean

        main_dtype = np.dtype([(f"{self.model_name}_{target}", "f4") for target in self.targets])
        means_dtype = np.dtype([
            (f"{self.model_name}_{target}_mean_{i}", "f4")
            for target in self.targets
            for i in range(n_components)
        ])
        stds_dtype = np.dtype([
            (f"{self.model_name}_{target}_stddev_{i}", "f4")
            for target in self.targets
            for i in range(n_components)
        ])
        weights_dtype = np.dtype([
            (f"{self.model_name}_{target}_weight_{i}", "f4")
            for target in self.targets
            for i in range(n_components)
        ])
        alea_dtype = np.dtype([(f"{self.model_name}_{t}_alea", "f4") for t in self.targets])

        main_array = u2s(main_summary.float().cpu().numpy(), main_dtype)
        means_array = u2s(means.reshape(means.shape[0], -1).float().cpu().numpy(), means_dtype)
        stds_array = u2s(stds.reshape(stds.shape[0], -1).float().cpu().numpy(), stds_dtype)
        weights_array = u2s(
            weights.reshape(weights.shape[0], -1).float().cpu().numpy(), weights_dtype
        )
        alea_array = u2s(alea_var.float().cpu().numpy(), alea_dtype)

        return main_array, means_array, stds_array, weights_array, alea_array

    def get_onnx(self, preds: Tensor, **kwargs) -> tuple:
        means, stds, weights = self.run_inference(preds, kwargs.get("labels"))
        # Calculate weighted means
        weighted_means = (means * weights).sum(dim=-1)  # Shape: (batch_size, n_targets)

        # Flatten all outputs for ONNX export
        outputs = []
        for i in range(len(self.targets)):
            outputs.append(weighted_means[:, i].squeeze())  # weighted mean for target i
            outputs.extend([
                means[:, i, :].squeeze(),  # means for target i
                stds[:, i, :].squeeze(),  # stds for target i
                weights[:, i, :].squeeze(),  # weights for target i
            ])
        return tuple(outputs)

    def get_mode(self, means, weights):
        # means: (batch, n_targets, n_components)
        # weights: (batch, n_targets, n_components)
        mode_indices = weights.argmax(dim=-1, keepdim=True)  # (batch, n_targets, 1)
        mode = torch.gather(means, -1, mode_indices).squeeze(-1)  # (batch, n_targets)
        return mode


class GeneralizedNormalRegressionTask(RegressionTaskBase):
    def __init__(
        self,
        reg_penalty: float = 1e-4,
        adaptive_regularization: bool = True,
        debug: bool = False,
        **kwargs
    ):
        super().__init__(**kwargs)

        # Regularisation + debug
        self.reg_penalty = reg_penalty
        self.adaptive_regularization = adaptive_regularization
        self.debug = debug
        self._reg_scale_ema = None
        self.reg_on_log_shape = False  # keep beta freer by default

        # Optional pT reweighting parity with MoG (will only apply if you set these in config)
        self.loss_reweighting = getattr(self, "loss_reweighting", True)
        self.gamma = getattr(self, "gamma", 0.5)

        # ----- Parameterisation ranges (smooth, boxed mappings) -----
        # log(scale) in [min_log_scale, max_log_scale] via sigmoid
        self.min_log_scale = -6.0
        self.max_log_scale =  0.0   # allow up to scale ~1.0 (wider than 0.37)

        # shape (beta) in [min_shape, max_shape] via sigmoid
        self.min_shape = 0.6
        self.max_shape = 6.0

        # Soft preference to keep log(scale) in a healthy band (prevents alpha collapse)
        self.log_scale_pref_min = -5.0
        self.log_scale_pref_max = -1.0
        self.scale_pref_penalty  = 1e-3  # gets multiplied by EMA below

        # Sanity: 3 outputs per target (mean, raw_scale, raw_shape)
        expected_outputs = 3 * len(self.targets)
        if self.net.output_size != expected_outputs:
            raise ValueError(
                f"{self.name}: outputs ({self.net.output_size}) != expected ({expected_outputs}) "
                f"for {len(self.targets)} targets"
            )

        self.init_parameters()

    def _scale_from_raw(self, raw_scale: torch.Tensor) -> torch.Tensor:
        """Map raw_scale (unconstrained) -> scale using boxed log-scale."""
        # map to (0,1) then to [min_log_scale, max_log_scale]
        s = torch.sigmoid(raw_scale)
        log_scale = self.min_log_scale + (self.max_log_scale - self.min_log_scale) * s
        return torch.exp(log_scale)

    def _shape_from_raw(self, raw_shape: torch.Tensor) -> torch.Tensor:
        """Map raw_shape (unconstrained) -> beta in [min_shape, max_shape]."""
        s = torch.sigmoid(raw_shape)
        return self.min_shape + (self.max_shape - self.min_shape) * s

    def _inv_sigmoid_box(self, y: float, a: float, b: float) -> float:
        """Inverse of y = a + (b-a)*sigmoid(x); returns raw x for a scalar y in (a,b)."""
        p = (y - a) / (b - a)
        p = float(min(max(p, 1e-4), 1 - 1e-4))
        return float(torch.log(torch.tensor(p / (1 - p))))

    def init_parameters(self, data_min=None, data_max=None):
        """Initialise last linear biases so the boxed parameters start where you intend."""
        last_linear = None
        for layer in reversed(self.net.net):
            if isinstance(layer, nn.Linear):
                last_linear = layer
                break
        if last_linear is None:
            return

        with torch.no_grad():
            for i in range(len(self.targets)):
                if data_min is not None and data_max is not None:
                    target_min, target_max = data_min, data_max
                else:
                    target_min, target_max = 0.0, 2.0

                mean_init = (target_min + target_max) / 2.0

                # Desired initial scale (not raw): moderately wide
                scale_init = (target_max - target_min) / 3.0  # ~0.67 for [0,2]
                # convert to a raw that maps to this scale via the boxed mapping
                log_scale_init = float(torch.log(torch.tensor(scale_init)))
                raw_scale_init = self._inv_sigmoid_box(
                    y=log_scale_init, a=self.min_log_scale, b=self.max_log_scale
                )

                # Desired initial beta around [1.5, 3.0] (avoid Gaussian lock-in)
                beta0 = 1.5 + 1.5 * torch.rand(())
                raw_shape_init = self._inv_sigmoid_box(
                    y=float(beta0), a=self.min_shape, b=self.max_shape
                )

                output_slice = slice(i * 3, (i + 1) * 3)
                nn.init.constant_(last_linear.weight[output_slice, :], 0.0)
                last_linear.bias[output_slice] = last_linear.bias.new_tensor(
                    [mean_init, raw_scale_init, raw_shape_init]
                )

    @property
    def output_names(self) -> list[str]:
        names = []
        for target in self.targets:
            names.extend([
                f"{self.model_name}_{target}",
                f"{self.model_name}_{target}_scale",
                f"{self.model_name}_{target}_shape",
            ])
        return names

    def _transform_params(self, raw_scale: torch.Tensor, raw_shape: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # NOTE: no hard clamp; use smooth boxed mappings instead
        scale = self._scale_from_raw(raw_scale)
        shape = self._shape_from_raw(raw_shape)
        return scale, shape

    def nan_loss(self, loss_tensor, targets, **kwargs):
        valid_mask = ~(torch.isnan(loss_tensor) | torch.isinf(loss_tensor))
        filtered = torch.where(valid_mask, loss_tensor, torch.zeros_like(loss_tensor))
        n = valid_mask.sum()
        if n > 0:
            return filtered.sum() / n
        print("[DEBUG] All losses invalid; setting loss to zero (nan_loss override)")
        return torch.tensor(0.0, device=loss_tensor.device, requires_grad=True)

    def forward(
        self,
        x: Tensor,
        targets_dict: Mapping,
        pad_masks: Mapping | None = None,
        context: Tensor = None,
    ):
        if x.ndim != 2 or pad_masks is not None:
            raise NotImplementedError(
                "Generalized normal regression tasks are supported only for global object level predictions."
            )

        preds = self.net(x, context)
        targets = self.get_targets(targets_dict)

        loss = None
        if targets is not None:
            eps = 1e-12
            # --- train-time stability knobs ---
            LOG_T_SOFT_CAP = 7.0        # cap log(|diff|/scale) so t <= ~e^7 ≈ 1096
            WINSOR_Q = 0.999            # clamp top 0.1% per-sample NLLs
            batch_losses = []

            for i in range(len(self.targets)):
                start = i * 3
                mean = preds[:, start]
                raw_scale = preds[:, start + 1]
                raw_shape = preds[:, start + 2]

                # Param transforms (boxed, smooth)
                scale, shape = self._transform_params(raw_scale, raw_shape)

                # Mask invalid targets
                target = targets[:, i]
                invalid = torch.isnan(target)
                valid = ~invalid
                target = torch.where(invalid, torch.zeros_like(target), target)

                # --- GN NLL: stable power; TRAIN uses soft tail cap ---
                diff = target - mean
                t = torch.abs(diff) / (scale + eps) + eps         # |diff|/scale
                log_t = torch.log(t)
                if self.training:
                    log_t = torch.clamp(log_t, max=LOG_T_SOFT_CAP)
                shape_power = torch.exp(shape * log_t)            # t^shape

                nll = (
                    torch.log(2.0 * scale + eps)
                    + torch.lgamma(1.0 / (shape + eps))
                    - torch.log(shape + eps)
                    + shape_power
                )

                # Per-sample NLL for valid entries
                this_loss = nll[valid]

                # Optional pT reweighting (parity with MoG)
                if self.loss_reweighting and this_loss.numel() > 0:
                    try:
                        pt_truth = targets_dict[self.input_name]["ptFromTruthDressedWZJet"][valid]
                        w = (pt_truth / (pt_truth.mean() + eps)).clamp_min(1e-3) ** self.gamma
                        this_loss = this_loss * w / (w.mean() + eps)
                    except Exception:
                        pass

                # --- TRAIN-ONLY robust reduction: winsorize extreme per-sample NLLs ---
                if self.training and this_loss.numel() >= 16:
                    q = torch.quantile(this_loss.detach(), WINSOR_Q)
                    this_loss = torch.clamp(this_loss, max=q)

                # Scalar batch NLL
                batch_nll = this_loss.mean() if this_loss.numel() > 0 else torch.tensor(0.0, device=preds.device)

                # --- soft preference around a healthy log-scale band (prevents α-collapse) ---
                log_scale = torch.log(scale + eps)
                lower = F.relu(self.log_scale_pref_min - log_scale) ** 2
                upper = F.relu(log_scale - self.log_scale_pref_max) ** 2
                scale_pref = (lower + upper).mean()

                # Base regularisation (keep beta freer by default)
                reg_term = torch.tensor(0.0, device=preds.device)
                if self.training and self.reg_penalty > 0:
                    reg_term = self.reg_penalty * (torch.log(scale + eps) ** 2).mean()
                    if self.reg_on_log_shape:
                        reg_term = reg_term + self.reg_penalty * (torch.log(shape + eps) ** 2).mean()

                # Adaptive multiplier (slow EMA to avoid batch-to-batch swings)
                if self.adaptive_regularization and this_loss.numel() > 0:
                    cur = batch_nll.detach()
                    if self._reg_scale_ema is None:
                        self._reg_scale_ema = cur
                    else:
                        self._reg_scale_ema = 0.99 * self._reg_scale_ema + 0.01 * cur
                    mult = self._reg_scale_ema.clamp(0.33, 3.0)
                else:
                    mult = torch.tensor(1.0, device=preds.device)

                batch_scale_pref = self.scale_pref_penalty * scale_pref * mult
                batch_reg = reg_term * mult

                # Final per-target batch scalar
                batch_total = batch_nll + batch_reg + batch_scale_pref

                if self.debug:
                    self.metrics = {
                        "gnr_loss": batch_total.detach(),
                        "gnr_nll": batch_nll.detach(),
                        "reg_term": batch_reg.detach(),
                        "scale_pref": (self.scale_pref_penalty * scale_pref).detach(),
                        "scale_mean": scale.mean().detach(),
                        "shape_mean": shape.mean().detach(),
                        "frac_small_scale": (scale < 0.01).float().mean().detach(),
                        "log_t_max": log_t.max().detach(),
                    }

                batch_losses.append(batch_total)

            # mean over targets
            loss = torch.stack(batch_losses).mean() * self.weight

        return preds, loss

    def run_inference(
        self, preds: torch.Tensor, labels: Tensors | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return means, scales, shapes after parameter transforms."""
        B = preds.shape[0]
        T = len(self.targets)
        params = preds.view(B, T, 3)

        means = params[..., 0]
        raw_scales = params[..., 1]
        raw_shapes = params[..., 2]

        scales = self._scale_from_raw(raw_scales)
        shapes = self._shape_from_raw(raw_shapes)

        if self.target_denominators is not None and labels is not None:
            for i in range(T):
                denom = labels[self.input_name][self.target_denominators[i]]
                means[:, i] *= denom
                scales[:, i] *= denom
        elif self.norm_params is not None:
            for i in range(T):
                means[:, i]  = means[:, i] * self.norm_params["std"][i] + self.norm_params["mean"][i]
                scales[:, i] = scales[:, i] * self.norm_params["std"][i]

        return means, scales, shapes

    def get_h5(self, preds: Tensor, labels: Tensors | None = None) -> np.ndarray:
        means, scales, shapes = self.run_inference(preds, labels)

        # First convert tensors to numpy arrays
        means_np = means.float().cpu().numpy()
        scales_np = scales.float().cpu().numpy()
        shapes_np = shapes.float().cpu().numpy()

        # Create dtypes for structured arrays
        means_dtype = np.dtype([(f"{self.model_name}_{target}", "f4") for target in self.targets])
        scales_dtype = np.dtype([
            (f"{self.model_name}_{target}_scale", "f4") for target in self.targets
        ])
        shapes_dtype = np.dtype([
            (f"{self.model_name}_{target}_shape", "f4") for target in self.targets
        ])

        # Convert to structured arrays
        means_array = u2s(means_np, means_dtype)
        scales_array = u2s(scales_np, scales_dtype)
        shapes_array = u2s(shapes_np, shapes_dtype)

        return means_array, scales_array, shapes_array

    def get_onnx(self, preds: Tensor, **kwargs) -> tuple:
        means, scales, shapes = self.run_inference(preds, kwargs.get("labels"))
        outputs = []
        for i in range(len(self.targets)):
            outputs.append(means[:, i].squeeze())
            outputs.append(scales[:, i].squeeze())
            outputs.append(shapes[:, i].squeeze())
        return tuple(outputs)
