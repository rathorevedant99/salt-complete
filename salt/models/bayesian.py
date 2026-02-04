import torch
import torch.distributions as dist
from torch import Tensor, nn
import math

from salt.models import Dense
from salt.utils.tensor_utils import attach_context


class BayesianLinear(nn.Module):
    """Bayesian linear layer that uses variational inference to model uncertainty in weights and biases.
    
    This layer represents weights and biases as Gaussian distributions and uses the local reparameterization
    trick for efficient training.
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        prior_sigma_1: float = 1.0,
        prior_sigma_2: float = 0.002,
        prior_pi: float = 0.5,
        bias: bool = True,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        
        # Prior parameters
        self.prior_sigma_1 = prior_sigma_1
        self.prior_sigma_2 = prior_sigma_2
        self.prior_pi = prior_pi
        
        # Variational parameters
        self.weight_mu = nn.Parameter(torch.Tensor(out_features, in_features))
        self.weight_rho = nn.Parameter(torch.Tensor(out_features, in_features))
        
        if bias:
            self.bias_mu = nn.Parameter(torch.Tensor(out_features))
            self.bias_rho = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias_mu', None)
            self.register_parameter('bias_rho', None)
            
        self.reset_parameters()
        
    def reset_parameters(self):
        # Initialize weights using Kaiming initialization
        nn.init.kaiming_uniform_(self.weight_mu, a=math.sqrt(5))
        nn.init.constant_(self.weight_rho, -6.0)  # Initialize to small variance
        
        if self.bias:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight_mu)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias_mu, -bound, bound)
            nn.init.constant_(self.bias_rho, -6.0)
            
    @property
    def weight_sigma(self):
        return torch.log1p(torch.exp(self.weight_rho))
    
    @property
    def bias_sigma(self):
        return torch.log1p(torch.exp(self.bias_rho))
    
    def forward(self, x: Tensor) -> Tensor:
        weight_sigma = self.weight_sigma
        weight = self.weight_mu + weight_sigma * torch.randn_like(weight_sigma)
        
        if self.bias:
            bias_sigma = self.bias_sigma
            bias = self.bias_mu + bias_sigma * torch.randn_like(bias_sigma)
        else:
            bias = None
            
        return nn.functional.linear(x, weight, bias)
    
    def kl_loss(self):
        """Compute the KL divergence loss for this layer.
        
        Returns
        -------
        Tensor
            Sum of KL divergences for weights and biases
        """
        # Get KL divergence for weights
        kl_weights = self._kl_divergence(
            self.weight_mu,
            self.weight_sigma,
            self.prior_sigma_1,
            self.prior_sigma_2,
            self.prior_pi
        )
        
        # Get KL divergence for biases if they exist
        if self.bias:
            kl_bias = self._kl_divergence(
                self.bias_mu,
                self.bias_sigma,
                self.prior_sigma_1,
                self.prior_sigma_2,
                self.prior_pi
            )
            # Sum over all dimensions
            total_kl = kl_weights.sum() + kl_bias.sum()
        else:
            total_kl = kl_weights.sum()
            
        # Monitor total KL
        if total_kl < 1e-6:
            print(f"\nTotal KL near zero: {total_kl.item():.6f}")
            if self.bias:
                print(f"kl_weights: {kl_weights.sum().item():.6f}")
                print(f"kl_bias: {kl_bias.sum().item():.6f}")
        
        # Final safety check
        total_kl = torch.clamp(total_kl, min=0.0, max=1e6)
        
        return total_kl
    
    def _kl_divergence(self, mu, sigma, sigma_1, sigma_2, pi, n_samples=100):
        """Compute KL divergence between the posterior and the prior.
        
        The prior is a mixture of two Gaussians with standard deviations sigma_1 and sigma_2.
        The posterior is a Gaussian with mean mu and standard deviation sigma.
        
        Parameters
        ----------
        mu : Tensor
            Mean of the posterior
        sigma : Tensor
            Standard deviation of the posterior
        sigma_1 : float
            First standard deviation of the prior
        sigma_2 : float
            Second standard deviation of the prior
        pi : float
            Mixing coefficient of the prior
            
        Returns
        -------
        Tensor
            KL divergence between posterior and prior
        """
        # Ensure positive parameters
        sigma = torch.abs(sigma)
        sigma_1 = float(sigma_1)
        sigma_2 = float(sigma_2)
        pi = float(pi)
        
        # Create the posterior distribution
        posterior = dist.Normal(mu, sigma)
        
        # Sample from the posterior
        samples = posterior.rsample((n_samples,))  # reparameterized for backprop
        
        # Compute log p(x) - log q(x) where:
        # p(x) is the posterior (Gaussian)
        # q(x) is the prior (mixture of Gaussians)
        
        # Log probability of posterior
        log_p = posterior.log_prob(samples)
        
        # Log probability of prior mixture
        # Use log-sum-exp trick for numerical stability
        comp1 = dist.Normal(0.0, sigma_1)
        comp2 = dist.Normal(0.0, sigma_2)
        
        # Compute log probabilities for each component
        log_q1 = comp1.log_prob(samples)
        log_q2 = comp2.log_prob(samples)
        
        # Add log of mixing coefficients
        log_q1 = log_q1 + torch.log(torch.tensor(pi))
        log_q2 = log_q2 + torch.log(torch.tensor(1 - pi))
        
        # Combine using log-sum-exp trick
        max_log_q = torch.max(log_q1, log_q2)
        log_q = max_log_q + torch.log(
            torch.exp(log_q1 - max_log_q) + torch.exp(log_q2 - max_log_q) + 1e-10
        )
        
        # Compute KL divergence
        kl_estimate = torch.mean(log_p - log_q)
        
        # Monitor KL behavior
        if torch.isnan(kl_estimate) or torch.isinf(kl_estimate):
            print(f"\nKL Divergence Issue:")
            print(f"mu: mean={mu.mean().item():.4f}, std={mu.std().item():.4f}")
            print(f"sigma: mean={sigma.mean().item():.4f}, std={sigma.std().item():.4f}")
            print(f"log_p: mean={log_p.mean().item():.4f}, std={log_p.std().item():.4f}")
            print(f"log_q: mean={log_q.mean().item():.4f}, std={log_q.std().item():.4f}")
            
            # If we have numerical issues, use a simpler approximation
            sigma_prior = max(sigma_1, sigma_2)
            kl_estimate = 0.5 * (
                torch.log(sigma_prior**2 / sigma**2) 
                + (sigma**2 + mu**2) / sigma_prior**2 
                - 1
            ).mean()
        elif kl_estimate < 1e-6:  # Track when KL is very close to 0
            print(f"\nKL near zero: {kl_estimate.item():.6f}")
            print(f"mu: mean={mu.mean().item():.4f}, std={mu.std().item():.4f}")
            print(f"sigma: mean={sigma.mean().item():.4f}, std={sigma.std().item():.4f}")
        
        # Final safety check
        kl_estimate = torch.clamp(kl_estimate, min=0.0, max=1e6)
        
        return kl_estimate

class BayesianDense(Dense):
    """Bayesian dense network that uses variational inference for all layers.
    
    This is a Bayesian version of the standard Dense network that represents weights
    and biases as probability distributions and uses variational inference to learn
    their parameters.
    """
    def __init__(
        self,
        input_size: int,
        output_size: int | None = None,
        hidden_layers: list[int] | None = None,
        hidden_dim_scale: int = 2,
        activation: str = "ReLU",
        final_activation: str | None = None,
        dropout: float = 0.0,
        bias: bool = True,
        context_size: int = 0,
        prior_sigma_1: float = 1.0,
        prior_sigma_2: float = 0.002,
        prior_pi: float = 0.5,
    ) -> None:
        """Initialize a Bayesian dense network.
        
        Parameters
        ----------
        input_size : int
            Input size
        output_size : int, optional
            Output size. If not specified this will be the same as the input size.
        hidden_layers : list[int], optional
            Number of nodes per layer, if not specified, the network will have
            a single hidden layer with size `input_size * hidden_dim_scale`.
        hidden_dim_scale : int, optional
            Scale factor for the hidden layer size.
        activation : str, optional
            Activation function for hidden layers.
            Must be a valid torch.nn activation function.
        final_activation : str, optional
            Activation function for the output layer.
            Must be a valid torch.nn activation function.
        dropout : float, optional
            Apply dropout with the supplied probability.
        bias : bool, optional
            Whether to use bias in the linear layers.
        context_size : int, optional
            Size of the context tensor, 0 means no context information is provided.
        prior_mu_1: float, optional

        prior_sigma_1 : float, optional
            First standard deviation of the Gaussian mixture prior.
        prior_mu_2: float, optional

        prior_sigma_2 : float, optional
            Second standard deviation of the Gaussian mixture prior.
        prior_pi : float, optional
            Mixing coefficient of the Gaussian mixture prior.
        """
        super().__init__(
            input_size=input_size,
            output_size=output_size,
            hidden_layers=hidden_layers,
            hidden_dim_scale=hidden_dim_scale,
            activation=activation,
            final_activation=final_activation,
            dropout=dropout,
            bias=bias,
            context_size=context_size,
        )
        
        # Replace standard linear layers with Bayesian ones
        layers = []
        num_layers = len(self.node_list) - 1
        
        for i in range(num_layers):
            if dropout:
                layers.append(nn.Dropout(dropout))
                
            # Bayesian linear layer
            layers.append(BayesianLinear(
                self.node_list[i],
                self.node_list[i + 1],
                prior_sigma_1=prior_sigma_1,
                prior_sigma_2=prior_sigma_2,
                prior_pi=prior_pi,
                bias=bias
            ))
            
            # Activation for all but final layer
            if i != num_layers - 1:
                layers.append(getattr(nn, activation)())
            elif final_activation:
                layers.append(getattr(nn, final_activation)())
                
        self.net = nn.Sequential(*layers)
        
    def forward(self, x: Tensor, context: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if self.context_size and context is not None:
            x = attach_context(x, context)
            
        # Forward pass through network
        output = self.net(x)
        
        # Compute KL divergence
        kl = sum(layer.kl_loss() for layer in self.net if isinstance(layer, BayesianLinear))
        
        return output, kl
        
    def kl_divergence(self) -> Tensor:
        """Compute total KL divergence across all layers."""
        return sum(layer.kl_loss() for layer in self.net if isinstance(layer, BayesianLinear)) 
 