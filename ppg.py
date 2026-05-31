import torch
from typing import Optional, Tuple, Any
from einops import rearrange

#----------------------------------------------------------------------------
# Some values in config will be turned to strings. The following map defines
# the deserialization for objects commonly found in configurations.

DESERIALIZATION_MAP = {
        "torch.float16" : torch.float16,
        "torch.float32" : torch.float32,
        "torch.float64" : torch.float64,
        "tensor([], size=(1, 0, 0, 0))" : torch.zeros(1, 0, 0, 0),
    }

#----------------------------------------------------------------------------
# Helper function to assign buffers for arguments that 'may' be torch.Tensor

def _maybe_register_buffer(module, name, value):
    if value is not None:
        module.register_buffer(name, torch.tensor(value))
    else:
        setattr(module, name, None)

#----------------------------------------------------------------------------
# Helper function to assign get pretty-printed attributes.

def _get_obj_attribute_as_lines(obj, names):
    lines = []
    for name in names:
        lines.append(f"  ({name}): {getattr(obj, name)}")
    return "\n".join(lines)


#----------------------------------------------------------------------------
# Convenience class that behaves like a dict but allows access with the attribute syntax.

class EasyDictNested(dict):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Convert nested dict in initial dict 
        for key, value in list(self.items()):
            if isinstance(value, dict) and not isinstance(value, EasyDictNested):
                super().__setitem__(key, EasyDictNested(value))
            
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __delattr__(self, name: str) -> None:
        del self[name]

    def __setitem__(self, key: str, value: Any) -> None:
        # Convert passed dict to EasyDict
        if isinstance(value, dict) and not isinstance(value, EasyDictNested):
            value = EasyDictNested(value)
        super().__setitem__(key, value)

    def set_nested(self, keys: tuple, value : Any) -> None:
        current = self
        for i, key in enumerate(keys[:-1]):
            if not isinstance(current[key], dict):
                raise TypeError(f"Key '{key}' at depth {i} is not a dictionary")
            if key not in current:
                raise KeyError(f"Key '{key}' not found at depth {i}")
            current = current[key]
        current[keys[-1]] = value

# ------------------------------------------------------------------------------------------
# Recursively traverses a nested dictionary and replaces placeholders with actual values.

def replace_placeholders(data, fill_ins, placeholder_prefix='__fill_in_later_'):
    # Process dictionary - recursively handle each value
    if isinstance(data, dict):
        return {key: replace_placeholders(value, fill_ins, placeholder_prefix) 
                for key, value in data.items()}
    # Process list - recursively handle each element
    elif isinstance(data, list):
        return [replace_placeholders(item, fill_ins, placeholder_prefix) 
                for item in data]
    # Found a placeholder - try to replace it
    elif isinstance(data, str) and data.startswith(placeholder_prefix):
        placeholder_key = data[len(placeholder_prefix):]  # Extract the key part
        if placeholder_key in fill_ins:
            return fill_ins[placeholder_key]
        # If no replacement found, leave the placeholder as-is
        else:
            return data
    # Not a placeholder - return as-is
    else:
        return data

#----------------------------------------------------------------------------
# Sigmoidal time gating functions.

class NoiseGate(torch.nn.Module):
    def __init__(self, type_gate: str, nu: float,   noise_onset : float = float('inf'), decimals: int=4, n: int=3):
        super().__init__()
        self.type_gate = type_gate
        self.decimals=decimals
        self.n = n
        self.register_buffer("nu", torch.tensor(nu))
        self.register_buffer("noise_onset", torch.tensor(noise_onset))

        if type_gate == "quadratic":
            self._gate = self._quadratic_gate
        elif type_gate == "heaviside":
            self._gate = self._heaviside_gate
        elif type_gate == "hill":
            # The Hill gate noise^n / (noise^n + nu^n) converges to the
            # Heaviside step as n -> inf, so n = inf selects the Heaviside gate.
            if self.n == float("inf"):
                self._gate = self._heaviside_gate
            else:
                self._gate = self._hill_gate
        else:
            raise ValueError(f"Unknown gating type: {type_gate!r}")

    def forward(self, noise):
        noise = self.round(noise)
        if noise > self.round(self.noise_onset):
            return torch.zeros_like(noise)
        return self._gate(noise)

    def _quadratic_gate(self, noise):
        return noise**2 / (noise**2 + self.nu**2)

    def _hill_gate(self, noise):
        return noise**self.n / (noise**self.n + self.nu**self.n)

    def _heaviside_gate(self, noise):
        if noise >= self.round(self.nu):
            return torch.ones_like(noise)
        else:
            return torch.zeros_like(noise)
    
    def round(self, x):
        x = torch.as_tensor(x, dtype=torch.float32)
        return torch.round(x, decimals=self.decimals)
    
    def extra_repr(self):
        return _get_obj_attribute_as_lines(self, ["type_gate", "decimals", "nu", "noise_onset"])


#----------------------------------------------------------------------------
# Different classes for evaluating the pullback operation.

class PullbackNumericalDifferentiation(torch.nn.Module):
    def __init__(self, step_size_slope, step_size_intercept):
        super().__init__()
        self.register_buffer("slope", torch.tensor(step_size_slope))
        self.register_buffer("intercept", torch.tensor(step_size_intercept))
    
    def step_size(self, noise):
        return  noise**2 * self.slope + self.intercept

    @torch.no_grad()
    def forward(self, latent_inv, z, dz, noise):
        z_perturbed = z + self.step_size(noise) * dz
        x_perturbed = latent_inv(z_perturbed, noise)
        x_original = latent_inv(z, noise)
        dx = (x_perturbed - x_original) / self.step_size(noise)
        return dx

class PullbackLinear(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @torch.no_grad()
    def forward(self, latent_inv, __z, dz, noise):
        dx = latent_inv(dz, noise)
        return dx

class PullbackJVP(torch.nn.Module):
    def __init__(self):
        super().__init__()

    @torch.no_grad()
    def forward(self, latent_inv, z, dz, noise):
        # efficient/flash attention backends don't support forward-mode AD;
        # force the math (unfused) backend for the duration of the JVP call.
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.MATH):
            _, dx = torch.func.jvp(lambda z: latent_inv(z, noise), (z,), (dz,))
        return dx

#----------------------------------------------------------------------------
# Attention weights for the score of mixture of Gaussians
# Essentialy performs softmax(-1/2 Mahalanobis(x)^2 + ln(weight) + ln(Z))
# However in our case Z and weighting are equal so can be ignored.
# Includes optional modificaitons like Temperature parameter and normalization before softmax
# See equation ..

class AttentionMixture(torch.nn.Module):
    def __init__(self, means, std, T=1.0, eps=1e-8,
                 normalize=None, pass_diff=False):
        super().__init__()
        self.register_buffer("means", means)    # (B, N, *D)
        self.std = std
        self.T = T
        self.eps = eps
        self.pass_diff = pass_diff

        if normalize not in (None, "sqrt_d", "std"):
            raise ValueError(f"normalize must be None, 'sqrt_d', or 'std', got {normalize!r}")
        self.normalize = normalize

    def mahalanobis(self, diff):
        """Mahalanobis distance with isotropic covariance: sqrt(diff^T diff / (std² + eps)).

        diff: (B, N, *D) — flattened internally to (B, N, flat_D) before summing.
        Returns: (B, N)
        """
        diff_flat = torch.flatten(diff, start_dim=2)  # (B, N, flat_D)
        return (diff_flat.pow(2).sum(dim=-1) / (self.std ** 2 + self.eps)).sqrt()  # (B, N)

    def forward(self, x):
        # Option to directly pass the difference between means and x
        diff = x
        if not self.pass_diff:
            diff = self.means - x.unsqueeze(1)  # (B, N, *D)
        assert diff.shape == self.means.shape, f"Expect diff shape: {self.means.shape}, got: {diff.shape}"

        # Compute attention weights from Mahalanobis distance
        mahal = self.mahalanobis(diff)  # (B, N)
        mahal_sq = mahal.pow(2)

        if self.normalize == "sqrt_d":
            D = torch.flatten(diff, start_dim=2).shape[-1]
            mahal_sq = mahal_sq / (D ** 0.5)
        elif self.normalize == "std":
            mahal_sq = mahal_sq / (mahal_sq.std(dim=-1, keepdim=True) + self.eps)

        logits = -1/2 * 1/self.T * mahal_sq  # (B, N)
        attn = torch.nn.functional.softmax(logits, dim=-1)  # (B, N)

        assert attn.shape == self.means.shape[:2], f"Expect attention shape: {self.means.shape[:2]}, got: {tuple(attn.shape)}"
        return attn

#----------------------------------------------------------------------------
# Score for a noise-gated and diffused mixture of Dirac-Delta functions 

class ScoreGatedDiracMixture(torch.nn.Module):
    """Score for a noise-gated mixture of Dirac deltas.

    means must have shape (batch, n_modes, *data_shape).
    If means_has_mode_dim=False, an n_modes=1 dimension is inserted at dim 1.
    """

    def __init__(
            self,
            means,                          # (batch, n_modes, *data_shape) or None
            noise_gate,
            noise,
            *,
            channeled = False,
            means_has_mode_dim = True,      # if False, unsqueezes dim 1 to add mode dim
            mean_scale = None,              # callable(sigma)->scalar or "vp"/"ve"
            attention_kwargs = {},
        ):
        super().__init__()

        if means is None:
            means = torch.zeros(1, 1, 1)
            self._initialized = False
        else:
            self._initialized = True
            if not means_has_mode_dim:
                means = means.unsqueeze(1)
            assert means.ndim >= 2, (
                f"means must have shape (batch, n_modes, *data_shape), "
                f"got {tuple(means.shape)}"
            )

        # Mean-scale: how to scale means given noise σ.
        # VE: scale=1 (x_t = x₀ + σε), VP: scale=√(1-σ²) (x_t = √ᾱ·x₀ + σε)
        if mean_scale is None or mean_scale == "ve":
            self.mean_scale = lambda sigma: 1.0
        elif mean_scale == "vp":
            self.mean_scale = lambda sigma: (1 - sigma**2).sqrt()
        elif callable(mean_scale):
            self.mean_scale = mean_scale
        else:
            raise ValueError(f"mean_scale must be None, 've', 'vp', or callable, got {mean_scale!r}")
        self._mean_scale_arg = mean_scale

        self.register_buffer("means", means)
        self.noise = noise
        self.noise_gate = noise_gate
        self.channeled = channeled
        self.n_modes = self.means.shape[1]  # dim 1 is always the mode dimension

        if self.channeled:
            self._score = self._score_for_mixture_channeled
            self.attention = AttentionMixture(
                    rearrange(self.means, "B N C ... -> B (N C) ... "),
                    self.noise_gate.nu,
                    pass_diff=True,
                    **attention_kwargs)
        elif self.n_modes == 1:
            self._score = self._score_single_component
            self.attention = None
        else:
            self._score = self._score_for_mixture
            self.attention = AttentionMixture(
                    self.means,
                    self.noise_gate.nu,
                    pass_diff=True,
                    **attention_kwargs)

    def forward(self, x, t):
        if not self._initialized:
            raise RuntimeError("means not set — call update() first")
        if self.should_eval(x, t):
            return self._score(x, t)
        else:
            return torch.zeros_like(x)

    def should_eval(self, x, t):
        if self.noise_gate(t) < 1e-4:
            return False
        return True

    def _score_single_component(self, x, t):
        means_flat = self.means.squeeze(1)  # (B, 1, *D) -> (B, *D)
        noise = self.noise(t)
        scaled_means = self.mean_scale(noise) * means_flat
        score = self.noise_gate(noise) * (scaled_means - x) / (noise**2)
        return score

    def _score_for_mixture(self, x, t):
        noise = self.noise(t)
        scaled_means = self.mean_scale(noise) * self.means
        dif_x_to_mu = scaled_means - x.unsqueeze(1)   # (B, N, *D)
        attn = self.attention(dif_x_to_mu)          # (B, N)
        weights = attn * self.noise_gate(noise).unsqueeze(0)        # (B, N)
        score =  torch.einsum("BN, BN... -> B...", weights, dif_x_to_mu) / (noise**2) # (B, *D)
        return score

    def _score_for_mixture_channeled(self, x, t):
        noise = self.noise(t)
        scaled_means = self.mean_scale(noise) * self.means
        dif_x_to_mu = scaled_means - x.unsqueeze(1)                                   # (B, N, C, *D) = (1, N, C, *D) - (B, 1, C, *D)
        dif_x_to_mu_flat = rearrange(dif_x_to_mu, "B N C ... -> B (N C) ...")
        attn = self.attention(dif_x_to_mu_flat)  # (B, N*C)
        attn = rearrange(attn, "B (N C) -> B N C", N=self.n_modes)                  # (B, N, C)
        weights = attn * self.noise_gate(noise)                                     # (B, N, C)
        score =  torch.einsum("BNC, BNC... -> BC...", weights, dif_x_to_mu) / noise ** 2 # (B, C, *D)
        return score

    def update(self, means, means_has_mode_dim=True):
        return ScoreGatedDiracMixture(means, self.noise_gate, self.noise,
                                      channeled=self.channeled, means_has_mode_dim=means_has_mode_dim,
                                      mean_scale=self._mean_scale_arg)

    @property
    def nu(self):
        return self.noise_gate.nu

    def extra_repr(self):
        lines = [
            f"  (score_fn): {self._score.__name__}",
            f"  (channeled): {self.channeled}",
            f"  (mean_scale): {self._mean_scale_arg}",
            f"  (shp_means): {list(self.means.shape)}",
        ]
        return "\n".join(lines)

#----------------------------------------------------------------------------
# Partition schedulers: map a noise level σ to a block structure (N, k).

class PartitionScheduler(torch.nn.Module):
    """Abstract base. forward(sigma) -> (N, k) for uniform schedulers,
    or a list of block sizes for non-uniform schedulers."""

    def forward(self, sigma):
        raise NotImplementedError


class UniformRankScheduler(PartitionScheduler):
    """Equal-sized blocks of rank k(σ).

    Inverts the exact expectation

        E[γ] = Γ((k+1)/2) · Γ(n/2) / (Γ(k/2) · Γ((n+1)/2))

    where γ = ‖P_k x‖ for a unit vector x and a random k-dim projection in
    n = d dimensions (γ² ~ Beta(k/2, (n-k)/2)). Given a target g = gate(σ),
    the continuous root k*(g) is found by linear interpolation of a precomputed
    table, then rounded to the nearest integer.

    N is always 1 (single block of size k acting on the full d dimensions).
    """

    def __init__(self, noise_gate, d, k_min=0):
        super().__init__()
        self.noise_gate = noise_gate
        self.d = int(d)
        self.k_min = int(k_min)
        # Precompute E[γ](k) for k = 1 … d so forward() is O(log d).
        self._g_table = self._build_table()

    def _build_table(self):
        """Return a list of E[γ](k) for k = 1 … d."""
        from math import lgamma, exp
        n = self.d
        log_Gn2    = lgamma(n / 2)
        log_Gn12   = lgamma((n + 1) / 2)
        table = []
        for k in range(1, n + 1):
            val = exp(lgamma((k + 1) / 2) + log_Gn2
                      - lgamma(k / 2) - log_Gn12)
            table.append(val)
        return table   # table[k-1] = E[γ](k)

    def _solve_k(self, g):
        """Return continuous k such that E[γ](k) = g, via linear interpolation."""
        if g <= 0.0:
            return 0.0
        table = self._g_table
        if g >= table[-1]:
            return float(self.d)
        # Binary search for the interval [k_lo, k_hi] straddling g
        lo, hi = 0, len(table) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if table[mid] < g:
                lo = mid + 1
            else:
                hi = mid
        # lo is the first index where table[lo] >= g
        if lo == 0:
            # Interpolate between k=0 (g=0) and k=1 (g=table[0])
            return g / table[0]
        g_lo, g_hi = table[lo - 1], table[lo]
        frac = (g - g_lo) / (g_hi - g_lo)
        return lo + frac   # k is 1-indexed so lo == k_lo

    def forward(self, sigma):
        gate     = self.noise_gate(sigma)
        gate_val = float(gate.item() if torch.is_tensor(gate) else gate)
        k_real   = self._solve_k(gate_val)
        k        = max(self.k_min, min(int(round(k_real)), self.d))
        N        = 1 if k == 0 else self.d // k
        return N, k

    def extra_repr(self):
        return _get_obj_attribute_as_lines(self, ["d", "k_min"])


#----------------------------------------------------------------------------
# Orthogonal partition: holds an orthogonal basis (as a LinearLatentMap) and
# a scheduler that picks the block structure as a function of σ.

class OrthogonalPartition(torch.nn.Module):
    """Block-diagonal orthogonal partition {P_i} of a flat vector space.

    The basis is supplied as a ``LinearLatentMap`` (``basis_map``) that encodes
    ambient flat vectors into the partition-diagonal frame. ``AmbientLatentMap``
    gives the identity-basis fast path; a ``MatrixLatentMap(Q)`` (with orthogonal
    Q and ``mat_inv = Q.T``) gives the general orthogonal case.

    Inputs are assumed to be flat: shape ``(B, d)``.
    """

    def __init__(self, basis_map, scheduler):
        super().__init__()
        self.basis_map = basis_map
        self.scheduler = scheduler

    @property
    def d(self):
        return self.scheduler.d

    def forward(self, sigma):
        return self.scheduler(sigma)

    def encode(self, v):
        return self.basis_map(v)

    def decode(self, z):
        return self.basis_map.inv(z)

    def extra_repr(self):
        return f"  (d): {self.d}"


#----------------------------------------------------------------------------
# Score for partition-guided diffusion sampling.
#
# Specialization of ScoreGatedDiracMixture where the N(t) mixture modes are the
# partition blocks {P_i} and the per-mode means are computed dynamically from
# (mu, x, partition(σ)). Attention is positive-exponent softmax over
# ||P_i (x - mu)||². The noise_gate is *not* multiplied into the score —
# its effect enters via the partition scheduler that picks k(σ).

class ScorePartitionGuided(ScoreGatedDiracMixture):

    def __init__(
            self,
            mu,                  # (B, *D) — no mode dim (or (B, 1, *D) with means_has_mode_dim=True)
            partition,           # OrthogonalPartition
            noise_gate,
            noise,
            *,
            means_has_mode_dim=False,
            mean_scale=None,
        ):
        # Bypass ScoreGatedDiracMixture.__init__ — no mode dim, no static means,
        # no AttentionMixture.
        torch.nn.Module.__init__(self)

        if mu is None:
            mu = torch.zeros(1, 1)
            self._initialized = False
        else:
            self._initialized = True
            if means_has_mode_dim:
                assert mu.shape[1] == 1, (
                    f"ScorePartitionGuided expects a single mode; got mode dim {mu.shape[1]}"
                )
                mu = mu.squeeze(1)

        if mean_scale is None or mean_scale == "ve":
            self.mean_scale = lambda sigma: 1.0
        elif mean_scale == "vp":
            self.mean_scale = lambda sigma: (1 - sigma**2).sqrt()
        elif callable(mean_scale):
            self.mean_scale = mean_scale
        else:
            raise ValueError(f"mean_scale must be None, 've', 'vp', or callable, got {mean_scale!r}")
        self._mean_scale_arg = mean_scale

        self.register_buffer("mu", mu)
        self.noise = noise
        self.noise_gate = noise_gate
        self.partition = partition
        self.channeled = False
        self.attention = None

    @property
    def means(self):
        # Compatibility shim: parent's API exposes (B, N, *D) means. Here the
        # "modes" are dynamic (partition blocks), so this surfaces mu with a
        # singleton mode dim.
        return self.mu.unsqueeze(1)

    def _score(self, x, t):
        sigma = self.noise(t)
        scaled_mu = self.mean_scale(sigma) * self.mu
        delta = scaled_mu - x                                   # (B, *D)

        N, k = self.partition(sigma)
        if k == 0:
            return torch.zeros_like(x)

        B = delta.shape[0]
        delta_flat = delta.reshape(B, -1)                       # (B, flat_D)

        z = self.partition.encode(delta_flat)                   # (B, d)
        active = N * k

        z_active = z[..., :active]                              # (B, N*k)
        z_blocks = z_active.view(B, N, k)                       # (B, N, k)

        ell = z_blocks.pow(2).sum(dim=-1)                       # (B, N) = ||P_i Δ||²
        ell = ell / (2 * (sigma**2 + self.noise_gate.nu**2))
        w = torch.nn.functional.softmax(ell, dim=-1)            # positive exponent

        z_out_active = (w.unsqueeze(-1) * z_blocks).reshape(B, active)
        z_out = torch.zeros_like(z)
        z_out[..., :active] = z_out_active

        out_flat = self.partition.decode(z_out)                 # (B, flat_D)
        out = out_flat.reshape(delta.shape)
        return out / sigma**2

    def update(self, mu, means_has_mode_dim=True):
        return ScorePartitionGuided(
            mu, self.partition, self.noise_gate, self.noise,
            means_has_mode_dim=means_has_mode_dim,
            mean_scale=self._mean_scale_arg,
        )

    def extra_repr(self):
        lines = [
            f"  (mean_scale): {self._mean_scale_arg}",
            f"  (shp_mu): {list(self.mu.shape)}",
        ]
        return "\n".join(lines)


#----------------------------------------------------------------------------
# Pushforward-Pullback Vector Field

class PushPullVF(torch.nn.Module):
    def __init__(
        self,
        vector_field,       # Vector field for most inner space
        maps,               # Mappings from ambient space to feature space f(x, t) = z, with inv g(z, t) = x
        pullbacks,          # Operation defining how to map V(z, t) to V(x, t)
        scale=1.0,          # Scaling of the gradients
    ):
        super().__init__()
        self.vf_inner = vector_field
        self.maps = torch.nn.ModuleList(maps)
        self.pullbacks = pullbacks
        self.scale = scale


    def forward(self, x, t):
        if self.should_eval(x, t):
            return self.scale * self.encode_and_pull(x, t)
        else:
            return torch.zeros_like(x)

    def encode_and_pull(self, x, t):
        
        zs = self.encode(x, t)
        z_inner = zs[-1]
        v_z = self.vf_inner(z_inner, t)
        assert z_inner.shape == v_z.shape, f"Inner z and v_z shape mismatch, got: {z_inner.shape}, {v_z.shape}"
        v_x = self.pullback(zs, v_z, t)
        assert x.shape == v_x.shape, f"x and v_x shape mismatch, got: {x.shape}, {v_x.shape}"
        return v_x

    def encode(self, x, t=None):
        zs = [x]
        for map_ in self.maps:
            zs.append(map_(zs[-1], t))
        return zs

    def pullback(self, zs, v_in, noise):
        for map_, pb in zip(reversed(self.maps), reversed(self.pullbacks)):
            z_in = zs.pop()
            v_out = pb(map_.inv, z_in, v_in, noise)
            v_in = v_out 
        return v_out 


    def project(self, x, t=None):
        """Project x onto the subspace defined by the maps (encode then decode)."""
        z = x
        for map_ in self.maps:
            z = map_(z, t)
        for map_ in reversed(self.maps):
            z = map_.inv(z, t)
        return z

    def should_eval(self, x, t):
        if self.scale == 0:
            return False

        if hasattr(self.vf_inner, "should_eval"):
            return self.vf_inner.should_eval(x, t)
        else:
            return True

    def update(self, state, examples_has_mode_dim=False):
        examples = state.examples
        if not examples_has_mode_dim:
            examples = examples.unsqueeze(1)               # (B, *D) -> (B, 1, *D)
        B, N, *shp_data = examples.shape                   # (B, N, *D)
        encoded_flat = self.encode(examples.reshape(B * N, *shp_data), t=None)[-1]
        encoded = encoded_flat.reshape(B, N, *encoded_flat.shape[1:])  # (B, N, *D')
        self.vf_inner = self.vf_inner.update(encoded)

    @property
    def nu(self):
        return self.vf_inner.nu

    @property
    def noise_gate_inner(self):
        return self.vf_inner.noise_gate
    @property
    def is_projection(self):
        """True when all pulbacks are linear a meaning encode→decode is an orthogonal projection."""
        return all(isinstance(pb, PullbackLinear) for pb in self.pullbacks) 

    @property
    def is_ambient(self):
        """True when only map is AmbientMap"""
        return all(isinstance(map_, AmbientLatentMap) for map_ in self.maps)

    def extra_repr(self):
        lines = [f"(scale): {self.scale} \n(pullbacks): "]
        for i, pb in enumerate(self.pullbacks):
            if hasattr(pb, "__name__"):
                name = pb.__name__
            else:
                name = type(pb).__name__
            lines.append(f"  ({i}): {name}")
        return "\n".join(lines)


#----------------------------------------------------------------------------
# A Register object is defined which maps key words to specific creation
# functions via a decorator. We build a registry for latents and pullback

class Registry:
    def __init__(self):
        self._register = {}

    def register(self, name):
        def wrapper(obj):
            self._register[name] = obj
            return obj
        return wrapper

    def __getitem__(self, key):
        return self._register[key]

registry_maps = Registry()
registry_pullback = Registry()
registry_noise = Registry()
registry_partition = Registry()


@registry_partition.register("uniform")
def _build_uniform_partition_scheduler(noise_gate, d, k_min=1):
    return UniformRankScheduler(noise_gate, d, k_min=k_min)

#----------------------------------------------------------------------------
# Classes for the latents and latent inverses. 

class LatentMap(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.is_channeled = False

    def forward(self, x, *args, **kwargs):
        """Encode x to latent space"""
        raise NotImplementedError

    def inv(self, z, *args, **kwargs):
        """Decode z back to original space"""
        raise NotImplementedError


class LinearLatentMap(LatentMap):
    """Base class for latent maps that are linear.

    Subclasses implement ``_inv`` (raw inverse) and expose a ``projection_ratio``
    property (returns None by default).
    ``dim_in`` is set at construction when known, or lazily on the first forward call.
    """
    is_linear = True

    def __init__(self, dim_in=None):
        super().__init__()
        self.dim_in = dim_in

    @property
    def projection_ratio(self):
        """L / D: ratio of projected to ambient dimensions. None if unknown."""
        return None   # subclasses override when the ambient dimension is known

    def inv(self, z, *args, **kwargs):
        return self._inv(z, *args, **kwargs)

    def _inv(self, z, *args, **kwargs):
        raise NotImplementedError


@registry_maps.register("ambient")
class AmbientLatentMap(LinearLatentMap):
    def __init__(self):
        super().__init__(dim_in=None)   # inferred on first forward

    def forward(self, x, *args, **kwargs):
        if self.dim_in is None:
            self.dim_in = x.shape[-1]
        return x

    def _inv(self, z, *args, **kwargs):
        return z


class MatrixLatentMap(LinearLatentMap):
    """Linear map defined by a matrix and its (pseudo-)inverse.

    mat rank 2 (L, D):    x (*, D) -> z (*, L)        [unchanneled]
    mat rank 3 (C, L, D): x (*, D) -> z (*, C, L)     [channeled]
    ``dim_in`` is L (the inner space dimension per feature).

    """

    def __init__(self, mat: torch.Tensor, mat_inv: torch.Tensor = None, device=None):
        if mat.ndim not in (2, 3):
            raise ValueError(f"mat must be rank 2 or 3, got rank {mat.ndim}")
        super().__init__(dim_in=mat.shape[-2])
        self._dim_out = mat.shape[-1]

        if mat.ndim == 2:
            self.is_channeled = False
            self._dispatch_fwd = self._forward_unchanneled
            self._dispatch_inv = self._inv_unchanneled
        else:
            self.is_channeled = True
            self._dispatch_fwd = self._forward_channeled
            self._dispatch_inv = self._inv_channeled

        if device is not None:
            mat = mat.to(device)
            if mat_inv is not None:
                mat_inv = mat_inv.to(device)
        if mat_inv is None:
            mat_inv = torch.linalg.pinv(mat)
        self.register_buffer('mat', mat)
        self.register_buffer('mat_inv', mat_inv)

    @property
    def projection_ratio(self):
        return self.dim_in / self._dim_out   # L / D

    def forward(self, x, *args, **kwargs):
        return self._dispatch_fwd(x)

    def _inv(self, z, *args, **kwargs):
        return self._dispatch_inv(z)

    def _forward_unchanneled(self, x):
        return torch.einsum("ld, ...d -> ...l", self.mat, x)

    def _inv_unchanneled(self, z):
        return torch.einsum("dl, ...l -> ...d", self.mat_inv, z)

    def _forward_channeled(self, x):
        return torch.einsum("cld, ...d -> ...cl", self.mat, x)

    def _inv_channeled(self, z):
        return torch.einsum("cdl, ...cl -> ...d", self.mat_inv, z)

class CoordinateSelectMap(LinearLatentMap):
    """Projects onto a subset of coordinate axes along the final dimension.

    Equivalent to multiplying by a submatrix of the identity (P = I[indices, :]).
    The pseudo-inverse P+ embeds back into D-dimensional space with zeros in the complement.

    forward: (..., D) -> (..., len(indices))  — selects coordinates at `indices`.
    inv:     (..., len(indices)) -> (..., D)  — embeds back with zeros elsewhere.
    ``dim_in`` is len(indices) (the inner space dimension).
    """

    def __init__(self, indices, D=None):
        super().__init__(dim_in=len(indices))
        self.indices = list(indices)
        self._D = D   # full input dimension; inferred on first forward if not supplied

    @property
    def projection_ratio(self):
        if self._D is None:
            return None
        return self.dim_in / self._D   # L / D

    def forward(self, x, *args, **kwargs):
        if self._D is None:
            self._D = x.shape[-1]
        return x[..., self.indices]

    def _inv(self, z, *args, **kwargs):
        if self._D is None:
            raise RuntimeError("inv called before forward — D is unknown")
        out = torch.zeros(*z.shape[:-1], self._D, dtype=z.dtype, device=z.device)
        out[..., self.indices] = z
        return out


@registry_maps.register("hf")
class HFLatentMap(LatentMap):
    def __init__(self, autoencoder, name, half_precision=False, compile=False,
                 compile_mode="reduce-overhead", stochastic_encode=True):
        # compile_mode: "default" (safe), "reduce-overhead" (faster for repeated same-shape calls),
        #               "max-autotune" (most speed, longest first-call compilation)
        # stochastic_encode: if True, sample from q(z|x); if False, use the posterior mean (deterministic)
        super().__init__()
        from diffusers import AutoencoderKL, AsymmetricAutoencoderKL, ConsistencyDecoderVAE, AutoencoderTiny
        Autoencoder = {
            "kl":          AutoencoderKL,
            "asymmetric":  AsymmetricAutoencoderKL,
            "consistency": ConsistencyDecoderVAE,
            "tiny":        AutoencoderTiny,
        }[autoencoder]

        _load_kwargs = {"low_cpu_mem_usage": False} if autoencoder == "tiny" else {}
        if half_precision:
            _load_kwargs["torch_dtype"] = torch.float16
        try:
            self.vae = Autoencoder.from_pretrained(name, subfolder="vae", use_safetensors=True, **_load_kwargs)
        except Exception:
            try:
                self.vae = Autoencoder.from_pretrained(name, use_safetensors=True, **_load_kwargs)
            except Exception:
                try:
                    self.vae = Autoencoder.from_pretrained(name, **_load_kwargs)
                except Exception:
                    from diffusers import StableDiffusionPipeline
                    pipe = StableDiffusionPipeline.from_pretrained(name, **_load_kwargs)
                    self.vae = pipe.vae
                    del pipe

        self.vae = self.vae.eval().requires_grad_(False)
        self.half_precision = half_precision

        if compile:
            self.vae = torch.compile(self.vae, mode=compile_mode)

        if autoencoder == "tiny":
            self._encode = lambda x: self.vae.encode(x).latents
        elif stochastic_encode:
            self._encode = lambda x: self.vae.encode(x).latent_dist.sample()
        else:
            self._encode = lambda x: self.vae.encode(x).latent_dist.mean

    def forward(self, x, *args, **kwargs):
        if self.half_precision:
            return self._encode(x.half()).float()
        return self._encode(x)

    def inv(self, z, *args, **kwargs):
        if self.half_precision:
            return self.vae.decode(z.half()).sample.float()
        return self.vae.decode(z).sample
    
    def __repr__(self):
        main_str = self._get_name() + "("
        main_str += f"name : {self.vae.__class__.__name__}"
        main_str += ")"
        return main_str


@registry_maps.register("flatten")
class FlattenMap(LatentMap):
    """Flattens data dimensions while preserving leading batch dim(s).

    Expects input of shape (batch, *data_shape).
    forward: (batch, d1, d2, ...) -> (batch, d1*d2*...)
    inv:     (batch, flat_D)       -> (batch, d1, d2, ...)

    data_dim controls which dim to start flattening from (default 1 = after batch).
    """

    def __init__(self, data_dim=1):
        super().__init__() 
        if data_dim < 1:
            raise RuntimeError(
                f"data_dim must be >= 1 to preserve batch dim, got {data_dim}"
            )
        self.data_dim = data_dim
        self.shp_data = None  # set by forward, used by inv

    def forward(self, x, *args, **kwargs):
        # Remember data shape for inv; flatten everything from data_dim onward
        self.shp_data = x.shape[self.data_dim:]
        return torch.flatten(x, start_dim=self.data_dim)

    def inv(self, z, *args, **kwargs):
        # Restore flattened dims: z has shape (*leading, flat_D) -> (*leading, *data_shape)
        return z.view(*z.shape[:self.data_dim], *self.shp_data)
    

@registry_maps.register("function")
class FunctionMap(LatentMap):
    """Nonlinear latent map defined by a user-supplied forward/inverse pair."""

    def __init__(self, fwd, inv):
        super().__init__()

        self.fwd_fn = fwd
        self.inv_fn = inv

    def forward(self, x, *args, **kwargs):
        return self.fwd_fn(x, *args, **kwargs)

    def inv(self, z, *args, **kwargs):
        return self.inv_fn(z, *args, **kwargs)

    def __repr__(self):
        fwd_name = getattr(self.fwd_fn, "__name__", repr(self.fwd_fn))
        inv_name = getattr(self.inv_fn, "__name__", repr(self.inv_fn))
        return f"{self._get_name()}(fwd={fwd_name}, inv={inv_name})"


@registry_maps.register("interpolation")
class InterpolationMap(LinearLatentMap):
    """Spatially resamples (B, C, h, w) -> (B, C, H, W) via F.interpolate."""

    def __init__(self, shape_out, shape_in=None, mode='bilinear',
                 align_corners=False, antialias=False):
        if not (isinstance(shape_out, (tuple, list)) and len(shape_out) == 2):
            raise ValueError(f"shape_out must be a 2-tuple (H, W), got {shape_out!r}")
        super().__init__(dim_in=None)
        self.shape_out = tuple(shape_out)
        self._shape_in = tuple(shape_in) if shape_in is not None else None
        self.mode = mode
        self.align_corners = align_corners
        self.antialias = antialias

    @property
    def _align_corners(self):
        return None if self.mode in ('nearest', 'area') else self.align_corners

    @property
    def projection_ratio(self):
        if self._shape_in is None:
            return None
        H, W = self.shape_out
        h, w = self._shape_in
        return (H * W) / (h * w)

    def forward(self, x, *args, **kwargs):
        import torch.nn.functional as F
        if self._shape_in is None:
            self._shape_in = x.shape[-2:]
        return F.interpolate(x, size=self.shape_out, mode=self.mode,
                             align_corners=self._align_corners,
                             antialias=self.antialias)

    def _inv(self, z, *args, **kwargs):
        import torch.nn.functional as F
        if self._shape_in is None:
            raise RuntimeError(
                "inv called before forward — source shape (h, w) is unknown; "
                "pass shape_in at construction or call forward first"
            )
        return F.interpolate(z, size=self._shape_in, mode=self.mode,
                             align_corners=self._align_corners,
                             antialias=self.antialias)

    def extra_repr(self):
        return f"shape_in={self._shape_in}, shape_out={self.shape_out}, mode={self.mode!r}"


#----------------------------------------------------------------------------
# Builder functions for the pullback operation
# Return a pullback function, taking input (latent_inv, x_latent, dx_latent, t)
# Not all functions require all parameters, unused parameters are marked with
# an underscore, e.g.__x_latent, __t

@registry_pullback.register("linear")
def build_pullback_linear(kwargs):
    return PullbackLinear(**kwargs)

@registry_pullback.register("numdiff")
def build_pullback_numdiff(kwargs):
    return PullbackNumericalDifferentiation(**kwargs)
    
@registry_pullback.register("jvp")
def build_pullback_jvp(kwargs):
    return PullbackJVP(**kwargs)

#----------------------------------------------------------------------------
# Builder functions for noise and noise_dot 

@registry_noise.register("edm")
def build_noise_edm(*args):
    def noise(t) : return t
    def noise_dot(t) : return 1
    noise.args = "edm"

    return noise, noise_dot

#----------------------------------------------------------------------------
# Builder for ScoreGatedDiracMixture

def create_sgdm(type_gate, nu, means=None, noise_onset=float('inf'),
                 noise="edm", channeled=False, mean_scale=None, attention_kwargs={},
                 gate_n=3):

    noise_gate = NoiseGate(type_gate=type_gate, nu=nu, noise_onset=noise_onset, n=gate_n)
    noise_fn, _ = registry_noise["edm"](noise)
    return ScoreGatedDiracMixture(
        means, noise_gate, noise_fn,
        channeled=channeled,
        mean_scale=mean_scale,
        attention_kwargs=attention_kwargs,
    )


#----------------------------------------------------------------------------
# Builder for ScorePartitionGuided

def _build_partition_basis_map(basis, d, basis_kwargs=None, device=None):
    """Dispatch to ``registry_map_makers`` and pick the final LinearLatentMap.

    The partition basis must be *square* (encodes flat (B, d) → (B, d)), so we
    call the existing makers with ``dim_in = dim_out = d`` (and for "frequency"
    we use "lowpass" with the full per-channel dim, which yields the square
    unitary DCT).

    The makers return ``[FlattenMap, MatrixLatentMap]``; ``OrthogonalPartition``
    already operates on flat tensors, so we drop ``FlattenMap`` and keep the
    final linear map.
    """
    kwargs = dict(basis_kwargs or {})
    if basis == "ambient":
        maps = registry_map_makers["ambient"](device=device)
    elif basis == "orthonormal":
        maps = registry_map_makers["orthonormal"](
            dim_in=d, dim_out=d, device=device, **kwargs)
    elif basis == "frequency":
        shape = kwargs.pop("shape", None)
        if shape is None:
            raise ValueError("basis='frequency' requires basis_kwargs={'shape': (C, H, W)}")
        C, H, W = shape
        if C * H * W != d:
            raise ValueError(f"shape {shape} has prod={C*H*W}, expected d={d}")
        maps = registry_map_makers["lowpass"](
            shape=shape, dim_out=H * W, device=device, **kwargs)
    else:
        raise ValueError(f"unknown partition basis {basis!r}")

    basis_map = maps[-1]
    if not isinstance(basis_map, LinearLatentMap):
        raise TypeError(
            f"basis={basis!r} produced a non-linear final map ({type(basis_map).__name__}); "
            "OrthogonalPartition requires a LinearLatentMap.")
    return basis_map


def create_spg(type_gate, nu, d, mu=None, noise_onset=float('inf'),
               noise="edm", mean_scale=None, gate_n=3, k_min=0,
               basis="ambient", basis_kwargs=None,
               basis_map=None, scheduler=None, device=None):
    """Build a ScorePartitionGuided with a uniform-rank partition.

    ``d``: flat dimension of the ambient space the partition acts on.
    ``basis``: name dispatched through ``registry_map_makers``
        — ``"ambient"``, ``"orthonormal"``, or ``"frequency"``
        (a square per-channel 2D DCT, requires ``basis_kwargs={"shape": (C,H,W)}``).
    ``basis_kwargs``: extra kwargs forwarded to the map maker (e.g. ``seed=0``,
        ``shape=(C, H, W)``).
    ``basis_map``: pre-built LinearLatentMap; overrides ``basis``/``basis_kwargs``.
    ``scheduler``: a PartitionScheduler; defaults to ``UniformRankScheduler``.
    """
    noise_gate = NoiseGate(type_gate=type_gate, nu=nu, noise_onset=noise_onset, n=gate_n)
    noise_fn, _ = registry_noise["edm"](noise)

    if basis_map is None:
        basis_map = _build_partition_basis_map(basis, d, basis_kwargs, device=device)
    if scheduler is None:
        scheduler = UniformRankScheduler(noise_gate, d=d, k_min=k_min)
    partition = OrthogonalPartition(basis_map, scheduler)
    return ScorePartitionGuided(mu, partition, noise_gate, noise_fn, mean_scale=mean_scale)

def make_projection_matrix(dim_in, dim_out, n_features=1, orthonormal=True, seed=0, device=None):
    """Create a projection matrix and its inverse.

    Returns (mat, mat_inv) where mat projects from dim_in to dim_out.
    For orthonormal, mat_inv = Q (transpose of mat), so A^+ A = I on the subspace.
    For gaussian, mat_inv = pinv(mat).
    """
    n_features = int(n_features)
    dim_out = int(dim_out)
    dim_in = int(dim_in)
    g = torch.Generator().manual_seed(seed)
    if orthonormal:
        if n_features > 1:
            raw = torch.randn((n_features, dim_in, dim_out), generator=g)
            Q, _ = torch.linalg.qr(raw)
            mat, mat_inv = Q.transpose(-2, -1), Q
        else:
            raw = torch.randn((dim_in, dim_out), generator=g)
            Q, _ = torch.linalg.qr(raw)
            mat, mat_inv = Q.T, Q
    else:
        if n_features > 1:
            mat = torch.randn((n_features, dim_out, dim_in), generator=g)
        else:
            mat = torch.randn((dim_out, dim_in), generator=g)
        mat_inv = torch.linalg.pinv(mat)
    if device is not None:
        mat = mat.to(device)
        mat_inv = mat_inv.to(device)
    return mat, mat_inv


#----------------------------------------------------------------------------
# Registry of linear-projection map makers.
#
# Each maker has signature: fn(device, **projection_kwargs) -> list[LatentMap]
# and owns the full map sequence for its projection (including FlattenMap if needed).
# Randomness is a per-projection concern: makers that need a seed take one via kwargs.

registry_map_makers = Registry()


@registry_map_makers.register("ambient")
def _make_ambient(device=None):
    return [AmbientLatentMap()]


@registry_map_makers.register("orthonormal")
def _make_orthonormal(dim_in, dim_out, n_features=1, seed=0, device=None):
    mat, mat_inv = make_projection_matrix(
        dim_in, round(dim_out), n_features=n_features,
        orthonormal=True, seed=seed, device=device)
    return [FlattenMap(data_dim=1), MatrixLatentMap(mat, mat_inv=mat_inv, device=device)]


@registry_map_makers.register("gaussian")
def _make_gaussian(dim_in, dim_out, n_features=1, seed=0, device=None):
    mat, mat_inv = make_projection_matrix(
        dim_in, round(dim_out), n_features=n_features,
        orthonormal=False, seed=seed, device=device)
    return [FlattenMap(data_dim=1), MatrixLatentMap(mat, mat_inv=mat_inv, device=device)]


@registry_map_makers.register("coordinate")
def _make_coordinate(dim_in=None, dim_out=None, indices=None, seed=0, device=None):
    if indices is None:
        g = torch.Generator().manual_seed(seed)
        indices = torch.randperm(dim_in, generator=g)[:round(dim_out)].tolist()
    return [FlattenMap(data_dim=1), CoordinateSelectMap(indices)]


def _dct2_matrix(N):
    """Orthonormal DCT-II matrix of shape (N, N): rows are basis functions, row 0 = DC."""
    n = torch.arange(N, dtype=torch.float64)
    k = n.unsqueeze(1)
    M = torch.cos(torch.pi * (2 * n + 1) * k / (2 * N))
    alpha = torch.full((N,), (2.0 / N) ** 0.5, dtype=torch.float64)
    alpha[0] = (1.0 / N) ** 0.5
    return (alpha.unsqueeze(1) * M).to(torch.float32)


@registry_map_makers.register("lowpass")
def _make_lowpass(shape, dim_out, device=None):
    """Per-channel 2D DCT-II lowpass.

    Applies a 2D DCT independently on each spatial channel of the input
    (laid out as ``shape = (C, H, W)`` before FlattenMap) and keeps the
    ``dim_out`` lowest-frequency bins per channel, in zigzag order (by
    ``kh + kw``, tiebreak by ``kh``). Output dim = ``C * dim_out``.
    """
    C, H, W = shape
    dim_out = round(dim_out)
    D_2d = torch.kron(_dct2_matrix(H), _dct2_matrix(W))  # (H*W, H*W), row = kh*W + kw
    order = sorted(range(H * W), key=lambda i: (i // W + i % W, i // W))
    keep = torch.tensor(order[:dim_out], dtype=torch.long)
    D_trunc = D_2d[keep]  # (dim_out, H*W)
    mat = torch.kron(torch.eye(C), D_trunc)  # (C*dim_out, C*H*W)
    return [FlattenMap(data_dim=1), MatrixLatentMap(mat, mat_inv=mat.T, device=device)]


@registry_map_makers.register("interpolation")
def _make_interpolation(shape_out, shape_in=None, mode='bilinear',
                        align_corners=False, antialias=False, device=None):
    return [InterpolationMap(shape_out, shape_in=shape_in, mode=mode,
                             align_corners=align_corners, antialias=antialias)]


def create_linear_maps(mat=None, mat_inv=None, projection=None,
                       projection_kwargs=None, device=None):
    """Build a ready-to-use list of maps for a linear PPG.

    Pass either a pre-built ``mat`` (with optional ``mat_inv``), or a ``projection``
    name that dispatches through ``registry_map_makers`` with ``projection_kwargs``.
    Any randomness (seeds) lives inside ``projection_kwargs``.
    """
    if mat is not None:
        return [FlattenMap(data_dim=1), MatrixLatentMap(mat, mat_inv=mat_inv, device=device)]
    if projection is None:
        projection = "ambient"
    kwargs = projection_kwargs or {}
    return registry_map_makers[projection](device=device, **kwargs)


def create_ppg_linear(vf_inner, mat=None, mat_inv=None, projection=None,
                      projection_kwargs=None, scale=1.0, device=None):
    """Build a PushPullVF with a linear projection.

    See ``create_linear_maps`` for how ``mat``/``projection``/``projection_kwargs``
    are interpreted.
    """
    maps = create_linear_maps(
        mat=mat, mat_inv=mat_inv, projection=projection,
        projection_kwargs=projection_kwargs, device=device)
    pullbacks = [PullbackLinear()] * len(maps)
    ppg = PushPullVF(vf_inner, maps, pullbacks, scale)
    if device is not None:
        ppg = ppg.to(device)
    return ppg


def create_ppg_nonlinear(vf_inner, fwd, inv, pullback="jvp",
                         pullback_kwargs=None, scale=1.0, device=None):
    """Build a PushPullVF from a nonlinear (fwd, inv) pair."""
    maps = [FunctionMap(fwd, inv)]
    pb_kwargs = pullback_kwargs or {}
    pullbacks = [registry_pullback[pullback](pb_kwargs)]
    ppg = PushPullVF(vf_inner, maps, pullbacks, scale)
    if device is not None:
        ppg = ppg.to(device)
    return ppg


def create_ppg_composed(vf_inner, maps, pullbacks, scale=1.0, device=None):
    """Build a PushPullVF from explicit lists of maps and pullbacks.

    Maps are applied in order: maps[0] is applied to x first, maps[-1] last
    (closest to vf_inner).  Use this to compose multiple map configs into a
    single push-pull vector field.
    """
    ppg = PushPullVF(vf_inner, maps, pullbacks, scale)
    if device is not None:
        ppg = ppg.to(device)
    return ppg


