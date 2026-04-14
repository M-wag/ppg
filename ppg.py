import torch
from typing import Optional, Tuple, Any
from einops import rearrange
from functools import partial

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
        _, dx = torch.autograd.functional.jvp(partial(latent_inv, noise=noise), z, dz, strict=False)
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
    def __init__(self, autoencoder, name):
        super().__init__()
        from diffusers import AutoencoderKL, AsymmetricAutoencoderKL, AutoencoderTiny
        raise NotImplementedError(f"Function has not been tested and should not be used")
        Autoencoder = {
            "kl": AutoencoderKL,
            "asymmetric": AsymmetricAutoencoderKL,
            "tiny": AutoencoderTiny,
        }[autoencoder]

        try:
            self.vae = Autoencoder.from_pretrained(name, subfolder="vae", use_safetensors=True)
        except Exception:
            try:
                self.vae = Autoencoder.from_pretrained(name, use_safetensors=True)
            except Exception:
                self.vae = Autoencoder.from_pretrained(name)
        
        self.vae = self.vae.eval().requires_grad_(False)
    
    def forward(self, x, *args, **kwargs):
        return self.vae.encode(x).latent_dist.sample()
    
    def inv(self, z, *args, **kwargs):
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

# Functions which match a specific set of arguments to a type of object
#----------------------------------------------------------------------------

# Specification for latents
# <LatentAmbient>   := "ambient"
# <LatentLinear>    := {seed : _, dim_in: _, dim_out: _, n_features: _}
# <LatentUNetAttn>  := {net : _, attribute: "attention", index : _}
# <LatentUNetSkip>  := {net : _, attribute: "skip", index : _}
# <LatentHF>        := {"autoencoder" : _, "id": _}

def match_args_to_map(args):

    if args == "ambient":
        return "ambient"
    if args == "flatten":
        return "flatten"
    if isinstance(args, dict):
        keys = set(args)
        if {"seed", "dim_in", "dim_out", "n_features"}.issubset(keys):
            return "linear_ch"
        if {"seed", "dim_in", "dim_out"}.issubset(keys):
            return "linear"
        if {"net", "attribute", "index"}.issubset(keys) and args["attribute"] == "attention":
            return "unet-attn"
        if {"net", "attribute", "index"}.issubset(keys) and args["attribute"] == "skip":
            return "unet-skip"
        if {"autoencoder", "name"}.issubset(keys):
            return "hf"
    raise ValueError(f"Unrecognized map/map_inv args: {set(args) if isinstance(args, dict) else args!r}")

# Specification for vectorfield
# <VectorField>         := {features_template: _,  noise_gate: _, args_noise: _}
# <GuidanceVectorField> := {latent: _, vectorfield:_, noise: _}

def match_args_to_vectorfield(args):
    if not isinstance(args, dict):
        raise ValueError("args vectorfield should be dict, got type {type(args)!r}")

    required_args_gvf = set(["latent", "vectorfield", "noise"])
    required_args_vf = set(["features_template", "noise_gate", "args_noise"])

    keys = set(args)
    if required_args_gvf.issubset(keys):
        return "gvf"
    elif required_args_vf.issubset(keys):
        return "vf"
    raise ValueError(f"Unrecognized vectorfield args: {set(args)!r}")
        
# Specification for pullback
# <PullbacLinear>   := None
# <PullbackJVP>     := "jvp"
# <PullbackNumdiff> := {"step_size_slope" : _, "step_size_slope" : _}

def match_args_to_pullback(args):
    if args is None:
        return "linear"
    if args == "jvp":
        return "jvp"
    if isinstance(args, dict) and {"step_size_slope", "step_size_intercept"}.issubset(args):
        return "numdiff"
    raise ValueError(f"Unrecognized pullback args: {args!r}")

# Only accept EDM noise schedule
def match_args_to_noise(args):
    if args != "edm":
        raise ValueError

    return "edm"

#----------------------------------------------------------------------------
# Determnine if a type or args of latent is linear

def args_is_linear(args):
    return type_is_linear(match_args_to_map(args))

def type_is_linear(type_):
    return type_ in ["ambient", "linear", "linear_ch", "flatten"]
    
#----------------------------------------------------------------------------
# Builder for ScoreGatedDiracMixture

def create_sgdm(type_gate, nu, means=None, noise_onset=float('inf'),
                 noise="edm", channeled=False, mean_scale=None, attention_kwargs={},
                 gate_n=3):

    noise_gate = NoiseGate(type_gate=type_gate, nu=nu, noise_onset=noise_onset, n=gate_n)
    noise_fn, _ = registry_noise[match_args_to_noise(noise)](noise)
    return ScoreGatedDiracMixture(
        means, noise_gate, noise_fn,
        channeled=channeled,
        mean_scale=mean_scale,
        attention_kwargs=attention_kwargs,
    )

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


def create_ppg_linear(vf_inner, dim_in=None, dim_out=None, seed=0, n_features=1,
                      projection="orthonormal", scale=1.0, device=None,
                      mat=None, mat_inv=None, indices=None,
                      mean_scale=None):
    """Build a PushPullVF with an optional linear projection.

    When ``dim_in`` and ``dim_out`` are given, the projection type is set by ``projection``:
      - ``"orthonormal"`` / ``"gaussian"`` — use ``mat``/``mat_inv`` if supplied, otherwise
        create a random linear map via ``make_projection_matrix``.
      - ``"coordinate"``                   — random coordinate subset; use ``indices`` if
        supplied, otherwise sample ``dim_out`` indices from ``dim_in``.

    When neither ``dim_in``/``dim_out`` nor ``indices``/``mat`` are given, an ambient
    (identity) map is used.
    """
    maps = []

    if dim_out is not None and dim_in is not None:
        dim_out = round(dim_out)
        maps.append(FlattenMap(data_dim=1))
        if projection == "coordinate":
            if indices is None:
                g = torch.Generator().manual_seed(seed)
                indices = torch.randperm(dim_in, generator=g)[:dim_out].tolist()
            maps.append(CoordinateSelectMap(indices))
        else:
            if mat is None:
                orthonormal = (projection == "orthonormal")
                mat, mat_inv = make_projection_matrix(
                    dim_in, dim_out, n_features=n_features,
                    orthonormal=orthonormal, seed=seed, device=device)
            maps.append(MatrixLatentMap(mat, mat_inv=mat_inv, device=device))
    elif indices is not None:
        maps.append(FlattenMap(data_dim=1))
        maps.append(CoordinateSelectMap(indices))
    elif mat is not None:
        maps.append(FlattenMap(data_dim=1))
        maps.append(MatrixLatentMap(mat, mat_inv=mat_inv, device=device))
    else:
        maps.append(AmbientLatentMap())

    pullbacks = [PullbackLinear()] * len(maps)
    ppg = PushPullVF(vf_inner, maps, pullbacks, scale)
    if device is not None:
        ppg = ppg.to(device)
    return ppg

#----------------------------------------------------------------------------
# Builder for Push Pull Vectorfield

class BuilderPushPullVF:
    def __init__(self, args):
        raise NotImplementedError(f"Function has not been tested and should not be used")
        self.set_args(args)

    def set_args(self, args):
        # convert to EasyDict
        self.args = EasyDictNested(args)

        # insert non-serializable referenced variables
        if hasattr(self.args, "references"):
            self.replace_placeholders(self.args.references)

        # ensure maps, maps_invs and pullbacks are list of EasyDicts
        for key in ("maps", "maps_invs", "pullbacks"):
            if key in self.args:
                if isinstance(self.args[key], list):
                    self.args[key] = [EasyDictNested(d) for d in self.args[key]]
                else:
                    self.args[key] = [self.args[key]]
    
    def replace_placeholders(self, references):
        for key, val in self.args.items():
            if key == "references":
                pass
            self.args[key] = replace_placeholders(val, references, placeholder_prefix="__REF__")

    def set_examples(self, examples):
        self.args.vector_field.means = examples

    def build(self, *, device=None):
        maps, pullbacks = self.build_maps_and_pullbacks()
        if device: maps = [map_.to(device) for map_ in maps]
        vector_field = self.build_vf(maps)
        scale = self.args.scale if hasattr(self.args, "scale") else 1.0
        ppvf = PushPullVF(vector_field, maps, pullbacks, scale)
        return ppvf

    def build_maps_and_pullbacks(self):
        maps = torch.nn.ModuleList([])
        pullbacks = []

        # Merge batch and compoennt dimension
        examples = self.args.vector_field.means
        B, N, *shp_data = examples.shape
        examples_encoded = examples.reshape(B*N, *shp_data)

        for i, args_map in enumerate(self.args.maps):
            # Handle possible none values in args.maps_invs or args.pullbacks
            args_map_inv = self.args.maps_inv[i] if hasattr(self.args, "maps_inv") else None
            args_pullback = self.args.pullbacks[i] if hasattr(self.args, "pullbacks") else None
            # Infer type of map function from args 
            type_map = match_args_to_map(args_map)
            type_map_inv = match_args_to_pullback(args_map_inv) if args_map_inv else type_map  # Copy type from type_map if no args for inverse passed

            # Infer type of pullack from args
            type_pullback = match_args_to_pullback(args_pullback)
            if type_is_linear(type_map) and (args_pullback) is not None:
                raise ValueError(f"Evaluator args can only be passed when type_map_inv is nonlinear, \n" 
                                 f"got type map : {type_map_inv} and args_pullback : {args_pullback} ")
            if not type_is_linear(type_map) and (args_pullback) is None:
                raise ValueError(f"Evaluator args must passed when type_map_inv is nonlinear, \n" 
                                 f"got type map : {type_map_inv} and args_pullback : {args_pullback} ")

            # Build maps from from registry
            map_ = registry_maps[type_map](**args_map) if isinstance(args_map, dict) else registry_maps[type_map]()
            # Build pullback from registry
            pullback = registry_pullback[type_pullback](args_pullback)
            # append to list 
            maps.append(map_)
            pullbacks.append(pullback)
            
        return maps, pullbacks
        
    def build_vf(self, maps):
        # Pick vectorfield
        VF = ScoreGatedDiracMixture
        # Construct noise gate and obtain noise function
        noise_gate = NoiseGate(**self.args.vector_field.noise_gate)
        noise, _ = registry_noise[match_args_to_noise(self.args.vector_field.noise)](self.args.vector_field.noise) 
        # Encode examples
        examples = self.args.vector_field.means
        examples_encoded = self.encode_examples(examples, maps)
        # Determine whether channeled map is contained
        num_channeled_maps = 0
        for map_ in maps:
            num_channeled_maps = map_.is_channeled
        if num_channeled_maps > 1 : 
            raise ValueError(f"Can only have one channeled map, but received {num_channeled_maps}")
        has_channeled_maps = True if num_channeled_maps > 0 else False

        vf_kwargs = {}
        if hasattr(self.args.vector_field, "kwargs"):
            vf_kwargs = self.args.vector_field.kwargs

        return VF(examples_encoded, noise_gate, noise, channeled=has_channeled_maps, **vf_kwargs)

    def encode_examples(self, examples, maps):
        # Flatten batch and examples rank
        B, N, *shp_data = examples.shape
        examples_merged = examples.reshape(B*N, *shp_data)
        # Map examples to inner space
        examples_encoded_merged = examples_merged
        for map_ in maps:
            examples_encoded_merged = map_(examples_encoded_merged, t=torch.tensor(1e-10))
        # Reshape back to original 
        examples_encoded = examples_encoded_merged.reshape(B, N, *examples_encoded_merged.shape[1:])

        return examples_encoded

