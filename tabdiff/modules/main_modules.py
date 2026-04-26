# # from typing import Callable, Union

# # from tabdiff.modules.transformer import Reconstructor, Tokenizer, Transformer
# # import torch
# # import torch.nn as nn
# # import torch.optim

# # ModuleType = Union[str, Callable[..., nn.Module]]

# # class SiLU(nn.Module):
# #     def forward(self, x):
# #         return x * torch.sigmoid(x)

# # class PositionalEmbedding(torch.nn.Module):
# #     def __init__(self, num_channels, max_positions=10000, endpoint=False):
# #         super().__init__()
# #         self.num_channels = num_channels
# #         self.max_positions = max_positions
# #         self.endpoint = endpoint

# #     def forward(self, x):
# #         freqs = torch.arange(start=0, end=self.num_channels//2, dtype=torch.float32, device=x.device)
# #         freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
# #         freqs = (1 / self.max_positions) ** freqs
# #         x = x.ger(freqs.to(x.dtype))
# #         x = torch.cat([x.cos(), x.sin()], dim=1)
# #         return x


# # class MLPDiffusion(nn.Module):
# #     def __init__(self, d_in, dim_t = 512, use_mlp=True):
# #         super().__init__()
# #         self.dim_t = dim_t

# #         self.proj = nn.Linear(d_in, dim_t)

# #         self.mlp = nn.Sequential(
# #             nn.Linear(dim_t, dim_t * 2),
# #             nn.SiLU(),
# #             nn.Linear(dim_t * 2, dim_t * 2),
# #             nn.SiLU(),
# #             nn.Linear(dim_t * 2, dim_t),
# #             nn.SiLU(),
# #             nn.Linear(dim_t, d_in),
# #         ) if use_mlp else nn.Linear(dim_t, d_in)

# #         self.map_noise = PositionalEmbedding(num_channels=dim_t)
# #         self.time_embed = nn.Sequential(
# #             nn.Linear(dim_t, dim_t),
# #             nn.SiLU(),
# #             nn.Linear(dim_t, dim_t)
# #         )
        
# #         self.use_mlp = use_mlp
    
# #     def forward(self, x, timesteps):
# #         emb = self.map_noise(timesteps)
# #         emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape) # swap sin/cos
# #         emb = self.time_embed(emb)
    
# #         x = self.proj(x) + emb
# #         return self.mlp(x)
    
# # class UniModMLP(nn.Module):
# #     """
# #         Input:
# #             x_num: [bs, d_numerical]
# #             x_cat: [bs, len(categories)]
# #         Output:
# #             x_num_pred: [bs, d_numerical], the predicted mean for numerical data
# #             x_cat_pred: [bs, sum(categories)], the predicted UNORMALIZED logits for categorical data
# #     """
# #     def __init__(
# #             self, d_numerical, categories, num_layers, d_token,
# #             n_head = 1, factor = 4, bias = True, dim_t=512, use_mlp=True, **kwargs
# #         ):
# #         super().__init__()
# #         self.d_numerical = d_numerical
# #         self.categories = categories

# #         self.tokenizer = Tokenizer(d_numerical, categories, d_token, bias = bias)
# #         self.encoder = Transformer(num_layers, d_token, n_head, d_token, factor)
# #         d_in = d_token * (d_numerical + len(categories))
# #         self.mlp = MLPDiffusion(d_in, dim_t=dim_t, use_mlp=use_mlp)
# #         self.decoder = Transformer(num_layers, d_token, n_head, d_token, factor)
# #         self.detokenizer = Reconstructor(d_numerical, categories, d_token)
        
# #         self.model = nn.ModuleList([self.tokenizer, self.encoder, self.mlp, self.decoder, self.detokenizer])

# #     def forward(self, x_num, x_cat, timesteps):
# #         e = self.tokenizer(x_num, x_cat)
# #         decoder_input = e[:, 1:, :]        # ignore the first CLS token. 
# #         y = self.encoder(decoder_input)
# #         pred_y = self.mlp(y.reshape(y.shape[0], -1), timesteps)
# #         pred_e = self.decoder(pred_y.reshape(*y.shape))
# #         x_num_pred, x_cat_pred = self.detokenizer(pred_e)
# #         x_cat_pred = torch.cat(x_cat_pred, dim=-1) if len(x_cat_pred)>0 else torch.zeros_like(x_cat).to(x_num_pred.dtype)

# #         return x_num_pred, x_cat_pred


# # class Precond(nn.Module):
# #     def __init__(self,
# #         denoise_fn,
# #         sigma_data = 0.5,              # Expected standard deviation of the training data.
# #         net_conditioning = "sigma",
# #     ):
# #         super().__init__()
# #         self.sigma_data = sigma_data
# #         self.net_conditioning = net_conditioning
# #         self.denoise_fn_F = denoise_fn

# #     def forward(self, x_num, x_cat, t, sigma):

# #         x_num = x_num.to(torch.float32)

# #         sigma = sigma.to(torch.float32)
# #         assert sigma.ndim == 2
# #         if sigma.dim() > 1: # if learnable column-wise noise schedule, sigma conditioning is set to the defaults schedule of rho=7
# #             sigma_cond = (0.002 ** (1/7) + t * (80 ** (1/7) - 0.002 ** (1/7))).pow(7)
# #         else:
# #             sigma_cond = sigma 
# #         dtype = torch.float32

# #         c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
# #         c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
# #         c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
# #         c_noise = sigma_cond.log() / 4

# #         x_in = c_in * x_num
# #         if self.net_conditioning == "sigma":
# #             F_x, x_cat_pred = self.denoise_fn_F(x_in, x_cat, c_noise.flatten())
# #         elif self.net_conditioning == "t":
# #             F_x, x_cat_pred = self.denoise_fn_F(x_in, x_cat, t)

# #         assert F_x.dtype == dtype
# #         D_x = c_skip * x_num + c_out * F_x.to(torch.float32)
        
# #         return D_x, x_cat_pred
    

# # class Model(nn.Module):
# #     def __init__(
# #             self, denoise_fn,
# #             sigma_data=0.5, 
# #             precond=False, 
# #             net_conditioning="sigma",
# #             **kwargs
# #         ):
# #         super().__init__()
# #         self.precond = precond
# #         if precond:
# #             self.denoise_fn_D = Precond(
# #                 denoise_fn,
# #                 sigma_data=sigma_data,
# #                 net_conditioning=net_conditioning
# #             )
# #         else:
# #             self.denoise_fn_D = denoise_fn

# #     def forward(self, x_num, x_cat, t, sigma=None):
# #         if self.precond:
# #             return self.denoise_fn_D(x_num, x_cat, t, sigma)
# #         else:
# #             return self.denoise_fn_D(x_num, x_cat, t)



# """
# tabdiff/modules/main_modules.py

# Modified for Phase 1 of TabDiff++ - adds class conditioning to UniModMLP and
# Model, wired through the MLP's time-conditioning path. All new behaviour is
# gated behind `use_class_conditioning`; with that flag False the forward pass
# is bit-identical to the original TabDiff paper.

# Changes vs. original:
#   * MLPDiffusion: new optional `n_classes` arg, adds nn.Embedding(n_classes,
#     dim_t) and adds its output into `emb` before it's projected. Mirrors
#     FinDiff's proven pattern (MLPSynthesizer.forward).
#   * UniModMLP: accepts `y` in forward() and threads it through. If
#     `use_class_conditioning` is False, y is simply ignored.
#   * Precond.forward and Model.forward accept and forward `y`.
#   * All old call sites that don't pass `y` keep working because y defaults
#     to None everywhere.
# """

# from typing import Callable, Union

# from tabdiff.modules.transformer import Reconstructor, Tokenizer, Transformer
# import torch
# import torch.nn as nn
# import torch.optim

# ModuleType = Union[str, Callable[..., nn.Module]]


# class SiLU(nn.Module):
#     def forward(self, x):
#         return x * torch.sigmoid(x)


# class PositionalEmbedding(torch.nn.Module):
#     """
#     Sinusoidal positional embedding for the continuous time variable t in
#     [0, 1]. Unchanged from the original TabDiff implementation - kept here
#     verbatim because Phase 1 only modifies MLPDiffusion and UniModMLP.
#     """
#     def __init__(self, num_channels, max_positions=10000, endpoint=False):
#         super().__init__()
#         self.num_channels = num_channels
#         self.max_positions = max_positions
#         self.endpoint = endpoint

#     def forward(self, x):
#         freqs = torch.arange(start=0, end=self.num_channels // 2, dtype=torch.float32, device=x.device)
#         freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
#         freqs = (1 / self.max_positions) ** freqs
#         x = x.ger(freqs.to(x.dtype))
#         x = torch.cat([x.cos(), x.sin()], dim=1)
#         return x


# class MLPDiffusion(nn.Module):
#     """
#     MLP denoising body with time conditioning, now with OPTIONAL class
#     conditioning.

#     The class conditioning follows FinDiff's pattern exactly:
#         emb = time_embed(pos_embed(t))              # [B, dim_t]
#         if y is provided and n_classes is set:
#             emb = emb + label_emb(y)                 # [B, dim_t] + [B, dim_t]
#         x = proj(x) + emb
#         return mlp(x)

#     If n_classes is None, no label embedding is created and the module is
#     bit-identical to the original TabDiff MLPDiffusion.
#     """
#     def __init__(self, d_in, dim_t=512, use_mlp=True, n_classes=None):
#         super().__init__()
#         self.dim_t = dim_t
#         self.n_classes = n_classes

#         self.proj = nn.Linear(d_in, dim_t)

#         self.mlp = nn.Sequential(
#             nn.Linear(dim_t, dim_t * 2),
#             nn.SiLU(),
#             nn.Linear(dim_t * 2, dim_t * 2),
#             nn.SiLU(),
#             nn.Linear(dim_t * 2, dim_t),
#             nn.SiLU(),
#             nn.Linear(dim_t, d_in),
#         ) if use_mlp else nn.Linear(dim_t, d_in)

#         self.map_noise = PositionalEmbedding(num_channels=dim_t)
#         self.time_embed = nn.Sequential(
#             nn.Linear(dim_t, dim_t),
#             nn.SiLU(),
#             nn.Linear(dim_t, dim_t)
#         )

#         # ---- NEW in Phase 1: optional class embedding --------------------
#         # Created only if n_classes is supplied. We use a small initialisation
#         # scale (0.02) matching the defaults nn.Embedding uses; over-large
#         # label embeddings at init can drown out the time signal and slow
#         # convergence early on.
#         if n_classes is not None:
#             self.label_emb = nn.Embedding(n_classes, dim_t)
#             nn.init.normal_(self.label_emb.weight, mean=0.0, std=0.02)
#         else:
#             self.label_emb = None

#         self.use_mlp = use_mlp

#     def forward(self, x, timesteps, y=None):
#         """
#         x         : (B, d_in)   flattened column-token tensor
#         timesteps : (B,)        continuous time in [0, 1] (or EDM c_noise scale)
#         y         : (B,) Long   optional class labels
#         """
#         # Time embedding, exactly as in original TabDiff.
#         emb = self.map_noise(timesteps)
#         # swap sin/cos (TabDiff's original quirk - preserved for parity)
#         emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)
#         emb = self.time_embed(emb)

#         # ---- NEW: class conditioning (only when both label_emb exists AND y is passed).
#         # Either side being absent means we're in unconditional mode this step;
#         # this is important because we want the same module to support both
#         # the main model (with y) and the y_only guidance model (no y).
#         if self.label_emb is not None and y is not None:
#             emb = emb + self.label_emb(y)

#         x = self.proj(x) + emb
#         return self.mlp(x)


# class UniModMLP(nn.Module):
#     """
#     Input:
#         x_num: [bs, d_numerical]
#         x_cat: [bs, len(categories)]   one-hot-encoded (soft or hard)
#         y:     [bs] Long               optional class label (Phase 1 addition)
#     Output:
#         x_num_pred: [bs, d_numerical]
#         x_cat_pred: [bs, sum(categories)]
#     """
#     def __init__(
#             self, d_numerical, categories, num_layers, d_token,
#             n_head=1, factor=4, bias=True, dim_t=512, use_mlp=True,
#             n_classes=None,  # NEW: Phase 1
#             **kwargs
#     ):
#         super().__init__()
#         self.d_numerical = d_numerical
#         self.categories = categories
#         # Saved so trainers / samplers can introspect whether this model was
#         # trained with class conditioning.
#         self.n_classes = n_classes

#         self.tokenizer = Tokenizer(d_numerical, categories, d_token, bias=bias)
#         self.encoder = Transformer(num_layers, d_token, n_head, d_token, factor)

#         d_in = d_token * (d_numerical + len(categories))
#         # Forward n_classes into the MLP body so the label embedding is only
#         # created once, in the right place. All other modules remain class-
#         # agnostic (the transformer operates on column tokens and has no
#         # natural place to consume a global label).
#         self.mlp = MLPDiffusion(d_in, dim_t=dim_t, use_mlp=use_mlp, n_classes=n_classes)

#         self.decoder = Transformer(num_layers, d_token, n_head, d_token, factor)
#         self.detokenizer = Reconstructor(d_numerical, categories, d_token)

#         self.model = nn.ModuleList([
#             self.tokenizer, self.encoder, self.mlp, self.decoder, self.detokenizer
#         ])

#     def forward(self, x_num, x_cat, timesteps, y=None):
#         e = self.tokenizer(x_num, x_cat)
#         decoder_input = e[:, 1:, :]          # drop the CLS token (TabDiff convention)
#         y_enc = self.encoder(decoder_input)

#         # The MLP sees the label via its internal label_emb (only if it was
#         # constructed with n_classes). If y is None here, MLPDiffusion falls
#         # back to pure time conditioning.
#         pred_y = self.mlp(y_enc.reshape(y_enc.shape[0], -1), timesteps, y=y)

#         pred_e = self.decoder(pred_y.reshape(*y_enc.shape))
#         x_num_pred, x_cat_pred = self.detokenizer(pred_e)

#         # Cat-prediction concatenation: same as original, but handles empty
#         # categorical cases safely.
#         if len(x_cat_pred) > 0:
#             x_cat_pred = torch.cat(x_cat_pred, dim=-1)
#         else:
#             x_cat_pred = torch.zeros_like(x_cat).to(x_num_pred.dtype)

#         return x_num_pred, x_cat_pred


# class Precond(nn.Module):
#     """
#     EDM-style preconditioning wrapper. Unchanged from original EXCEPT the
#     forward signature accepts and forwards `y`. Doing this centrally means
#     the diffusion loss and sampling code never have to care about whether
#     preconditioning is enabled.
#     """
#     def __init__(self, denoise_fn, sigma_data=0.5, net_conditioning="sigma"):
#         super().__init__()
#         self.sigma_data = sigma_data
#         self.net_conditioning = net_conditioning
#         self.denoise_fn_F = denoise_fn

#     def forward(self, x_num, x_cat, t, sigma, y=None):
#         x_num = x_num.to(torch.float32)
#         sigma = sigma.to(torch.float32)
#         assert sigma.ndim == 2

#         # If the numerical schedule is learnable column-wise, use the EDM
#         # default rho=7 for the sigma-conditioning term (TabDiff's trick for
#         # stable training of learnable per-column schedules).
#         if sigma.dim() > 1:
#             sigma_cond = (0.002 ** (1 / 7) + t * (80 ** (1 / 7) - 0.002 ** (1 / 7))).pow(7)
#         else:
#             sigma_cond = sigma
#         dtype = torch.float32

#         c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
#         c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
#         c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
#         c_noise = sigma_cond.log() / 4

#         x_in = c_in * x_num
#         if self.net_conditioning == "sigma":
#             F_x, x_cat_pred = self.denoise_fn_F(x_in, x_cat, c_noise.flatten(), y=y)
#         elif self.net_conditioning == "t":
#             F_x, x_cat_pred = self.denoise_fn_F(x_in, x_cat, t, y=y)

#         assert F_x.dtype == dtype
#         D_x = c_skip * x_num + c_out * F_x.to(torch.float32)

#         return D_x, x_cat_pred


# class Model(nn.Module):
#     """
#     Thin dispatch wrapper selecting between Precond and raw denoise_fn.
#     Forward signature extended with `y` so every downstream caller passes
#     it through uniformly.
#     """
#     def __init__(
#             self, denoise_fn,
#             sigma_data=0.5,
#             precond=False,
#             net_conditioning="sigma",
#             **kwargs
#     ):
#         super().__init__()
#         self.precond = precond
#         if precond:
#             self.denoise_fn_D = Precond(
#                 denoise_fn,
#                 sigma_data=sigma_data,
#                 net_conditioning=net_conditioning
#             )
#         else:
#             self.denoise_fn_D = denoise_fn

#     def forward(self, x_num, x_cat, t, sigma=None, y=None):
#         if self.precond:
#             return self.denoise_fn_D(x_num, x_cat, t, sigma, y=y)
#         else:
#             return self.denoise_fn_D(x_num, x_cat, t, y=y)


"""
tabdiff/modules/main_modules.py

Phase 2 clean version. Contains the original TabDiff modules plus
Phase 1 class-conditioning support (label embedding added to time
conditioning). NO Phase 3 cross-attention or MI bias.

Phase 2 (tail-aware loss) makes no changes here - its weights are
applied in tabdiff/models/unified_ctime_diffusion.py during
mixed_loss(), not in the architecture.
"""

from typing import Callable, Union

from tabdiff.modules.transformer import Reconstructor, Tokenizer, Transformer
import torch
import torch.nn as nn
import torch.optim

ModuleType = Union[str, Callable[..., nn.Module]]


class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class PositionalEmbedding(torch.nn.Module):
    """Sinusoidal positional embedding for time t in [0, 1]."""
    def __init__(self, num_channels, max_positions=10000, endpoint=False):
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x):
        freqs = torch.arange(start=0, end=self.num_channels // 2, dtype=torch.float32, device=x.device)
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1 / self.max_positions) ** freqs
        x = x.ger(freqs.to(x.dtype))
        x = torch.cat([x.cos(), x.sin()], dim=1)
        return x


class MLPDiffusion(nn.Module):
    """
    MLP body with time conditioning + Phase 1 class conditioning.

    Phase 1: when n_classes is not None, an Embedding(n_classes, dim_t)
    layer learns a per-class additive bias which is added to the time
    embedding. This injects class information into every layer of the
    MLP via the time conditioning path.
    """
    def __init__(self, d_in, dim_t=512, use_mlp=True, n_classes=None):
        super().__init__()
        self.dim_t = dim_t
        self.n_classes = n_classes

        self.proj = nn.Linear(d_in, dim_t)

        self.mlp = nn.Sequential(
            nn.Linear(dim_t, dim_t * 2),
            nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t * 2),
            nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, d_in),
        ) if use_mlp else nn.Linear(dim_t, d_in)

        self.map_noise = PositionalEmbedding(num_channels=dim_t)
        self.time_embed = nn.Sequential(
            nn.Linear(dim_t, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, dim_t)
        )

        # Phase 1: optional class embedding
        if n_classes is not None:
            self.label_emb = nn.Embedding(n_classes, dim_t)
            nn.init.normal_(self.label_emb.weight, mean=0.0, std=0.02)
        else:
            self.label_emb = None

        self.use_mlp = use_mlp

    def forward(self, x, timesteps, y=None):
        emb = self.map_noise(timesteps)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)
        emb = self.time_embed(emb)
        # Phase 1: add label embedding to time embedding when available
        if self.label_emb is not None and y is not None:
            emb = emb + self.label_emb(y)
        x = self.proj(x) + emb
        return self.mlp(x)


class UniModMLP(nn.Module):
    """
    Phase 2 clean: standard TabDiff Encoder -> MLP -> Decoder pipeline
    with Phase 1's optional class conditioning. NO Phase 3.
    """
    def __init__(
            self, d_numerical, categories, num_layers, d_token,
            n_head=1, factor=4, bias=True, dim_t=512, use_mlp=True,
            n_classes=None,
            **kwargs
    ):
        super().__init__()
        self.d_numerical = d_numerical
        self.categories = categories
        self.n_classes = n_classes

        self.tokenizer = Tokenizer(d_numerical, categories, d_token, bias=bias)
        self.encoder = Transformer(num_layers, d_token, n_head, d_token, factor)

        d_in = d_token * (d_numerical + len(categories))
        self.mlp = MLPDiffusion(d_in, dim_t=dim_t, use_mlp=use_mlp, n_classes=n_classes)

        self.decoder = Transformer(num_layers, d_token, n_head, d_token, factor)
        self.detokenizer = Reconstructor(d_numerical, categories, d_token)

        self.model = nn.ModuleList([
            self.tokenizer, self.encoder, self.mlp, self.decoder, self.detokenizer
        ])

    def forward(self, x_num, x_cat, timesteps, y=None):
        e = self.tokenizer(x_num, x_cat)
        decoder_input = e[:, 1:, :]          # drop the CLS token

        y_enc = self.encoder(decoder_input)
        pred_y = self.mlp(y_enc.reshape(y_enc.shape[0], -1), timesteps, y=y)
        decoder_in = pred_y.reshape(*y_enc.shape)
        pred_e = self.decoder(decoder_in)

        x_num_pred, x_cat_pred = self.detokenizer(pred_e)

        if len(x_cat_pred) > 0:
            x_cat_pred = torch.cat(x_cat_pred, dim=-1)
        else:
            x_cat_pred = torch.zeros_like(x_cat).to(x_num_pred.dtype)

        return x_num_pred, x_cat_pred


class Precond(nn.Module):
    """EDM preconditioning wrapper. Forwards `y` for Phase 1 class conditioning."""
    def __init__(self, denoise_fn, sigma_data=0.5, net_conditioning="sigma"):
        super().__init__()
        self.sigma_data = sigma_data
        self.net_conditioning = net_conditioning
        self.denoise_fn_F = denoise_fn

    def forward(self, x_num, x_cat, t, sigma, y=None):
        x_num = x_num.to(torch.float32)
        sigma = sigma.to(torch.float32)
        assert sigma.ndim == 2

        if sigma.dim() > 1:
            sigma_cond = (0.002 ** (1 / 7) + t * (80 ** (1 / 7) - 0.002 ** (1 / 7))).pow(7)
        else:
            sigma_cond = sigma
        dtype = torch.float32

        c_skip = self.sigma_data ** 2 / (sigma ** 2 + self.sigma_data ** 2)
        c_out = sigma * self.sigma_data / (sigma ** 2 + self.sigma_data ** 2).sqrt()
        c_in = 1 / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        c_noise = sigma_cond.log() / 4

        x_in = c_in * x_num
        if self.net_conditioning == "sigma":
            F_x, x_cat_pred = self.denoise_fn_F(x_in, x_cat, c_noise.flatten(), y=y)
        elif self.net_conditioning == "t":
            F_x, x_cat_pred = self.denoise_fn_F(x_in, x_cat, t, y=y)

        assert F_x.dtype == dtype
        D_x = c_skip * x_num + c_out * F_x.to(torch.float32)
        return D_x, x_cat_pred


class Model(nn.Module):
    """Dispatcher between Precond and raw denoise_fn. Forwards `y` for Phase 1."""
    def __init__(
            self, denoise_fn,
            sigma_data=0.5,
            precond=False,
            net_conditioning="sigma",
            **kwargs
    ):
        super().__init__()
        self.precond = precond
        if precond:
            self.denoise_fn_D = Precond(
                denoise_fn,
                sigma_data=sigma_data,
                net_conditioning=net_conditioning
            )
        else:
            self.denoise_fn_D = denoise_fn

    def forward(self, x_num, x_cat, t, sigma=None, y=None):
        if self.precond:
            return self.denoise_fn_D(x_num, x_cat, t, sigma, y=y)
        else:
            return self.denoise_fn_D(x_num, x_cat, t, y=y)
