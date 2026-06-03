import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from quant.fsq import FSQ, fsq_level_book
from quant.models.cnn import DownSampler, UpSampler


class CycleFeatureExtractor(nn.Module):
    def __init__(self, samples_per_symbol=16, eps=1e-6):
        super().__init__()
        self.samples_per_symbol = samples_per_symbol
        self.eps = eps
        self.feature_dim = 5

    def forward(self, x, token_count):
        b, total = x.shape
        assert total % 2 == 0
        signal_length = total // 2
        assert signal_length % token_count == 0

        token_samples = signal_length // token_count
        iq = x.reshape(b, signal_length, 2)
        xc = torch.complex(iq[..., 0], iq[..., 1])
        xc = xc.reshape(b, token_count, token_samples)

        power = xc.abs().square().mean(dim=-1)
        fourth_power = xc.abs().pow(4).mean(dim=-1)
        rho2 = (xc.square().mean(dim=-1).abs()) / (power + self.eps)
        rho4 = (xc.pow(4).mean(dim=-1).abs()) / (fourth_power + self.eps)

        lag = min(max(self.samples_per_symbol // 2, 1), token_samples - 1)
        if lag > 0:
            x0 = xc[..., :-lag]
            x1 = xc[..., lag:]
            denom = power + self.eps
            cyclic_corr = (x1 * x0.conj()).mean(dim=-1).abs() / denom
            conjugate_corr = (x1 * x0).mean(dim=-1).abs() / denom
        else:
            cyclic_corr = torch.zeros_like(power)
            conjugate_corr = torch.zeros_like(power)

        log_power = torch.log(power + self.eps)
        return torch.stack(
            (log_power, rho2, rho4, cyclic_corr, conjugate_corr),
            dim=-1,
        ).to(x.dtype)


class CycleRouter(nn.Module):
    def __init__(self, latent_dim, feature_dim, num_experts, hidden_dim=64, temperature=1.0):
        super().__init__()
        self.num_experts = num_experts
        self.temperature = temperature
        self.net = nn.Sequential(
            nn.Linear(latent_dim + feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_experts),
        )

    def forward(self, z, features):
        logits = self.net(torch.cat((z, features), dim=-1))
        return F.softmax(logits / self.temperature, dim=-1)


class ResidualFSQExpertBank(nn.Module):
    def __init__(self, num_experts, levels, latent_dim):
        super().__init__()
        if len(levels) != latent_dim:
            raise ValueError("residual_fsq_levels must match the latent dimension")
        self.num_experts = num_experts
        self.experts = nn.ModuleList([FSQ(levels) for _ in range(num_experts)])
        self.in_log_scale = nn.Parameter(torch.zeros(num_experts, latent_dim))
        self.in_bias = nn.Parameter(torch.zeros(num_experts, latent_dim))
        self.out_log_scale = nn.Parameter(torch.zeros(num_experts, latent_dim))
        self.out_bias = nn.Parameter(torch.zeros(num_experts, latent_dim))

    @property
    def codebook_size(self):
        return self.experts[0].codebook_size

    def _expert_code(self, residual, expert_idx):
        z = residual * self.in_log_scale[expert_idx].exp() + self.in_bias[expert_idx]
        return self.experts[expert_idx](z)

    def _expert_output(self, code, expert_idx):
        return code * self.out_log_scale[expert_idx].exp() + self.out_bias[expert_idx]

    def forward(self, residual, expert_probs, hard=True, expert_id=None):
        codes = []
        outputs = []
        for idx in range(self.num_experts):
            code = self._expert_code(residual, idx)
            codes.append(code)
            outputs.append(self._expert_output(code, idx))

        outputs = torch.stack(outputs, dim=2)
        if hard:
            if expert_id is None:
                expert_id = expert_probs.argmax(dim=-1)
            hard_weights = F.one_hot(expert_id, self.num_experts).to(expert_probs.dtype)
            weights = hard_weights + expert_probs - expert_probs.detach()
        else:
            weights = expert_probs
            expert_id = expert_probs.argmax(dim=-1)

        selected = (outputs * weights.unsqueeze(-1)).sum(dim=2)
        return selected, expert_id

    def indices_for_all_experts(self, residual):
        indices = []
        for idx in range(self.num_experts):
            code = self._expert_code(residual, idx)
            indices.append(self.experts[idx].codes_to_indices(code))
        return torch.stack(indices, dim=-1)

    def codes_from_indices(self, residual_idx, expert_id):
        outputs = []
        for idx in range(self.num_experts):
            code = self.experts[idx].indices_to_codes(residual_idx)
            outputs.append(self._expert_output(code, idx))
        outputs = torch.stack(outputs, dim=2)
        weights = F.one_hot(expert_id, self.num_experts).to(outputs.dtype)
        return (outputs * weights.unsqueeze(-1)).sum(dim=2)


class CycleSwitchQuantizer(nn.Module):
    def __init__(
        self,
        latent_dim,
        fsq_levels,
        residual_fsq_levels,
        num_experts=2,
        feature_dim=5,
        router_hidden_dim=64,
        router_temperature=1.0,
        use_hard_routing=True,
        use_stochastic_routing=True,
    ):
        super().__init__()
        if len(fsq_levels) != latent_dim:
            raise ValueError("fsq_levels must match the latent dimension")
        self.num_experts = num_experts
        self.use_hard_routing = use_hard_routing
        self.use_stochastic_routing = use_stochastic_routing
        self.shared_fsq = FSQ(fsq_levels)
        self.router = CycleRouter(
            latent_dim=latent_dim,
            feature_dim=feature_dim,
            num_experts=num_experts,
            hidden_dim=router_hidden_dim,
            temperature=router_temperature,
        )
        self.residual_experts = ResidualFSQExpertBank(
            num_experts=num_experts,
            levels=residual_fsq_levels,
            latent_dim=latent_dim,
        )

    @property
    def base_vocab_size(self):
        return self.shared_fsq.codebook_size

    @property
    def residual_vocab_size(self):
        return self.residual_experts.codebook_size

    @property
    def vocab_size(self):
        return self.num_experts * self.residual_vocab_size * self.base_vocab_size

    def forward(self, z, features):
        base = self.shared_fsq(z)
        residual = z - base
        probs = self.router(z, features)
        expert_id = None
        if self.training and self.use_hard_routing and self.use_stochastic_routing:
            flat_probs = probs.reshape(-1, self.num_experts)
            expert_id = torch.multinomial(flat_probs, num_samples=1).reshape(probs.shape[:-1])
        residual_q, expert_id = self.residual_experts(
            residual,
            probs,
            hard=self.use_hard_routing,
            expert_id=expert_id,
        )
        return base + residual_q, probs, expert_id

    def encode(self, z, features):
        base = self.shared_fsq(z)
        base_idx = self.shared_fsq.codes_to_indices(base)
        residual = z - base

        probs = self.router(z, features)
        expert_id = probs.argmax(dim=-1)
        residual_indices = self.residual_experts.indices_for_all_experts(residual)
        residual_idx = torch.gather(
            residual_indices,
            dim=-1,
            index=expert_id.unsqueeze(-1),
        ).squeeze(-1)

        return ((expert_id * self.residual_vocab_size) + residual_idx) * self.base_vocab_size + base_idx

    def decode(self, tokens):
        base_idx = tokens % self.base_vocab_size
        tmp = torch.div(tokens, self.base_vocab_size, rounding_mode="floor")
        residual_idx = tmp % self.residual_vocab_size
        expert_id = torch.div(tmp, self.residual_vocab_size, rounding_mode="floor")

        base = self.shared_fsq.indices_to_codes(base_idx)
        residual_q = self.residual_experts.codes_from_indices(residual_idx, expert_id)
        return base + residual_q


class CycleSwitchAutoencoder(nn.Module):
    def __init__(
        self,
        patch_channels,
        channels,
        resnet_count,
        signal_length,
        num_experts=2,
        fsq_levels=None,
        fsq_bits=6,
        residual_fsq_levels=None,
        use_norm=False,
        num_transformer_blocks=0,
        is_causal=False,
        lookahead_tokens=0,
        use_rope=False,
        samples_per_symbol=16,
        router_hidden_dim=64,
        router_temperature=1.0,
        use_hard_routing=True,
        use_stochastic_routing=True,
        lambda_cycle=0.1,
        lambda_balance=0.01,
        lambda_entropy=0.001,
    ):
        super().__init__()
        if fsq_bits is not None:
            if fsq_levels is not None:
                raise ValueError("Cannot define both fsq_levels and fsq_bits")
            fsq_levels = fsq_level_book[fsq_bits]
        if fsq_levels is None:
            raise ValueError("fsq_levels or fsq_bits must be provided")
        if residual_fsq_levels is None:
            residual_fsq_levels = [3 for _ in fsq_levels]

        self.patch_channels = patch_channels
        self.channels = channels
        self.signal_length = signal_length
        self.num_experts = num_experts
        self.use_vq = True
        self.use_fsq = False
        self.lambda_cycle = lambda_cycle
        self.lambda_balance = lambda_balance
        self.lambda_entropy = lambda_entropy

        emb_channels = len(fsq_levels)
        self.feature_extractor = CycleFeatureExtractor(samples_per_symbol=samples_per_symbol)
        self.down_sampler = DownSampler(
            patch_channels,
            channels,
            emb_channels,
            resnet_count,
            use_norm=use_norm,
            num_transformer_blocks=num_transformer_blocks,
            is_causal=is_causal,
            lookahead_tokens=lookahead_tokens,
            use_rope=use_rope,
        )
        self.quantizer = CycleSwitchQuantizer(
            latent_dim=emb_channels,
            fsq_levels=fsq_levels,
            residual_fsq_levels=residual_fsq_levels,
            num_experts=num_experts,
            feature_dim=self.feature_extractor.feature_dim,
            router_hidden_dim=router_hidden_dim,
            router_temperature=router_temperature,
            use_hard_routing=use_hard_routing,
            use_stochastic_routing=use_stochastic_routing,
        )
        self.up_sampler = UpSampler(
            patch_channels,
            channels,
            emb_channels,
            resnet_count,
            use_norm=use_norm,
            num_transformer_blocks=num_transformer_blocks,
            is_causal=is_causal,
            lookahead_tokens=lookahead_tokens,
            use_rope=use_rope,
        )
        self.last_router_probs = None
        self.last_expert_ids = None

    @property
    def vocab_size(self):
        return self.quantizer.vocab_size

    def get_input_length(self):
        return self.signal_length * 2

    def get_token_count(self):
        return (self.signal_length * 2) // (self.patch_channels * 2 ** (len(self.channels) - 1))

    def _extract_features(self, x):
        return self.feature_extractor(x, self.get_token_count())

    def _aux_loss(self, target, recon, router_probs):
        target_features = self._extract_features(target).detach()
        recon_features = self._extract_features(recon)
        cycle_loss = F.l1_loss(recon_features, target_features)

        mean_probs = router_probs.mean(dim=(0, 1))
        uniform = torch.full_like(mean_probs, 1.0 / self.num_experts)
        balance_loss = F.kl_div((mean_probs + 1e-8).log(), uniform, reduction="batchmean")
        entropy = -(router_probs * (router_probs + 1e-8).log()).sum(dim=-1).mean()
        entropy_loss = -entropy

        return (
            self.lambda_cycle * cycle_loss
            + self.lambda_balance * balance_loss
            + self.lambda_entropy * entropy_loss
        )

    def forward(self, x):
        assert x.shape[1] == self.get_input_length()
        features = self._extract_features(x)
        z = self.down_sampler(x)
        z = rearrange(z, "b c n -> b n c")
        zq, router_probs, expert_ids = self.quantizer(z, features)
        self.last_router_probs = router_probs.detach()
        self.last_expert_ids = expert_ids.detach()

        zq = rearrange(zq, "b n c -> b c n")
        recon = self.up_sampler(zq)
        aux_loss = self._aux_loss(x, recon, router_probs)
        return recon, aux_loss

    def encode(self, x):
        assert x.shape[1] == self.get_input_length()
        features = self._extract_features(x)
        z = self.down_sampler(x)
        z = rearrange(z, "b c n -> b n c")
        tokens = self.quantizer.encode(z, features)
        assert tokens.shape[1] == self.get_token_count()
        return tokens

    def decode(self, tokens):
        assert tokens.shape[1] == self.get_token_count()
        zq = self.quantizer.decode(tokens)
        zq = rearrange(zq, "b n c -> b c n")
        recon = self.up_sampler(zq)
        assert recon.shape[1] == self.get_input_length()
        return recon
