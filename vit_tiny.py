"""Small Vision Transformer for CIFAR-10 (32x32) with prunable FFN widths.

ViT-Tiny dimensions: embedding=192, 12 blocks, 3 attention heads, FFN=768.
Patch size 4 gives 64 image tokens plus one CLS token. Attention/embedding
dimensions stay fixed; only independent FFN hidden dimensions are narrowed.
"""
import torch
from torch import nn


DEPTH = 12
EMBED_DIM = 192
DEFAULT_FFN = 768


class TransformerBlock(nn.Module):
    def __init__(self, mlp_width):
        super().__init__()
        self.norm1 = nn.LayerNorm(EMBED_DIM)
        self.attn = nn.MultiheadAttention(EMBED_DIM, 3, batch_first=True)
        self.norm2 = nn.LayerNorm(EMBED_DIM)
        self.fc1 = nn.Linear(EMBED_DIM, mlp_width)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(mlp_width, EMBED_DIM)

    def forward(self, x):
        y = self.norm1(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        return x + self.fc2(self.activation(self.fc1(self.norm2(x))))


class ViTTiny(nn.Module):
    def __init__(self, mlp_widths=None, num_classes=10):
        super().__init__()
        if mlp_widths is None:
            mlp_widths = [DEFAULT_FFN] * DEPTH
        if len(mlp_widths) != DEPTH or any(w < 1 for w in mlp_widths):
            raise ValueError(f"Expected {DEPTH} positive FFN widths")
        self.patch_embed = nn.Conv2d(3, EMBED_DIM, kernel_size=4, stride=4)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, EMBED_DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, 65, EMBED_DIM))
        self.blocks = nn.ModuleList(TransformerBlock(w) for w in mlp_widths)
        self.norm = nn.LayerNorm(EMBED_DIM)
        self.head = nn.Linear(EMBED_DIM, num_classes)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls, x), dim=1) + self.pos_embed
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x[:, 0]))


def model_widths(model):
    return [block.fc1.out_features for block in model.blocks]


def model_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def parameters_at_widths(model, widths):
    """FFN neuron: D weights into fc1 + bias + D weights from fc2."""
    old_widths = model_widths(model)
    if len(widths) != DEPTH or any(not 1 <= new <= old
                                   for old, new in zip(old_widths, widths)):
        raise ValueError("Widths must be positive and cannot grow")
    return model_parameters(model) - (2 * EMBED_DIM + 1) * (
        sum(old_widths) - sum(widths)
    )


def compressed_copy(model, widths, random_filters=False, seed=42):
    """Keep whole FFN neurons, matching fc1 outputs to fc2 inputs."""
    result = ViTTiny(widths)
    state = {name: tensor.detach().cpu().clone()
             for name, tensor in model.state_dict().items()}
    for index, (old_width, new_width) in enumerate(zip(model_widths(model), widths)):
        if new_width == old_width:
            continue
        name = f"blocks.{index}"
        weights = state[f"{name}.fc1.weight"]
        if random_filters:
            generator = torch.Generator().manual_seed(seed + index)
            keep = torch.randperm(old_width, generator=generator)[:new_width]
        else:
            importance = weights.abs().sum(dim=1)
            keep = torch.argsort(importance, descending=True)[:new_width]
        keep = keep.sort().values
        state[f"{name}.fc1.weight"] = weights[keep].clone()
        state[f"{name}.fc1.bias"] = state[f"{name}.fc1.bias"][keep].clone()
        state[f"{name}.fc2.weight"] = state[f"{name}.fc2.weight"][:, keep].clone()
    result.load_state_dict(state)
    assert model_parameters(result) == parameters_at_widths(model, widths)
    return result


def matched_uniform_widths(model, target_parameters):
    """Use approximately the same proportional shrink across all FFN blocks."""
    old = model_widths(model)
    removable = max(0, min(sum(old) - DEPTH,
                           round((model_parameters(model) - target_parameters) /
                                 (2 * EMBED_DIM + 1))))
    target_sum = sum(old) - removable
    factor = target_sum / sum(old)
    new = [max(1, min(w, int(w * factor))) for w in old]
    while sum(new) < target_sum:
        i = max((i for i in range(DEPTH) if new[i] < old[i]),
                key=lambda i: old[i] * factor - new[i])
        new[i] += 1
    while sum(new) > target_sum:
        i = max((i for i in range(DEPTH) if new[i] > 1),
                key=lambda i: new[i] - old[i] * factor)
        new[i] -= 1
    return new


def matched_l1_widths(model, target_parameters):
    """Globally remove low-L1 FFN neurons; layer scores normalized by mean."""
    old = model_widths(model)
    count = max(0, min(sum(old) - DEPTH,
                       round((model_parameters(model) - target_parameters) /
                             (2 * EMBED_DIM + 1))))
    candidates = []
    for i, block in enumerate(model.blocks):
        norms = block.fc1.weight.detach().abs().sum(dim=1).cpu()
        normalized = norms / norms.mean().clamp_min(1e-12)
        for neuron, score in enumerate(normalized.tolist()):
            candidates.append((score, i, neuron))
    candidates.sort()
    result = old.copy()
    for _score, i, _neuron in candidates:
        if sum(old) - sum(result) == count:
            break
        if result[i] > 1:
            result[i] -= 1
    return result


def approximate_flops(model):
    """Forward FLOPs, batch 1; matrix multiply-add=2. Excludes softmax/norm/GELU."""
    d, tokens, patches = EMBED_DIM, 65, 64
    patch = 2 * patches * d * (3 * 4 * 4)
    head = 2 * d * model.head.out_features
    blocks = 0
    for hidden in model_widths(model):
        blocks += 8 * tokens * d * d  # q, k, v and output projections
        blocks += 4 * tokens * tokens * d  # QK^T and AV
        blocks += 4 * tokens * d * hidden  # fc1 and fc2
    return int(patch + blocks + head)
