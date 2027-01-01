"""The TripoSR network: a picture becomes three feature planes, from which a small network reads the density at any
point. Parameter names are those of the published checkpoint. See NOTICE for origin and licences."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

PICTURE = 512  # size of the square picture the model was trained on
RADIUS = 0.87  # the space is -RADIUS..RADIUS on every axis
PLANE, CHANNELS = 32, 1024  # the three planes before upsampling
EPS = 1e-12  # DINO's layer norm


def holder(**parts: nn.Module) -> nn.Module:
    """A module that only groups others, to give them the checkpoint's names."""
    module = nn.Module()
    for name, part in parts.items():
        module.add_module(name, part)
    return module


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int) -> torch.Tensor:
    batch, length, width = q.shape
    q, k, v = (t.reshape(batch, t.shape[1], heads, -1).transpose(1, 2) for t in (q, k, v))
    return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, length, width)


# --- picture encoder (ViT-B/16) ---


class SeeLayer(nn.Module):
    def __init__(self, width: int = 768, heads: int = 12):
        super().__init__()
        self.heads = heads
        self.layernorm_before = nn.LayerNorm(width, eps=EPS)
        self.layernorm_after = nn.LayerNorm(width, eps=EPS)
        self.attention = holder(
            attention=holder(query=nn.Linear(width, width), key=nn.Linear(width, width), value=nn.Linear(width, width)),
            output=holder(dense=nn.Linear(width, width)),
        )
        self.intermediate = holder(dense=nn.Linear(width, 4 * width))
        self.output = holder(dense=nn.Linear(4 * width, width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, a = self.layernorm_before(x), self.attention.attention
        x = x + self.attention.output.dense(attend(a.query(y), a.key(y), a.value(y), self.heads))
        return x + self.output.dense(F.gelu(self.intermediate.dense(self.layernorm_after(x))))


class Seeing(nn.Module):
    def __init__(self, width: int = 768, layers: int = 12, patch: int = 16):
        super().__init__()
        self.patch = patch
        self.embeddings = holder(patch_embeddings=holder(projection=nn.Conv2d(3, width, patch, patch)))
        self.embeddings.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        self.embeddings.position_embeddings = nn.Parameter(torch.zeros(1, 1 + (224 // patch) ** 2, width))
        self.encoder = holder(layer=nn.ModuleList(SeeLayer(width) for _ in range(layers)))
        self.layernorm = nn.LayerNorm(width, eps=EPS)

    def places(self, side: int) -> torch.Tensor:
        """Where each patch is. Trained for 224 px; stretched for larger pictures."""
        all_ = self.embeddings.position_embeddings
        first, rest = all_[:, :1], all_[:, 1:]
        old = int(rest.shape[1] ** 0.5)
        if old != side:
            grid = rest.reshape(1, old, old, -1).permute(0, 3, 1, 2)
            grid = F.interpolate(grid.float(), (side, side), mode="bicubic", align_corners=False).to(rest.dtype)
            rest = grid.permute(0, 2, 3, 1).reshape(1, side * side, -1)
        return torch.cat([first, rest], 1)

    def forward(self, pictures: torch.Tensor) -> torch.Tensor:
        x = self.embeddings.patch_embeddings.projection(pictures)
        side = x.shape[-1]
        x = x.flatten(2).transpose(1, 2)
        x = torch.cat([self.embeddings.cls_token.expand(len(x), -1, -1), x], 1) + self.places(side)
        for layer in self.encoder.layer:
            x = layer(x)
        return self.layernorm(x)


# --- picture to planes ---


class Attention(nn.Module):
    def __init__(self, width: int, context: int, heads: int):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(width, width, bias=False)
        self.to_k = nn.Linear(context, width, bias=False)
        self.to_v = nn.Linear(context, width, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(width, width)])

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.to_out[0](attend(self.to_q(x), self.to_k(context), self.to_v(context), self.heads))


class GEGLU(nn.Module):
    def __init__(self, width: int, inner: int):
        super().__init__()
        self.proj = nn.Linear(width, 2 * inner)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = self.proj(x).chunk(2, -1)
        return x * F.gelu(gate)


class Block(nn.Module):
    def __init__(self, width: int, context: int, heads: int):
        super().__init__()
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(width) for _ in range(3))
        self.attn1 = Attention(width, width, heads)
        self.attn2 = Attention(width, context, heads)
        self.ff = holder(net=nn.ModuleList([GEGLU(width, 4 * width), nn.Identity(), nn.Linear(4 * width, width)]))

    def forward(self, x: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        x = x + self.attn1(y, y)
        x = x + self.attn2(self.norm2(x), seen)
        y = self.norm3(x)
        for part in self.ff.net:
            y = part(y)
        return x + y


class Backbone(nn.Module):
    def __init__(self, width: int = CHANNELS, context: int = 768, layers: int = 16, heads: int = 16):
        super().__init__()
        self.norm = nn.GroupNorm(32, width, eps=1e-6)
        self.proj_in = nn.Linear(width, width)
        self.transformer_blocks = nn.ModuleList(Block(width, context, heads) for _ in range(layers))
        self.proj_out = nn.Linear(width, width)

    def forward(self, tokens: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
        """`tokens` is batch x channels x count."""
        x = self.proj_in(self.norm(tokens).transpose(1, 2))
        for block in self.transformer_blocks:
            x = block(x, seen)
        return tokens + self.proj_out(x).transpose(1, 2)


class Tokens(nn.Module):
    def __init__(self):
        super().__init__()
        self.embeddings = nn.Parameter(torch.zeros(3, CHANNELS, PLANE, PLANE))


class TripoSR(nn.Module):
    def __init__(self):
        super().__init__()
        self.image_tokenizer = holder(model=Seeing())
        self.tokenizer = Tokens()
        self.backbone = Backbone()
        self.post_processor = holder(upsample=nn.ConvTranspose2d(CHANNELS, 40, 2, 2))
        widths = [120, *[64] * 9, 4]  # 3 x 40 features in; density and colour out
        steps: list[nn.Module] = []
        for a, b in zip(widths, widths[1:], strict=False):
            steps += [nn.Linear(a, b), nn.SiLU()]
        self.decoder = holder(layers=nn.Sequential(*steps[:-1]))

    @classmethod
    def load(cls, checkpoint: Path) -> "TripoSR":
        """Weights only: a checkpoint is a pickle and must not be able to run code."""
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        state = {k: v for k, v in state.items() if not k.startswith("image_tokenizer.model.pooler.")}
        with torch.device("meta"):
            model = cls()
        model.load_state_dict(state, assign=True)
        return model.requires_grad_(False).eval()

    def planes(self, picture: torch.Tensor) -> torch.Tensor:
        """`picture` is 1 x 3 x PICTURE x PICTURE, ImageNet-normalised. Returns 3 x 40 x 64 x 64."""
        seen = self.image_tokenizer.model(picture)
        tokens = self.tokenizer.embeddings.permute(1, 0, 2, 3).reshape(1, CHANNELS, -1)
        tokens = self.backbone(tokens, seen)
        planes = tokens.reshape(CHANNELS, 3, PLANE, PLANE).permute(1, 0, 2, 3)
        return self.post_processor.upsample(planes)

    def density(self, planes: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
        """One value per point (N x 3), 0 in empty space and large inside."""
        p = points / RADIUS
        where = torch.stack((p[:, [0, 1]], p[:, [0, 2]], p[:, [1, 2]]))[:, None]
        features = F.grid_sample(planes, where, mode="bilinear", align_corners=False)
        raw = self.decoder.layers(features[:, :, 0].permute(2, 0, 1).reshape(len(points), -1))[:, 0]
        return torch.exp((raw - 1).clamp(max=20))  # the clamp only prevents infinity far inside
