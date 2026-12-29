"""CPU fixtures for the video VAEs. One process, one shared noise tensor."""
import base64
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from _tuner_path import tuner_root

sys.path.insert(0, str(tuner_root() / "src/musubi_tuner/kandinsky6/runtime/core/components"))
# Isolate optional text and quantization backends so VAE and attention stay native.
optional = {"transformers", "peft", "torchao", "bitsandbytes", "accelerate", "torchvision",
            "jax", "flax", "scipy", "torch._dynamo"}


# Eager CPU inference only. Use Diffusers' no-Dynamo import path.
def eager(fn=None, **kwargs):
    return fn if fn is not None else eager


disabled = optional.difference(sys.modules)
sys.modules.update(dict.fromkeys(disabled))
with patch.object(torch.compiler, "disable", eager):
    from hunyuan_vae import AutoencoderKLHunyuanVideo, DiagonalGaussianDistribution
for name in disabled:
    del sys.modules[name]


# Decoder-only adaptation of madebyollin/taehv (taehv.py, standard Hunyuan,
# patch_size=1, parallel MemBlock path, temporal strides 1/2/2).
def conv(a, b, bias=True):
    return nn.Conv2d(a, b, 3, padding=1, bias=bias)


class Clamp(nn.Module):
    def forward(self, x):
        return 3 * torch.tanh(x / 3)


class MemBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Sequential(conv(2*c, c), nn.ReLU(), conv(c, c), nn.ReLU(), conv(c, c))

    def forward(self, x, past):
        return F.relu(self.conv(torch.cat((x, past), 1)) + x)


class TGrow(nn.Module):
    def __init__(self, c, stride):
        super().__init__()
        self.conv = nn.Conv2d(c, c*stride, 1, bias=False)

    def forward(self, x):
        return self.conv(x).reshape(-1, *x.shape[1:])


class TinyTAEHV(nn.Module):
    def __init__(self, widths):
        super().__init__()
        layers = [Clamp(), conv(16, widths[0]), nn.ReLU()]
        for a, b, stride in zip(widths, widths[1:], (1, 2, 2)):
            layers.extend([MemBlock(a), MemBlock(a), MemBlock(a), nn.Upsample(scale_factor=2),
                           TGrow(a, stride), conv(a, b, False)])
        self.decoder = nn.Sequential(*layers, nn.ReLU(), conv(widths[-1], 3))

    def forward(self, z):
        n = z.size(0)
        x = z.flatten(0, 1)
        for layer in self.decoder:
            if isinstance(layer, MemBlock):
                seq = x.unflatten(0, (n, -1))
                past = F.pad(seq, (0, 0, 0, 0, 0, 0, 1, 0))[:, :-1]
                x = layer(x, past.reshape_as(x))
            else:
                x = layer(x)
        return x.unflatten(0, (n, -1))[:, 3:].clamp(0, 1)


def pack(x):
    return dict(shape=list(x.shape), data=base64.b64encode(x.contiguous().numpy().tobytes()).decode())


def video(x):
    return pack(x.transpose(1, 2))


def state(model):
    return {k: pack(v) for k, v in model.state_dict().items()}


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(630)
    widths = [8, 6, 4, 4]
    preview = TinyTAEHV(widths).eval()
    z = torch.randn(2, 3, 16, 3, 4)
    tae = dict(widths=widths, weights=state(preview), z=pack(z), rgb=pack(preview(z)))
    channels = [4, 8, 8, 8]
    model = AutoencoderKLHunyuanVideo(block_out_channels=channels, norm_num_groups=2,
                                      layers_per_block=1, latent_channels=4).eval()
    pixels = torch.rand(1, 3, 13, 32, 32) * 2 - 1
    eps = torch.randn(1, 4, 4, 4, 4)
    scale = model.config.scaling_factor
    cases = []
    for tile, stride in [([13, 32, 32], [12, 32, 32]), ([9, 24, 24], [4, 8, 8])]:
        model.apply_tiling((1, *tile), stride)
        posterior = DiagonalGaussianDistribution(model._encode(pixels))
        latent = (posterior.mean + posterior.std * eps) * scale
        rgb = model._decode(latent / scale).sample
        cases.append(dict(tile=tile, stride=stride, mean=video(posterior.mean),
                          logvar=video(posterior.logvar), latent=video(latent),
                          rgb=video(rgb.clamp(-1, 1)), raw=video(rgb)))
    print(json.dumps(dict(tae=tae, weights=state(model), channels=channels,
                          pixels=video(pixels), eps=video(eps), cases=cases)))


if __name__ == "__main__":
    main()
