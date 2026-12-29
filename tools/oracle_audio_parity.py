"""One offline CPU fixture for the 44.1 kHz codec."""
import base64
import json
from pathlib import Path
import sys

import librosa
import torch
from _tuner_path import tuner_root

root = tuner_root() / "src/musubi_tuner/kandinsky6/runtime/core/components/mmaudio"
sys.path.insert(0, str(root))
from ext.autoencoder.vae import VAE
from ext.bigvgan_v2.bigvgan import BigVGAN, AttrDict
from ext.mel_converter import get_mel_converter


def pack(x):
    a = x.contiguous().numpy()
    return dict(shape=list(a.shape), data=base64.b64encode(a.tobytes()).decode())


def weights(model):
    return {k: pack(v) for k, v in model.state_dict().items() if not k.endswith(".filter")}


@torch.no_grad()
def main():
    assert librosa.__version__ == "0.11.0"
    torch.set_num_threads(1)
    torch.manual_seed(174)
    vae = VAE(data_dim=128, embed_dim=40, hidden_dim=8).eval()
    vae.encoder.learnable_gain.fill_(0.17)
    vae.decoder.learnable_gain.fill_(-0.09)
    converter = get_mel_converter("44k")
    wave = 0.65 * torch.randn(1, 4096) + 0.4 * torch.sin(torch.arange(4096) * 0.13)
    mel = converter(wave)
    band = librosa.filters.mel(sr=48000, n_fft=1024, n_mels=32, fmin=80, fmax=16000)
    out = dict(wave=pack(wave), bank=pack(converter.mel_basis), band=pack(torch.from_numpy(band)), mel=pack(mel),
               normalized=pack(vae.normalize(mel)), vae=weights(vae))
    vae.remove_weight_norm()
    posterior = vae.encode(mel)

    def btc(x):
        return pack(x.transpose(1, 2))

    out.update(mean=btc(posterior.mean), logvar=btc(posterior.logvar),
               base=btc(posterior.mean * 0.5302), piflow=btc(posterior.mean * 0.417),
               decoded=pack(vae.decode(posterior.mean)))
    # A second head catches normalizing across head boundaries.
    vae.encoder.mid.attn_1.num_heads = 2
    out["twoHeads"] = btc(vae.encode(mel).mean * 0.5302)
    cfg = json.loads((root / "ext/bigvgan_v2/config.json").read_text())
    cfg["upsample_initial_channel"] = 64
    model = BigVGAN(AttrDict(cfg)).eval()
    for name, param in model.named_parameters():
        if name.endswith((".alpha", ".beta")):
            param.uniform_(-0.3, 0.3)
        if name.endswith("original0"):
            param.mul_(torch.empty_like(param).uniform_(0.85, 1.15))
    # Exercise both saturation and the linear region of the output clamp.
    model.conv_post.parametrizations.weight.original0.mul_(3)
    pcm = model(mel)
    assert (pcm.abs() == 1).any() and (pcm.abs() < 1).any()
    out.update(config=cfg, raw=weights(model), pcm=pack(pcm))
    model.remove_weight_norm()
    out.update(folded=weights(model))
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
