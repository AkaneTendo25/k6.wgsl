"""Offline tokenizer and strict Kandinsky 6 LoRA checks."""
import json
import os
import re
import sys
from pathlib import Path

from tokenizers import Tokenizer
from safetensors import safe_open
from _tuner_path import tuner_root

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(tuner_root() / 'src'))
out = Path(os.environ.get('K6_OUT_DIR', root / 'tmp/lite_base')).resolve()
base = Path(os.environ.get('K6_WEIGHTS_DIR', root / 'weights/k6-lite-pretrain-5s')).resolve()
report = json.loads((out / 'telemetry.json').read_text())
prompt = 'A glowing red paper lantern swaying gently in evening rain over a wet cobblestone street, soft rain patter and distant thunder'
template = re.search(r'TEMPLATE = `([^`]+)`', (root/'src/tokenizers/bpe_qwen.js').read_text()).group(1)
for folder, key, text in [('tokenizer','ids',template.format(prompt)),('tokenizer_2','clipIds',prompt)]:
    tokenizer = Tokenizer.from_file(str(base / folder / 'tokenizer.json'))
    ids = tokenizer.encode(text).ids
    if key == 'clipIds':
        ids += [49407]*(77-len(ids))
    assert ids == report['text'][key], (folder, ids[:12], report['text'][key][:12])
    print(folder, len(ids), 'matched')

import torch
from musubi_tuner.kandinsky6.dit import DiffusionTransformer3D
from musubi_tuner.networks import lora_kandinsky6

config = json.loads((base/'transformer/config.json').read_text())
config.pop('scale_factor')
with torch.device('meta'):
    model = DiffusionTransformer3D(**config)
with safe_open(base/'transformer/diffusion_pytorch_model.safetensors', framework='pt') as f:
    assert {k: list(v.shape) for k,v in model.state_dict().items()} == {k:f.get_slice(k).get_shape() for k in f.keys()}
    print('DiT shapes matched', len(f.keys()))
network = lora_kandinsky6.create_arch_network(1.,8,8,None,[],model)
network.apply_to([],model,apply_text_encoder=False,apply_unet=True)
print('target count',len(network.unet_loras))
if '--base' in sys.argv:
    sys.exit(0)
with safe_open(out/'real_k6lite_lora.safetensors',framework='pt') as f:
    meta = f.metadata()
    expected = {'modelspec.sai_model_spec':'1.0.0','modelspec.architecture':'kandinsky6/lora',
                'modelspec.title':'Kandinsky 6 LoRA','ss_base_model_version':'kandinsky6',
                'ss_network_module':'networks.lora_kandinsky6','ss_network_dim':'8','ss_network_alpha':'8'}
    assert meta == expected, meta
    state = {k:f.get_tensor(k) for k in f.keys()}
    assert all(t.dtype==torch.float32 and torch.isfinite(t).all() for t in state.values())
    assert all(t.item()==8 for k,t in state.items() if k.endswith('.alpha'))
    check = network.load_state_dict(state,strict=True,assign=True)
    print(json.dumps(dict(metadata=meta,keys=len(state),missing=check.missing_keys,unexpected=check.unexpected_keys)))

