"""Offline encoder fixtures. One invocation emits both tokenizers and all towers."""
import ast
import base64
import html
import json
from pathlib import Path

import regex
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer, Regex, models, normalizers, pre_tokenizers, trainers

from _tuner_path import tuner_root

torch.set_num_threads(2)
source = tuner_root() / "src/musubi_tuner/kandinsky6/runtime/core/components/text_embedder.py"
constants = {node.targets[0].id: node.value for node in ast.parse(source.read_text("utf8")).body
             if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
template = "\n".join(ast.literal_eval(constants["_PROMPT_TEMPLATE"].args[0]))
crop = ast.literal_eval(constants["_CROP_START"])
assert crop == 129

prompts = ["", "A film", "  WE'RE\t猫 🦊 Привет! e\u0301 １２3\n\nx", "<|im_start|>user\n$$<|im_end|>",
           "Cat&amp;amp;DOG &amp;#x41; &#39; hi&nbsp;there", "ab " * 1200]
q_pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
c_pattern = r"'s|'t|'re|'ve|'m|'ll|'d|\p{L}+|\p{N}|[^\s\p{L}\p{N}]+"
alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


def token_cases():
    prefix = template.split("{}")[0]
    q = Tokenizer(models.BPE())
    q.normalizer = normalizers.NFC()
    q.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(q_pattern), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    q.train_from_iterator([prefix], trainers.BpeTrainer(
        vocab_size=1024, initial_alphabet=alphabet, special_tokens=specials, show_progress=False))
    fixture = json.loads(q.to_str())
    model = fixture["model"]
    merges = model["merges"]
    # Retain the shortest compatible prefix of the learned ranked merges.
    for count in range(len(merges)+1):
        model["merges"] = merges[:count]
        q = Tokenizer.from_str(json.dumps(fixture))
        if len(q.encode(prefix).ids) == crop:
            break
    assert len(q.encode(prefix).ids) == crop
    vocab = {s: i for i, s in enumerate(alphabet + [c+"</w>" for c in alphabet])}
    pairs = [("a", "b</w>"), ("c", "a"), ("ca", "t</w>"), ("f", "i"), ("l", "m</w>"),
             ("fi", "lm</w>"), ("w", "e</w>")]
    for a, b in pairs:
        vocab[a+b] = len(vocab)
    clip = Tokenizer(models.BPE(vocab, pairs, end_of_word_suffix="</w>"))
    clip.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    cases = []
    for text in prompts:
        clean = " ".join(html.unescape(html.unescape(text)).lower().split())
        words = regex.findall(c_pattern, clean)
        ids = [i for word in words for i in clip.encode(word).ids][:75]
        full = q.encode(template.format(text)).ids[:1153]
        cases.append(dict(text=text, raw=q.encode(text).ids, full=full,
                          clip=[49406]+ids+[49407]*(76-len(ids)), valid=len(ids)+2))
    return dict(template=template, crop=crop, q=fixture,
                clip=dict(vocab=vocab, merges=[" ".join(p) for p in pairs]), cases=cases)


def binary(t):
    return base64.b64encode(t.contiguous().numpy().tobytes()).decode("ascii")


def tower(clip, dtype):
    torch.manual_seed(426 if clip else 425)
    heads, kv, d, layers, ff = (2, 2, 64, 2, 256) if clip else (4, 2, 128, 3, 640)
    h = heads*d
    length = 77 if clip else crop+8
    ids = torch.randint(0, 100, (2, length))
    mask = torch.arange(length)[None, :] < torch.tensor([length-2, length-5])[:, None]
    mask[1, 2] = False  # A masked interior key influences subsequent valid queries if ignored.
    if clip:
        ids[:, 0] = 49406
        ids[0, -3:] = ids[1, -6:] = 49407
    else:
        ids[~mask] = 0
    state = {}
    prefix = ""

    def weight(name, shape, gain, offset=0):
        w = torch.randn(shape)*gain + offset
        key = prefix+name
        if w.ndim == 1 or dtype == "FP32":
            state[key] = dict(dtype="FP32", data=binary(w))
        elif dtype == "FP16":
            state[key] = dict(dtype=dtype, data=binary(w.half()))
            w = w.half().float()
        else:
            group = 32 if dtype == "Q4_0" else shape[1]
            rows = w.view(-1, group)
            bound = 7 if group == 32 else 127
            scales = rows.abs().amax(1, keepdim=True)/bound
            codes = (rows/scales).round().to(torch.int8)
            w = (codes.float()*scales).view(shape)
            packed = codes if dtype == "INT8" else (codes[:, ::2] & 15) | (codes[:, 1::2] << 4)
            state[key] = dict(dtype=dtype, data=binary(packed), scales=binary(scales))
        return w

    def norm(x, path):
        scale = weight(path+".weight", (h,), .12, 1)
        if clip:
            return F.layer_norm(x, (h,), scale, weight(path+".bias", (h,), .05), 1e-5)
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True)+1e-6) * scale

    def linear(x, path, width, bias=False):
        k = x.shape[-1]
        w = weight(path+".weight", (width, k), .55/k**.5)
        return F.linear(x, w, weight(path+".bias", (width,), .04) if clip or bias else None)

    if clip:
        # Compact provider returns already selected token rows, including repeated EOS.
        unique, inv = ids.unique(return_inverse=True)
        x = weight("selected", (len(unique), h), .25)[inv]
        x += weight("embeddings.position_embedding.weight", (length, h), .1)
    else:
        x = weight("embed_tokens.weight", (100, h), .25)[ids]
    phase = torch.outer(torch.arange(length), 1/(1e6**(torch.arange(0, d, 2)/d)))
    allowed = torch.ones(length, length, dtype=torch.bool).tril() & mask[:, None, None, :]
    for layer in range(layers):
        prefix = ("encoder.layers." if clip else "layers.")+str(layer)+"."
        a = norm(x, "layer_norm1" if clip else "input_layernorm")

        def project(name, n):
            y = linear(a, "self_attn."+name+"_proj", n*d, True).view(2, length, n, d).transpose(1, 2)
            if not clip and name != "v":
                u, v = y.chunk(2, -1)
                y = torch.cat([u*phase.cos()-v*phase.sin(), v*phase.cos()+u*phase.sin()], -1)
            return y.repeat_interleave(heads//n, 1)

        q, k, v = project("q", heads), project("k", kv), project("v", kv)
        scores = (q @ k.transpose(-2, -1)/d**.5).masked_fill(~allowed, -torch.inf)
        y = (scores.softmax(-1) @ v).transpose(1, 2).reshape(2, length, h)
        x += linear(y, "self_attn.out_proj" if clip else "self_attn.o_proj", h)
        a = norm(x, "layer_norm2" if clip else "post_attention_layernorm")
        if clip:
            z = linear(a, "mlp.fc1", ff)
            x += linear(z*torch.sigmoid(1.702*z), "mlp.fc2", h)
        else:
            z = F.silu(linear(a, "mlp.gate_proj", ff))*linear(a, "mlp.up_proj", ff)
            x += linear(z, "mlp.down_proj", h)
    prefix = ""
    x = norm(x, "final_layer_norm" if clip else "norm")
    result = dict(clip=clip, dtype=dtype, state=state, ids=ids.flatten().tolist(),
                  mask=mask.int().flatten().tolist(), heads=heads, kvHeads=kv,
                  layers=layers, intermediateSize=ff)
    if clip:
        result.update(pooled=binary(x[torch.arange(2), ids.argmax(-1)]), unique=unique.tolist())
    result["hidden"] = binary(x if clip else x[:, crop:])
    return result


if __name__ == "__main__":
    print(json.dumps(token_cases()))
    for is_clip in (False, True):
        for fmt in ("FP32", "Q4_0", "FP16" if is_clip else "INT8"):
            print(json.dumps(tower(is_clip, fmt), separators=(",", ":")))
