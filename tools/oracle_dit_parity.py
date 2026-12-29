"""Deterministic CPU fixtures for the browser kernel parity tests."""
import argparse
import base64
import importlib.util
import json
from pathlib import Path
import sys
import types

import torch
import torch.nn.functional as F

torch.set_num_threads(4)
torch.manual_seed(173)
sys.dont_write_bytecode = True
from _tuner_path import tuner_root
root = tuner_root() / "src/musubi_tuner"
# Load only numerical modules, avoiding the trainer/checkpoint imports in __init__.
pkg = types.ModuleType("reference")
pkg.__path__ = [str(root / "kandinsky6")]
sys.modules[pkg.__name__] = pkg
from reference.rope import RoPE1D, RoPE3D
from reference.tensors import apply_rotary, apply_gate_sum, apply_scale_shift_norm, get_freqs


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


edm = load(root / "kandinsky6/runtime/core/components/mmaudio/ext/autoencoder/edm2_utils.py")
rand = torch.randn
def grad(y, inputs, upstream=None, **kwargs):
    # Scalar VJP avoids importing symbolic shape inference for fixed CPU tensors.
    loss = y if upstream is None else (y * upstream).sum()
    return torch.autograd.grad(loss, inputs, **kwargs)


def encode(tensor):
    data = tensor.detach().contiguous().numpy()
    return dict(dtype=str(data.dtype), data=base64.b64encode(data).decode("ascii"))


def emit(name, op, options, **expected):
    print(json.dumps(dict(name=name, op=op, options=options, expected=expected),
                     default=encode, separators=(",", ":")))


def linear():
    kernels = load(root / "modules/convrot_int8_kernels.py")
    m, k, n, r = 19, 128, 35, 7
    x = rand(m, k, requires_grad=True)
    a = (rand(r, k)*0.1).requires_grad_()
    bias, dy = rand(n), rand(m, n)
    h = kernels._build_hadamard(64)
    rotated = kernels._rotate_activation(x, h, 64)
    emit("regular FWHT", "hadamardTransform", dict(x=x, blockSize=64, regular=True), y=rotated)
    for name in ("FP32", "FP16", "INT8", "INT8 group", "ConvRot INT8", "Q4_0", "B=0"):
        dtype = {"INT8 group": "INT8", "B=0": "ConvRot INT8"}.get(name, name)
        options = dict(x=x, bias=bias, dy=dy, dtype=dtype, shape=[m,k,n], alpha=3.5, a=a)
        w = rand(n,k)*0.2
        if dtype.startswith("FP"):
            options["weight"] = w.half() if dtype == "FP16" else w
            w = options["weight"].float()
        else:
            q4 = dtype == "Q4_0"
            group = 32 if q4 or name == "INT8 group" else k
            if dtype == "ConvRot INT8":
                w = kernels._rotate_activation(w, h, 64)
            blocks = w.reshape(-1, group)
            peak = blocks.gather(1, blocks.abs().argmax(1, keepdim=True))
            scales = -peak/8 if q4 else peak.abs()/127
            q = (blocks/scales).round().clamp(-8 if q4 else -127, 7 if q4 else 127).to(torch.int8)
            w = (q.float()*scales).reshape(n,k)
            if q4:
                q = ((q[:,::2] & 15) | (q[:,1::2] << 4)).byte()
            options.update(weight=q, scales=scales, groupSize=group)
        b = (torch.zeros(n,r) if name == "B=0" else rand(n,r)*0.2).requires_grad_()
        options["b"] = b
        base = F.linear(rotated if dtype == "ConvRot INT8" else x,w,bias)
        lora = (x @ a.T @ b.T)*(options["alpha"]/r)
        dx, da, db = grad(lora, (x,a,b), dy)
        dx_base, = grad(base, x, dy, retain_graph=True)
        emit(name, "linear", options, y=base+lora, dx=dx_base+dx, dxLora=dx, da=da, db=db)


def kernels():
    linear()
    t = torch.tensor([0., 0.125, 99., 500., 1000.])
    args = torch.outer(t, get_freqs(256))
    emit("time", "timeEmbeddings", dict(x=t,width=512), y=torch.cat((args.cos(),args.sin()),1))
    pos = [torch.tensor([0,5,0]), torch.tensor([0,7]), torch.tensor([2,4,19])]
    grid = torch.cartesian_prod(*pos)
    video = RoPE3D((16,24,24))((3,2,3),pos,(1.,2.,2.)).reshape(-1,1,32,2,2)
    ids = torch.tensor([0,1,17,95,511])
    audio = RoPE1D(64,freqs_scaling=0.144)(ids)
    for name, table, opts in [
        ("video", video, dict(position=grid.flatten().tolist(),axesDims=[16,24,24],scaleFactor=[1,2,2])),
        ("audio", audio, dict(position=ids.tolist(),audioFreqsScaling=0.144))]:
        x = rand(len(table),1,64,requires_grad=True)
        y = apply_rotary(x,table)
        dy = rand(*x.shape)
        emit(name, "applyRoPE", dict(x=x,shape=x.shape,**opts), y=y)
        emit(name+" backward", "applyRoPE", dict(x=dy,shape=x.shape,backward=True,**opts),
             y=grad(y,x,dy)[0])
    x = rand(len(ids),128)
    phase = torch.outer(ids.float(), 1/(1e6**(torch.arange(64)/64))).repeat(1,2)
    y = x*phase.cos()+torch.cat((-x[:,64:],x[:,:64]),1)*phase.sin()
    emit("NeoX","applyRoPE",dict(x=x,shape=x.shape,position=ids.tolist(),neox=True), y=y)

    x = rand(2,7,64,requires_grad=True)
    dy = rand(*x.shape)
    w, b = [rand(64,requires_grad=True) for _ in range(2)]
    opts = dict(x=x,dy=dy,shape=x.shape)
    for name, params, y in [
        ("rmsnorm",dict(weight=w),F.rms_norm(x,(64,),w)),
        ("layernorm",dict(weight=w,bias=b),F.layer_norm(x,(64,),w,b)),
        ("layernorm",{},F.layer_norm(x,(64,))),
        ("pixelNorm1d",{},edm.normalize(x,dim=2))]:
        grads = grad(y,(x,*params.values()),dy)
        emit(name+(" affine" if params else ""),name,dict(**opts,**params),y=y,
             **dict(zip(("dx","dw","db"),grads)))
    z = rand(2,64,3,4,5)
    emit("groupnorm3d","groupnorm3d",dict(x=z,shape=z.shape,weight=w,bias=b),
         y=F.group_norm(z,32,w,b,1e-6))
    scale, shift = [rand(2,64,requires_grad=True) for _ in range(2)]
    y = apply_scale_shift_norm(lambda a:a,x,scale,shift)
    dx, ds, db = grad(y,(x,scale,shift),dy)
    emit("AdaLN","adaln", dict(**opts,scale=scale,shift=shift),y=y,dx=dx,dscale=ds,dshift=db)
    branch = rand(*x.shape,requires_grad=True)
    y = apply_gate_sum(x,branch,scale)
    dx, ds, db = grad(y,(x,scale,branch),dy)
    emit("gate","adaln",dict(**opts,y=branch,gate=scale),y=y,dx=dx,dgate=ds,dyBranch=db)
    for kind, y in dict(gelu=F.gelu(x),quick_gelu=x*torch.sigmoid(1.702*x),silu=F.silu(x),
                        swiglu=F.silu(x)*branch,mp_silu=edm.mp_silu(x),mp_sum=edm.mp_sum(x,branch,0.3)).items():
        grads = grad(y,(x,branch),dy,allow_unused=True)
        emit(kind,"activations",dict(**opts,b=branch,kind=kind,t=0.3),y=y,dx=grads[0],
             **({} if grads[1] is None else dict(db=grads[1])))
    target = rand(*x.shape)-rand(*x.shape)
    loss = F.mse_loss(x,target)
    emit("flow","flowMatchingLoss",dict(v=x,target=target),loss=loss,dv=grad(loss,x)[0])
    param, g, m, v = rand(513), rand(513), rand(513), rand(513).abs()
    opts = dict(param=param.clone(),grad=g,m=m.clone(),v=v.clone(),step=7,lr=0.003,
                beta1=0.85,beta2=0.99,eps=1e-8,weight_decay=0.05)
    torch.optim._functional.adamw([param],[g],[m],[v],[],[torch.tensor(6.)],
        foreach=False,amsgrad=False,maximize=False,**{k:opts[k] for k in ("lr","beta1","beta2","eps","weight_decay")})
    emit("AdamW","adamwStep",opts,param=param,m=m,v=v)


def attention():
    for d, length, nk, heads, kv in [(64,256,256,2,2),(64,512,287,1,1),(64,1024,1024,1,1),
                                     (64,2048,2048,1,1),(128,256,256,28,4),
                                     (512,256,256,1,1),(2048,256,256,1,1)]:
        shape = (1,heads,length,d)
        dy = rand(*shape)
        opts = dict(shape=shape,nk=nk,kvHeads=kv,dy=dy)
        mask = None
        if d == 2048:
            raw = rand(1,1,d,3,length,requires_grad=True)
            opts.update(qkv=raw)
            q,k,v = [a.transpose(-2,-1) for a in edm.normalize(raw,dim=2).unbind(3)]
        else:
            q = rand(*shape,requires_grad=True)
            k,v = [rand(1,kv,nk,d,requires_grad=True) for _ in range(2)]
            opts.update(q=q,k=k,v=v)
            i,j = torch.arange(length)[:,None],torch.arange(nk)[None,:]
            if d == 512:
                mask = i//16 >= j//16
                opts.update(frameSize=16)
            elif length <= 512:
                qm, km = (i%43 != 0), (j%17 != 0)
                mask = qm & km
                opts.update(queryMask=qm.byte(),keyMask=km.byte())
                if d == 128:
                    mask &= i >= j
                    opts.update(causal=True)
        y = F.scaled_dot_product_attention(q,k,v,attn_mask=mask,enable_gqa=heads!=kv)
        inputs = (q,k,v,raw) if d == 2048 else (q,k,v)
        grads = grad(y,inputs,dy)
        emit(f"D{d} {length}x{nk}", "attention",opts,y=y,
             **dict(zip(("dq","dk","dv","dqkv"),grads)))


@torch.no_grad()
def model(av, pi=False, lite=False):
    from reference.dit import DiffusionTransformer3D
    from reference.piflow_dit import PiFlowDiffusionTransformer3D

    torch.manual_seed(941 + int(av) + 2 * int(pi))
    cls = PiFlowDiffusionTransformer3D if pi else DiffusionTransformer3D
    d, a, t = (1792, 896, 512) if lite else (128, 64, 64)
    net = cls(model_dim=d, model_dim_a=a, time_dim=t, time_dim_a=t,
              in_text_dim=3584 if lite else 128, in_text_dim2=768 if lite else 64,
              in_audio_dim=40, out_audio_dim=40, out_visual_dim=16,
              num_text_blocks=2 if lite else 1, num_visual_blocks=32 if lite else 2,
              ff_dim=d*4, ff_dim_a=a*4, axes_dims=(16, 24, 24), axes_dims_a=(16, 24, 24),
              audio_freqs_scaling=.144, text_token_padding=True, attention_engine="sdpa",
              is_multimodal=av, ca_rope=True, cross_gates=True, fix_modulation=True,
              visual_token_type_num_embeddings=2, **({"n_grid": 10} if pi else {}))
    if not lite:
        # A unit-norm hidden state and a frozen narrow output head bound
        # reachable velocity magnitudes. Use well-conditioned readouts.
        for head in [net.out_layer] + ([net.audio_out_layer] if av else []):
            if not pi:
                torch.nn.init.orthogonal_(head.out_layer.weight, gain=1.6)
        net.visual_token_type_embeddings.weight.mul_(.03)
        # Default gates are all zero, which would hide errors in entire blocks.
        for module in net.modules():
            if type(module).__name__ == "Modulation":
                module.out_layer.reset_parameters()
                module.out_layer.weight.mul_(1.5)
    return net.eval().requires_grad_(False)


def targets(net):
    blocks = {"TransformerEncoderBlock", "TransformerDecoderBlock", "FusedTransformerDecoderBlock"}
    result = {}
    for path, block in net.named_modules():
        if type(block).__name__ in blocks:
            for name, layer in block.named_modules():
                full = path + "." + name
                if isinstance(layer, torch.nn.Linear) and "modulation" not in full and "out_layer.out_layer" not in full:
                    result[full] = layer
    return result


def keys(net):
    return sorted("lora_unet_" + p.replace(".", "_") + "." + suffix
                  for p in targets(net) for suffix in ("alpha", "lora_down.weight", "lora_up.weight"))


def inputs(net, tail):
    from reference.runtime.core.algo.denoise_loop import _build_video_input
    from reference.runtime.core.types import LatentBundle

    torch.manual_seed(305)
    v, a, text, pooled = rand(1, 2, 4, 4, 16), rand(1, 8, 40), rand(1, 5, 128), rand(1, 64)
    data = dict(video=v, text=text, pooled=pooled, time=613, videoShape=list(v.shape),
                unconditional=dict(text=rand(*text.shape), pooled=rand(*pooled.shape)))
    vr = net.visual_rope((2, 2, 2), [torch.arange(2)]*3, (1, 2, 2))
    first = None
    if tail:
        first = data["firstFrame"] = rand(1, 4, 4, 16)
        v = torch.cat((v, first[:, None]), 1)
        vr = torch.cat((vr, vr[:1]))
    ids = torch.zeros(1, v.size(1), dtype=torch.long)
    ids[:, -1] = int(tail)
    ar = None
    if net.is_multimodal:
        data["audio"] = a
        ar = net.audio_rope(torch.arange(8))
        tr = [net.video_text_rope(torch.arange(5)), net.audio_text_rope(torch.arange(5))]
    else:
        a = None
        tr = net.text_rope(torch.arange(5))
    scheme = "tail_cond_first_frame" if tail else "pretrain"
    offsets = torch.tensor([0, v.size(1)])
    common = dict(visual_rope=vr, audio_rope=ar, text_rope=tr, visual_token_type_ids=ids)
    args = dict(x_video=_build_video_input(v, True, first, offsets, scheme), x_audio=a,
                text_embed=text, pooled_text_embed=pooled, time=torch.tensor([613.]), **common)
    loop = dict(bundle=LatentBundle(v.clone(), None if a is None else a.clone(), offsets,
                                   None if a is None else torch.tensor([0, 8])),
                dit=net, text_embeds=dict(text_embeds=text, pooled_embed=pooled),
                first_frames=first, visual_cond_scheme=scheme, scheduler_scale=5., **common)
    return data, args, loop


def outputs(y):
    return dict(video=y[0], audio=y[1]) if isinstance(y, tuple) else dict(video=y)


def gradients(net, args):
    layers = targets(net)
    pairs = {}
    handles = []
    for path, layer in layers.items():
        down = (rand(2, layer.in_features)*.04).requires_grad_()
        up = torch.zeros(layer.out_features, 2, requires_grad=True)
        pairs[path] = (down, up)
        handles.append(layer.register_forward_hook(
            lambda module, x, y, a=down, b=up: y + 2*F.linear(F.linear(x[0], a), b)))
    refs = []
    for zero in (True, False):
        if not zero:
            with torch.no_grad():
                for _, up in pairs.values():
                    up.normal_(std=.03)
        y = outputs(net(**args))
        loss = y["video"][:, :2].square().mean()
        if "audio" in y:
            loss = loss + y["audio"].square().mean()
        loss.backward()
        refs.append({p: dict(A=a.detach().clone(), B=b.detach().clone(), dA=a.grad, dB=b.grad)
                     for p, (a, b) in pairs.items()})
        for a, b in pairs.values():
            a.grad = b.grad = None
    for handle in handles:
        handle.remove()
    return refs


def fixtures(stage):
    from reference.runtime.core.algo.denoise_loop import denoise_loop
    from reference.runtime.core.algo.piflow_sampler import piflow_denoise_loop

    for av, pi in [(False, False), (True, False), (True, True)]:
        if pi and stage == "lora":
            continue
        net = model(av, pi)
        packet = dict(av=av, pi=pi, weights=net.state_dict(), cases=[])
        if stage != "lora":
            for tail in ([False, True] if av else [False]):
                data, args, loop = inputs(net, tail)
                forward = outputs(net(**args))
                null = data["unconditional"]
                if pi:
                    result = piflow_denoise_loop(**loop, num_steps=10)
                else:
                    result = denoise_loop(**loop, num_steps=3, guidance_weight=3.,
                                          null_text_embeds=dict(text_embeds=null["text"], pooled_embed=null["pooled"]),
                                          null_text_rope=args["text_rope"])
                sampled = dict(video=result.video[:, :2])
                if av:
                    sampled["audio"] = result.audio
                packet["cases"].append(dict(data=data, forward=forward, sampled=sampled))
        if not pi and stage != "dit":
            data, args, _ = inputs(net, av)
            packet.update(data=data, gradients=gradients(net, args))
            with torch.device("meta"):
                packet["keys"] = keys(model(av, lite=True))
        print(json.dumps(packet, default=encode, separators=(",", ":")), flush=True)


def verify(path):
    from safetensors.torch import load_file
    from unittest.mock import patch
    # lora.py references CLIPTextModel only in a type annotation. Keep the
    # unrelated Transformers/HF dependency stack out of this DiT-only process.
    annotations = types.ModuleType("transformers")
    annotations.CLIPTextModel = torch.nn.Module
    with patch.dict(sys.modules, transformers=annotations):
        from musubi_tuner.networks import lora_kandinsky6 as k6
    sd = load_file(path)
    net = model(True)
    if sorted(sd) != keys(net):
        raise ValueError("Incomplete or unexpected parity AV adapter keys")
    network = k6.create_arch_network_from_weights(1., sd, [], net)
    network.apply_to([], net, apply_text_encoder=False)
    report = network.load_state_dict(sd, strict=True)
    merged = model(True)
    inference = k6.create_arch_network_from_weights(1., sd, [], merged, for_inference=True)
    inference.merge_to([], merged, sd, dtype=torch.float32, device="cpu")
    _, args, _ = inputs(merged, True)
    with torch.no_grad():
        y = outputs(merged(**args))
        applied = outputs(net(**args))
        for name, value in y.items():
            torch.testing.assert_close(value, applied[name], atol=2e-5, rtol=2e-5)
    print(json.dumps(dict(missing=report.missing_keys, unexpected=report.unexpected_keys,
                          count=len(sd), merged=y), default=encode), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["kernels", "attention", "dit", "lora", "dit_lora"])
    parser.add_argument("--verify-lora-export")
    args = parser.parse_args()
    if args.stage in ("kernels", "attention"):
        {"kernels": kernels, "attention": attention}[args.stage]()
    else:
        torch.set_num_threads(1)
        sys.path.insert(0, str(root.parent))
        if args.stage:
            fixtures(args.stage)
        if args.verify_lora_export:
            if args.stage and input() != "ready":
                raise ValueError("Missing browser export")
            verify(args.verify_lora_export)
        elif not args.stage:
            parser.error("Provide --stage or --verify-lora-export")



