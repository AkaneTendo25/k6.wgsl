# k6.wgsl

Kandinsky 6.0 Lite (3.18B) video-audio inference and LoRA training in WebGPU. Written in plain ES modules and WGSL compute shaders with no build step or external dependencies. A local loopback Node server reads Hugging Face `.safetensors` files on demand; weights are quantized on the GPU and cached in OPFS.

## Demos

### 1. Browser T2AV Inference

https://github.com/user-attachments/assets/3783fdaf-2ad2-4876-9a13-b8e36458c49b

Kandinsky 6.0 Lite 3.18B, 512×320, 121 frames (5.04 s), 10-step PiFlow, TAEHV previews, 7-tile HunyuanVideo 3D VAE, MMAudioVAE + BigVGAN-v2 44.1 kHz audio (3m 45s on an RTX 3090 in this recording; timelapse + 1× playback).

### 2. LoRA Training (17f video clips)

https://github.com/user-attachments/assets/4738445f-f559-4c66-9145-43b5569da9a7

3.18B LoRA training in Chrome: `rank=16`, 332 trainable modules out of 920 (video-only), 17-frame `.mp4` + `.txt` clips (`Q4_0`) on an RTX 3090. Demo shows a 30-step run in 7m 38s real time including clip caching; Before / After samples below were trained for 250 steps (12 clips, loss 0.2135 → 0.1249).

### 3. Before / After Samples (Neutral Prompts, Same Seed)

https://github.com/user-attachments/assets/b77804ea-1dff-4dfc-947e-9fde38e04670

Same neutral prompts, seed 42, 512×320 at 49 frames, INT8 (custom dimensions), 10-step PiFlow, 44.1 kHz audio.

| Scene | Before↔After `pixelMAE` | Base `adjMAE / firstLastMAE` | LoRA `α=48` `adjMAE / firstLastMAE` |
|---|---:|---:|---:|
| 1. Cat pouncing at a rolling red yarn ball | `59.45` | `6.29 / 36.47` | `10.57 / 47.33` |
| 2. Cat sniffing tea steam by rainy veranda | `72.06` | `2.87 / 11.90` | `5.04 / 35.11` |
| 3. Cat on sunlit kitchen stool with potted plants | `60.42` | `1.39 / 7.24` | `4.56 / 38.55` |

## Pipeline

The pipeline releases intermediate GPU resources between major stages to limit peak VRAM usage.

| Component | Model | Implementation |
|---|---|---|
| Text | `Qwen2.5-VL-7B` + `CLIP-L` | Streamed Q4 Qwen2.5-VL-7B (1 layer resident) + FP32 CLIP-L, JS Byte-Level BPE |
| DiT | `Kandinsky 6.0 Lite` (3.18B AV / 2.01B video) | `INT8` / `Q4_0`, fused AdaLN/RoPE/FlashAttn, Base CFG, 10-step `PiFlow`, TI2AV |
| Video VAE | `Live RGB` · `TAEHV` · `HunyuanVideo 3D VAE` | Animated step preview + tiled 3D causal encode/decode (7 full-frame temporal tiles for 512×320, 121f on capable f16 devices with 2 GiB buffers; spatial-tile fallback otherwise) |
| Audio | `MMAudioVAE` + `BigVGAN-v2` | 44.1 kHz mono WAV, 128-band Slaney log-mel spectrograms (2048-point FFT), WebM (`VP8` + `Opus`) |
| LoRA | `rank 16` (`920` modules in AV mode, `332` video-only) | Block-recompute backward + AdamW, multi-clip `.mp4`/`.k6cache` → `.safetensors` |

## Run

Use Node.js 22+ and desktop Chrome/Chromium with hardware WebGPU enabled (recommended VRAM: 8 GB for Fast, 12 GB for HQ). Download Diffusers-layout `Kandinsky-6.0-Lite` locally, optionally `Kandinsky-6.0-Lite-Distill` and `taehv.safetensors`:

```bash
node server.mjs --weights-dir /path/to/weights
```

Open the printed `http://127.0.0.1:<port>/` URL.

- Fast (`Q4_0`, `480×288`, `33f`), HQ (`INT8`, `640×384`, `49f`), or Image (`INT8`, `640×384`, `1f`). Quantized shards cache in OPFS per origin and precision.
- Switch to Train LoRA to train on multi-clip `.mp4` + `.txt` datasets, `.k6cache`, or the last generated clip. Export or attach `.safetensors`.

## Benchmarks (RTX 3090, Chrome 159)

Single runs. 10-step PiFlow, TAEHV previews, 24 fps, 44.1 kHz audio, OPFS-cached weights (`0` HTTP Range requests during DiT load, all WebGPU submits `< 150 ms`). Warm reuses the cached prompt; new prompt streams cached Qwen2.5-VL-7B layers from OPFS and loads CLIP-L / prompt token rows on demand. Total includes CPU frame processing (0.27–1.58 s) and minor overhead; columns are rounded independently.

| Preset | Text | DiT load | Sampling + preview | Video VAE | Audio + WebM | Total | Tracked GPU peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fast `Q4_0`, warm (480×288, 33f) | 0.2 s | 3.4 s | 28.2 s | 11.0 s | 2.6 s | 45.8 s | 5.29 GiB |
| HQ `INT8`, warm (640×384, 49f) | 0.1 s | 4.2 s | 82.2 s | 19.1 s | 1.9 s | 108.8 s | 8.87 GiB |
| Custom `INT8`, new prompt (512×320, 121f) | 10.3 s | 4.7 s | 159.6 s | 39.6 s | 3.1 s | 219.1 s | 10.87 GiB |

LoRA training (`Q4_0`, `rank=16`, `17f` clip, video-only: `332` trainable / `920` total modules): 4.56 s/step on an RTX 3090 (separate benchmark, mean of steps 2–3).

## Tests

```bash
# Offline browser & WebGPU suite (Node 22+ and Chrome only)
node --test --test-concurrency=1 \
  tests/00_smoke_harness.test.mjs \
  tests/01_storage_and_bench.test.mjs \
  tests/07_studio_ui_offline.test.mjs

# Full 68-test suite including PyTorch CPU parity oracles (requires Python, PyTorch, librosa==0.11.0, and kandinsky6-tuner)
K6_TUNER_DIR=/path/to/kandinsky6-tuner node --test --test-concurrency=1 tests/*.test.mjs
```

<details>
<summary>Repository layout</summary>

- `index.html`, `styles.css`, `server.mjs`: UI and loopback static/Range server.
- `src/shaders/`: 25 WGSL compute shaders (including `qmatmul_thin`, `qmatmul_warp`, `qmatmul_tiled`, `qmatmul_tiled_bwd`, `flash_attn_tiled`, `flash_attn_tiled_bwd`, `lora_grad`, `lora_projection`, `conv3d_vae`, `dit_fused`, `norms_adaln`, `rope`, `taehv_ops`, `audio_ops`, `text_encoder`, `quantize`, `hadamard`, and `adamw`).
- `src/dit/`: K6Lite DiT forward and LoRA backward passes, Base CFG & PiFlow samplers, LoRA adapter & trainer.
- `src/encoders/`, `src/tokenizers/`: Streamed `Qwen2.5-VL-7B`, `CLIP-L`, JS Byte-Level BPE.
- `src/vae/`: `HunyuanVae3D`, `TaehvDecoder`, `Live RGB`, `MMAudioVAE`, `BigVGANv2`, TDR-guarded GPU queues.
- `src/io/`: Chunked `.safetensors` reader (`File.slice` or HTTP Range), GPU quantizer, OPFS worker/store, WebM/MP4/WAV codecs.
- `src/studio/`: K6Lite inference and training.
- `tests/`, `tools/`: CDP tests and PyTorch parity oracles.

</details>

## License

[MIT](LICENSE)
