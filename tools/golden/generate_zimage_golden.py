"""Generate PyTorch reference golden fixtures for Z-Image-V6 (Qwen3-4B TE + FLUX.1 AE VAE).

Uses only Apache-2.0 transformers / diffusers reference implementations against the local
ComfyUI_Z-Image-V6 checkpoints. Output goes to tools/golden/zimage/.
"""

import json
import os
import numpy as np
import torch
from safetensors.torch import load_file
from transformers import Qwen3Config, Qwen3Model
from diffusers import AutoencoderKL

MODELS_ROOT = os.environ.get("MXENGINE_MODELS_ROOT", "")
if not MODELS_ROOT:
    raise SystemExit("Set MXENGINE_MODELS_ROOT to the directory containing ComfyUI_Z-Image-V6.")
ZIMAGE_MODELS = os.path.join(MODELS_ROOT, "ComfyUI_Z-Image-V6", "ComfyUI", "models")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "zimage")
os.makedirs(OUT_DIR, exist_ok=True)


def generate_qwen3_golden():
    path = os.path.join(ZIMAGE_MODELS, "text_encoders", "qwen_3_4b.safetensors")
    print(f"Loading Qwen3-4B from {path} ...")
    sd = load_file(path, device="cuda")
    # Strip leading 'model.' prefix for Qwen3Model
    clean = {k[6:] if k.startswith("model.") else k: v for k, v in sd.items()}
    cfg = Qwen3Config(
        vocab_size=151936,
        hidden_size=2560,
        intermediate_size=9728,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        max_position_embeddings=40960,
    )
    with torch.device("meta"):
        model = Qwen3Model(cfg)
    model.rotary_emb = type(model.rotary_emb)(config=cfg, device="cuda")
    missing, unexpected = model.load_state_dict(clean, strict=False, assign=True)
    model = model.eval()
    print(f"  Qwen3 load: missing={len(missing)}, unexpected={len(unexpected)}", flush=True)

    # Representative Qwen3 chat-formatted token IDs (12 tokens)
    token_ids = np.array([151644, 872, 198, 9707, 11, 1879, 0, 151645, 198, 151644, 77091, 198], dtype=np.int32)
    with torch.no_grad():
        inp = torch.from_numpy(token_ids).long().unsqueeze(0).to("cuda")
        out = model(input_ids=inp, output_hidden_states=True)
        h_penult = out.hidden_states[-2][0].float().cpu().numpy()

    np.savez(
        os.path.join(OUT_DIR, "qwen3_4b.npz"),
        token_ids=token_ids,
        hidden_penult=h_penult,
    )
    print(f"  Saved qwen3_4b.npz: shape={h_penult.shape}, absmax={np.abs(h_penult).max():.4f}")
    del model, sd, clean
    torch.cuda.empty_cache()


def generate_flux1_ae_golden():
    path = os.path.join(ZIMAGE_MODELS, "vae", "ae.safetensors")
    print(f"Loading FLUX.1 AE from {path} ...")
    # Use diffusers AutoencoderKL with FLUX.1 AE config
    from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
    from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint

    sd = load_file(path, device="cpu")
    config = {
        "in_channels": 3,
        "out_channels": 3,
        "down_block_types": ["DownEncoderBlock2D"] * 4,
        "up_block_types": ["UpDecoderBlock2D"] * 4,
        "block_out_channels": [128, 256, 512, 512],
        "layers_per_block": 2,
        "act_fn": "silu",
        "latent_channels": 16,
        "norm_num_groups": 32,
        "sample_size": 1024,
        "scaling_factor": 0.3611,
        "shift_factor": 0.1159,
        "use_quant_conv": False,
        "use_post_quant_conv": False,
    }
    vae = AutoencoderKL(**config).to(dtype=torch.float32)
    converted = convert_ldm_vae_checkpoint(sd, vae.config)
    missing, unexpected = vae.load_state_dict(converted, strict=False)
    print(f"  FLUX.1 AE load: missing={len(missing)}, unexpected={len(unexpected)}")
    vae = vae.to("cuda").eval()

    rng = np.random.default_rng(42)
    latent = rng.standard_normal((1, 16, 16, 16)).astype(np.float32) * 0.5
    with torch.no_grad():
        z = torch.from_numpy(latent).to("cuda")
        z_scaled = (z / 0.3611) + 0.1159
        img = vae.decode(z_scaled, return_dict=False)[0]
        img_rgb01 = ((img[0].clamp(-1.0, 1.0) + 1.0) * 0.5).permute(1, 2, 0).cpu().numpy()

    np.savez(
        os.path.join(OUT_DIR, "flux1_ae.npz"),
        latent=latent[0],
        image_nhwc=img_rgb01,
    )
    print(f"  Saved flux1_ae.npz: latent={latent[0].shape}, image={img_rgb01.shape}, mean={img_rgb01.mean():.4f}")


if __name__ == "__main__":
    generate_qwen3_golden()
    generate_flux1_ae_golden()
