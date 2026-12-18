#!/usr/bin/env python
"""Generate ACE-Music-V1-Flash golden fixtures from the ComfyUI official implementation.

ADR-0005 (docs/adr/0005-c14-deviation-ace-music.md) permits using the GPL-3.0 ComfyUI
implementation as a black-box oracle for numerical alignment.  This script runs the
official implementation in a *separate* Python environment (development-time only, C-01)
and writes small, deterministic fixtures consumed by the .NET golden tests.

Usage:
    python tools/golden/generate_ace_golden.py \
        --comfyui-root D:/AI/ComfyUI_ACE-Music-V1-Flash/ComfyUI \
        --checkpoint  D:/AI/ComfyUI_ACE-Music-V1-Flash/ComfyUI/models/checkpoints/ace_music_v1_flash_int8_convrot.safetensors \
        --out tools/golden/ace

Determinism:
    * Tokenizer fixtures are exact.
    * LM fixtures use greedy sampling (temperature = 0) so the generated tokens are a
      deterministic function of the weights.  Stochastic sampling uses the CUDA Philox
      generator and is therefore not reproducible outside torch; only the greedy path is
      used as the alignment criterion (docs/model-spec/ace-music.md V-ACE-08).
    * DiT / VAE fixtures are pure functions of fixed inputs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------------------
# Fixture inputs (kept small so fixtures stay tiny, but exercising every code path)
# --------------------------------------------------------------------------------------

CAPTION = "A bright Japanese anime opening theme, J-pop meets J-rock hybrid, 172 BPM, 4/4, A major."
LYRICS = "[Verse 1]\nla la la\n\n[Chorus]\nna na na"

# A hand written plan: skips the LM plan stage so the conditioning fixture only depends on
# the music stage + prompt/lyric encoders.
FIXED_PLAN = (
    "<think>\n"
    "caption: A bright Japanese anime opening theme\n"
    "bpm: 172\n"
    "timesignature: 4/4\n"
    "keyscale: A major\n"
    "language: en\n"
    "duration: 1\n"
    "</think>"
)

DURATION = 1.0  # seconds -> 25 frames at 25 fps
SEED = 42


def stage_sampling(defaults, temperature: float = 0.0, keep_penalty: bool = True):
    """Replace temperature with 0 (greedy) while optionally keeping the repetition penalty."""
    if not keep_penalty:
        return defaults._replace(temperature=temperature, penalty_window=0, repetition_penalty=1.0)
    return defaults._replace(temperature=temperature)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfyui-root", default=r"D:/AI/ComfyUI_ACE-Music-V1-Flash/ComfyUI")
    ap.add_argument(
        "--checkpoint",
        default=r"D:/AI/ComfyUI_ACE-Music-V1-Flash/ComfyUI/models/checkpoints/ace_music_v1_flash_int8_convrot.safetensors",
    )
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "ace"))
    ap.add_argument(
        "--stages",
        default="tokenizer,lm,conditioning,dit,sampler,vae",
        help="Comma separated subset of: tokenizer,lm,conditioning,dit,sampler,vae",
    )
    ap.add_argument("--lm-steps", type=int, default=24)
    ap.add_argument("--ab3-steps", type=int, default=4)
    args = ap.parse_args()

    stages = set(s.strip() for s in args.stages.split(",") if s.strip())
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, os.path.abspath(args.comfyui_root))
    os.chdir(args.comfyui_root)

    t0 = time.time()
    import comfy.model_management as mm
    import comfy.ops
    import comfy.samplers
    import comfy.sample
    import comfy.sd
    from comfy.ldm.ace.music_flash import AceMusicFlashDiT

    print(f"[golden] importing comfy took {time.time() - t0:.1f}s")

    t0 = time.time()
    model, clip, vae, _ = comfy.sd.load_checkpoint_guess_config(
        args.checkpoint, output_vae=True, output_clip=True
    )
    print(f"[golden] loading checkpoint took {time.time() - t0:.1f}s")

    manifest: dict = {
        "schema": 1,
        "source": "ComfyUI official implementation (black-box oracle, ADR-0005)",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "checkpoint": os.path.basename(args.checkpoint),
        "inputs": {
            "caption": CAPTION,
            "lyrics": LYRICS,
            "plan": FIXED_PLAN,
            "duration": DURATION,
            "seed": SEED,
        },
        "stages": sorted(stages),
    }

    from comfy.text_encoders.ace_music_flash import (
        FRAMES_PER_SECOND,
        INSTRUCTION,
        MUSIC_START,
        SAMPLING_DEFAULTS,
        STOPS,
        StageSampling,
        THINK_END,
        VOCAB,
    )

    tok_wrapper = clip.tokenize(CAPTION, lyrics=LYRICS, duration=DURATION, seed=SEED, plan="")
    lm_tok = tok_wrapper["tokenizer"].lm
    dit_tok = tok_wrapper["tokenizer"].dit

    # ----------------------------------------------------------------------------------
    # 1. Tokenizer fixtures
    # ----------------------------------------------------------------------------------
    if "tokenizer" in stages:
        cases = []

        def add_case(name: str, caption: str, lyrics: str, duration: float, seed: int, plan: str, use_abc: bool, abc: str):
            tokens = clip.tokenize(
                caption, lyrics=lyrics, duration=duration, seed=seed, plan=plan, use_abc=use_abc, abc=abc
            )
            chat = tokens["chat"]
            cases.append(
                {
                    "name": name,
                    "caption": caption,
                    "lyrics": lyrics,
                    "duration": duration,
                    "seed": seed,
                    "plan": plan,
                    "use_abc": use_abc,
                    "abc": abc,
                    "chat": chat,
                    "lm_chat_ids": lm_tok.encode(chat, add_special_tokens=False).ids,
                    "lm_prefix_ids": lm_tok.encode(chat + plan + "\n<abc>\n", add_special_tokens=False).ids,
                }
            )

        add_case("default", CAPTION, LYRICS, DURATION, SEED, "", False, "")
        add_case("use_abc", CAPTION, LYRICS, 12.5, 7, FIXED_PLAN, True, "X:1\nK:C\n|C D E F|")
        add_case("abc_forces_use_abc", CAPTION, LYRICS, 3.0, 0, "", False, "X:1\nK:C\n")
        add_case("instrumental", "lofi piano", "  [intro]\n\n[outro]  ", 30.0, 123, "", False, "")
        add_case("unicode", "中文流行，女声", "你好\n世界", 8.0, 99, "", False, "")
        add_case("long_caption", "x" * 5000, "la", 4.0, 1, "", False, "")

        # DiT tokenizer: prompt / lyric strings produced by encode_token_weights
        prompt_text = (
            f"# Instruction\n{INSTRUCTION}\n\n# Caption\n{CAPTION}\n\n# Metas\n"
            f"- bpm: 172\n- timesignature: 4/4\n- keyscale: A major\n- duration: 1 seconds\n<|endoftext|>\n"
        )
        lyric_text = f"# Languages\nen\n\n# Lyric\n{LYRICS}<|endoftext|>\n"
        dit_cases = [
            {
                "name": "prompt",
                "text": prompt_text,
                "ids": dit_tok.encode(prompt_text, add_special_tokens=False).ids,
            },
            {
                "name": "lyric",
                "text": lyric_text,
                "ids": dit_tok.encode(lyric_text, add_special_tokens=False).ids,
            },
            {
                "name": "prompt_cjk",
                "text": "# Instruction\n" + INSTRUCTION + "\n\n# Caption\n中文流行，女声 172BPM\n<|endoftext|>\n",
                "ids": dit_tok.encode(
                    "# Instruction\n" + INSTRUCTION + "\n\n# Caption\n中文流行，女声 172BPM\n<|endoftext|>\n",
                    add_special_tokens=False,
                ).ids,
            },
        ]

        # Decode cases (ByteLevel + added tokens)
        decode_cases = []
        sample_ids = cases[0]["lm_prefix_ids"]
        decode_cases.append({"ids": sample_ids[:64], "skip_special_tokens": False, "text": lm_tok.decode(sample_ids[:64], skip_special_tokens=False)})
        decode_cases.append({"ids": sample_ids[:64], "skip_special_tokens": True, "text": lm_tok.decode(sample_ids[:64], skip_special_tokens=True)})
        think_ids = lm_tok.encode("hello <think> world </think> <|endoftext|> ok", add_special_tokens=False).ids
        decode_cases.append({"ids": think_ids, "skip_special_tokens": False, "text": lm_tok.decode(think_ids, skip_special_tokens=False)})
        decode_cases.append({"ids": think_ids, "skip_special_tokens": True, "text": lm_tok.decode(think_ids, skip_special_tokens=True)})
        music_ids = [MUSIC_START, MUSIC_START + 1, 248044, 248046]
        decode_cases.append({"ids": music_ids, "skip_special_tokens": False, "text": lm_tok.decode(music_ids, skip_special_tokens=False)})
        abc_ids = [lm_tok.encode("X:1\nK:C\n|C D E F|", add_special_tokens=False).ids[0], 248045, 248046]
        decode_cases.append({"ids": abc_ids, "skip_special_tokens": False, "text": lm_tok.decode(abc_ids, skip_special_tokens=False)})

        # Tokenizer special ids (for the C# side to assert constants)
        tok_fixture = {
            "constants": {
                "INSTRUCTION": INSTRUCTION,
                "MUSIC_START": MUSIC_START,
                "VOCAB": VOCAB,
                "STOPS": list(STOPS),
                "THINK_END": THINK_END,
                "FRAMES_PER_SECOND": FRAMES_PER_SECOND,
                "SAMPLING_DEFAULTS": {
                    k: list(v) for k, v in SAMPLING_DEFAULTS.items()
                },
            },
            "lm": {
                "vocab_size": lm_tok.get_vocab_size(),
                "cases": cases,
            },
            "dit": {"vocab_size": dit_tok.get_vocab_size(), "cases": dit_cases},
            "decode_cases": decode_cases,
        }
        (out_dir / "tokenizer.json").write_text(json.dumps(tok_fixture, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[golden] tokenizer: {len(cases)} lm cases, {len(dit_cases)} dit cases, {len(decode_cases)} decode cases")

    # ----------------------------------------------------------------------------------
    # 2. LM greedy fixtures (FlashLM.generate_stage, temperature = 0)
    # ----------------------------------------------------------------------------------
    if "lm" in stages or "conditioning" in stages or "plan" in stages:
        clip.load_model(tok_wrapper)
        device = clip.patcher.load_device
        clip.cond_stage_model.set_clip_options({"execution_device": device})
        lm = clip.cond_stage_model.lm
        lm_dtype = torch.bfloat16

        lm_arrays: dict[str, np.ndarray] = {}
        lm_cases: list[dict] = []

        def run_lm_case(name: str, prefix: str, stage: str, limit: int, sampling: StageSampling, capture_steps=(0, 1)):
            ids = lm_tok.encode(prefix, add_special_tokens=False).ids
            captured: dict[int, torch.Tensor] = {}
            orig_step = lm.step
            counter = {"i": 0}

            def wrapped_step(*a, **kw):
                out = orig_step(*a, **kw)
                i = counter["i"]
                counter["i"] += 1
                if i in capture_steps:
                    captured[i] = out.detach().clone()
                return out

            lm.step = wrapped_step
            try:
                with torch.no_grad():
                    tokens = lm.generate_stage(ids, limit, stage, SEED, device, lm_dtype, lm_tok, sampling)
            finally:
                lm.step = orig_step

            # Recompute logits from captured head_input exactly like generate_stage.sample().
            entry = {
                "name": name,
                "stage": stage,
                "limit": limit,
                "prefix_len": len(ids),
                "sampling": list(sampling),
                "tokens": [int(t) for t in tokens],
                "captured_steps": sorted(captured.keys()),
            }
            if stage == "music":
                head_ids = torch.cat((torch.tensor(STOPS, device=device), torch.arange(MUSIC_START, VOCAB, device=device)))
                head = lm.embed_tokens(head_ids, out_dtype=lm_dtype)
            else:
                head = None
            for step, head_input in captured.items():
                with torch.no_grad():
                    lm_arrays[f"{name}_head_input_{step}"] = head_input.float().cpu().numpy()
                    if stage == "music":
                        logits = F.linear(head_input, head).flatten()
                    else:
                        with comfy.ops.CastBiasWeightContext(lm.embed_tokens, head_input, offloadable=True) as (weight, _):
                            head_weight = weight[: STOPS[0]] if stage == "abc" else weight
                            logits = F.linear(head_input, head_weight).flatten()
                    lm_arrays[f"{name}_logits_{step}"] = logits.detach().float().cpu().numpy()
                # sanity: greedy decision must agree with the captured logits
                argmax = int(logits.argmax().item())
                if step == 0 and len(entry["tokens"]) > 0:
                    first = entry["tokens"][0]
                    mapped = int(head_ids[argmax]) if stage == "music" else argmax
                    # generate_stage returns music tokens normalized to [0, 32768) (code space).
                    expected = first + MUSIC_START if stage == "music" else first
                    assert mapped == expected, f"{name}: argmax {mapped} != generated first token {expected}"
            lm_cases.append(entry)
            print(f"[golden] lm case {name}: {len(entry['tokens'])} tokens, captured steps {sorted(captured.keys())}")
            return entry

        if "lm" in stages:
            chat = tok_wrapper["chat"]
            plan_sampling = stage_sampling(SAMPLING_DEFAULTS["plan"], 0.0, keep_penalty=False)
            abc_sampling = stage_sampling(SAMPLING_DEFAULTS["abc"], 0.0)
            music_sampling = stage_sampling(SAMPLING_DEFAULTS["music"], 0.0)
            run_lm_case("plan", chat, "plan", args.lm_steps, plan_sampling, capture_steps=(0, 1))
            run_lm_case(
                "abc", chat + FIXED_PLAN + "\n<abc>\n", "abc", args.lm_steps, abc_sampling, capture_steps=(0, 1)
            )
            run_lm_case(
                "music",
                chat + FIXED_PLAN + "\n\n",
                "music",
                max(8, args.lm_steps),
                music_sampling,
                capture_steps=(0, 1),
            )

            lm_fixture = {
                "cases": lm_cases,
                "note": "greedy (temperature=0); head_input is the final RMSNorm output [1,2048] bf16; logits are float32 casts of the bf16 matmul",
            }
            (out_dir / "lm.json").write_text(json.dumps(lm_fixture, indent=1), encoding="utf-8")
            np.savez_compressed(out_dir / "lm.npz", **lm_arrays)

    # ----------------------------------------------------------------------------------
    # 3. Conditioning fixture (encode_token_weights with a fixed plan, greedy music stage)
    # ----------------------------------------------------------------------------------
    if "conditioning" in stages:
        music_sampling = SAMPLING_DEFAULTS["music"]._replace(temperature=0.0)
        tokens = clip.tokenize(
            CAPTION,
            lyrics=LYRICS,
            duration=DURATION,
            seed=SEED,
            plan=FIXED_PLAN,
            use_abc=False,
            abc="",
            sampling={"music": music_sampling},
        )
        # Capture the FlashLM per-step head inputs during encode_token_weights (music stage)
        # so the .NET test can compare logits along the exact official token trajectory.
        lm = clip.cond_stage_model.lm
        captured_heads: list[np.ndarray] = []
        orig_step = lm.step

        def wrapped_step(*a, **kw):
            out = orig_step(*a, **kw)
            captured_heads.append(out.detach().float().cpu().numpy().reshape(-1))
            return out

        lm.step = wrapped_step
        t1 = time.time()
        try:
            with torch.no_grad():
                cond = clip.encode_from_tokens_scheduled(tokens)
        finally:
            lm.step = orig_step
        print(f"[golden] encode_token_weights took {time.time() - t1:.1f}s")
        prompt_hidden = cond[0][0]
        pooled = cond[0][1]
        lyrics_hidden = pooled["lyrics"]
        audio_codes = pooled["audio_codes"]
        dev = clip.patcher.load_device
        head_ids = torch.cat((torch.tensor(STOPS, device=dev), torch.arange(MUSIC_START, VOCAB, device=dev)))
        head = lm.embed_tokens(head_ids, out_dtype=torch.bfloat16)
        music_logits = []
        with torch.no_grad():
            for h in captured_heads:
                hi = torch.tensor(h, dtype=torch.bfloat16, device=dev)[None, None, :]
                music_logits.append(F.linear(hi, head).flatten().float().cpu().numpy())
        assert len(captured_heads) == int(audio_codes.shape[-1])
        print(
            "[golden] conditioning shapes:",
            tuple(prompt_hidden.shape),
            tuple(lyrics_hidden.shape),
            tuple(audio_codes.shape),
        )
        cond_fixture = {
            "caption": CAPTION,
            "lyrics": LYRICS,
            "plan": FIXED_PLAN,
            "duration": DURATION,
            "seed": SEED,
            "use_abc": False,
            "frames": int(audio_codes.shape[-1]),
            "prompt_len": int(prompt_hidden.shape[0]),
            "lyric_len": int(lyrics_hidden.shape[0]),
            "prompt_text": (
                f"# Instruction\n{INSTRUCTION}\n\n# Caption\n{CAPTION}\n\n# Metas\n"
                f"- bpm: 172\n- timesignature: 4/4\n- keyscale: A major\n- duration: 1 seconds\n<|endoftext|>\n"
            ),
            "lyric_text": f"# Languages\nen\n\n# Lyric\n{LYRICS}<|endoftext|>\n",
        }
        (out_dir / "conditioning.json").write_text(json.dumps(cond_fixture, ensure_ascii=False, indent=1), encoding="utf-8")
        np.savez_compressed(
            out_dir / "conditioning.npz",
            prompt_hidden=prompt_hidden.float().cpu().numpy(),
            lyrics_hidden=lyrics_hidden.float().cpu().numpy(),
            audio_codes=audio_codes.to(torch.int64).cpu().numpy(),
            prompt_ids=np.array(dit_tok.encode(cond_fixture["prompt_text"], add_special_tokens=False).ids, dtype=np.int32),
            lyric_ids=np.array(dit_tok.encode(cond_fixture["lyric_text"], add_special_tokens=False).ids, dtype=np.int32),
            music_head_input=np.stack(captured_heads).astype(np.float32),
            music_logits=np.stack(music_logits).astype(np.float32),
            music_tokens=audio_codes.to(torch.int64).cpu().numpy().reshape(-1),
            music_prefix_ids=np.array(
                tokens["tokenizer"].lm.encode(tokens["chat"] + FIXED_PLAN + "\n\n", add_special_tokens=False).ids,
                dtype=np.int32,
            ),
        )
    else:
        # Re-run a minimal conditioning so dit/sampler/vae fixtures have inputs.
        if stages & {"dit", "sampler", "vae"}:
            clip.load_model(tok_wrapper)
            clip.cond_stage_model.set_clip_options({"execution_device": clip.patcher.load_device})
            music_sampling = SAMPLING_DEFAULTS["music"]._replace(temperature=0.0)
            tokens = clip.tokenize(
                CAPTION,
                lyrics=LYRICS,
                duration=DURATION,
                seed=SEED,
                plan=FIXED_PLAN,
                use_abc=False,
                abc="",
                sampling={"music": music_sampling},
            )
            with torch.no_grad():
                cond = clip.encode_from_tokens_scheduled(tokens)
            prompt_hidden = cond[0][0]
            pooled = cond[0][1]
            lyrics_hidden = pooled["lyrics"]
            audio_codes = pooled["audio_codes"]

    # ----------------------------------------------------------------------------------
    # 4. DiT fixture: prepare() + single forward
    # ----------------------------------------------------------------------------------
    if "dit" in stages:
        mm.load_models_gpu([model])
        dit: AceMusicFlashDiT = model.model.diffusion_model
        dit_dtype = model.model_dtype()
        dev = model.load_device
        frames = int(audio_codes.shape[-1])
        prompt_dev = prompt_hidden.to(device=dev, dtype=dit_dtype)
        lyrics_dev = lyrics_hidden.to(device=dev, dtype=dit_dtype)
        codes_dev = audio_codes.to(device=dev)
        with torch.no_grad():
            text, fixed, music = dit.prepare(prompt_dev, lyrics_dev, codes_dev, frames)
        print("[golden] prepare shapes:", tuple(text.shape), tuple(fixed.shape), tuple(music.shape))

        gen = torch.Generator(device="cpu").manual_seed(SEED)
        x_cpu = torch.randn((1, 128, frames), generator=gen, dtype=torch.float32)
        # Deterministic timestep: last sigma of a 4 step simple schedule.
        model_sampling = model.get_model_object("model_sampling")
        sigmas = comfy.samplers.calculate_sigmas(model_sampling, "simple", 4)
        t_val = sigmas[0]
        x_in = x_cpu.to(device=dev, dtype=dit_dtype)
        t_in = torch.tensor([float(t_val)], device=dev, dtype=torch.float32)
        with torch.no_grad():
            dit_out = dit(x_in, t_in, context=text, fixed=fixed, music=music)
        print("[golden] dit out:", tuple(dit_out.shape), dit_out.dtype)

        np.savez_compressed(
            out_dir / "dit.npz",
            text=text.float().cpu().numpy(),
            fixed=fixed.float().cpu().numpy(),
            music=music.float().cpu().numpy(),
            x_in=x_cpu.numpy(),
            t=np.array([float(t_val)], dtype=np.float32),
            dit_out=dit_out.float().cpu().numpy(),
            sigmas_4=sigmas.float().cpu().numpy(),
        )
        (out_dir / "dit.json").write_text(
            json.dumps(
                {
                    "frames": frames,
                    "dtype": str(dit_dtype),
                    "x_shape": list(x_cpu.shape),
                    "x_seed": SEED,
                    "timestep": float(t_val),
                    "sigmas_4": [float(s) for s in sigmas.tolist()],
                    "shapes": {
                        "text": list(text.shape),
                        "fixed": list(fixed.shape),
                        "music": list(music.shape),
                        "dit_out": list(dit_out.shape),
                    },
                },
                indent=1,
            ),
            encoding="utf-8",
        )

    # ----------------------------------------------------------------------------------
    # 5. Sampler fixture: ab3 + simple through the official sample_custom path
    # ----------------------------------------------------------------------------------
    if "sampler" in stages:
        mm.load_models_gpu([model])
        frames = int(audio_codes.shape[-1])
        latent = torch.zeros((1, 128, frames), dtype=torch.float32)
        noise = comfy.sample.prepare_noise(latent, SEED)
        np.savez_compressed(out_dir / "noise.npz", noise=noise.float().cpu().numpy())
        sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", args.ab3_steps)
        log = []

        def unet_wrapper(model_function, params):
            out = model_function(params["input"], params["timestep"], **params["c"])
            log.append(
                {
                    "input": params["input"].detach().float().cpu().numpy(),
                    "timestep": params["timestep"].detach().float().cpu().numpy(),
                    "output": out.detach().float().cpu().numpy(),
                }
            )
            return out

        model.set_model_unet_function_wrapper(unet_wrapper)
        try:
            t1 = time.time()
            samples = comfy.sample.sample_custom(
                model,
                noise,
                1.0,
                comfy.samplers.sampler_object("ab3"),
                sigmas,
                cond,
                [],
                latent,
                seed=SEED,
            )
            print(f"[golden] ab3 sampling took {time.time() - t1:.1f}s, {len(log)} model evals")
        finally:
            model.set_model_unet_function_wrapper(None)

        arrays = {
            "noise": noise.float().cpu().numpy(),
            "sigmas": sigmas.float().cpu().numpy(),
            "samples": samples.float().cpu().numpy(),
        }
        for i, e in enumerate(log):
            arrays[f"eval_{i}_input"] = e["input"]
            arrays[f"eval_{i}_timestep"] = e["timestep"]
            arrays[f"eval_{i}_output"] = e["output"]
        np.savez_compressed(out_dir / "sampler.npz", **arrays)
        (out_dir / "sampler.json").write_text(
            json.dumps(
                {
                    "sampler": "ab3",
                    "scheduler": "simple",
                    "steps": args.ab3_steps,
                    "cfg": 1.0,
                    "seed": SEED,
                    "frames": frames,
                    "sigmas": [float(s) for s in sigmas.tolist()],
                    "evals": len(log),
                },
                indent=1,
            ),
            encoding="utf-8",
        )

    # ----------------------------------------------------------------------------------
    # 6. VAE fixture: decode(z) -> waveform
    # ----------------------------------------------------------------------------------
    if "vae" in stages:
        frames = 26  # even, short: 26 frames -> 49920 samples per channel
        gen = torch.Generator(device="cpu").manual_seed(SEED + 1)
        z_cpu = torch.randn((1, 128, frames), generator=gen, dtype=torch.float32)
        # Run the official VAE wrapper on CUDA.
        mm.load_models_gpu([vae.patcher])
        t1 = time.time()
        with torch.no_grad():
            audio = vae.decode(z_cpu)
        print(f"[golden] vae decode took {time.time() - t1:.1f}s -> {tuple(audio.shape)}")
        np.savez_compressed(
            out_dir / "vae.npz",
            z=z_cpu.numpy(),
            audio=audio.float().cpu().numpy(),
        )
        (out_dir / "vae.json").write_text(
            json.dumps(
                {
                    "frames": frames,
                    "z_seed": SEED + 1,
                    "z_shape": list(z_cpu.shape),
                    "audio_shape": list(audio.shape),
                    "sample_rate": 48000,
                    "samples_per_frame": 1920,
                },
                indent=1,
            ),
            encoding="utf-8",
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("[golden] wrote fixtures to", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
