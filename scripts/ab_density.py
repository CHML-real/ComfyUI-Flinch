"""A/B run for Flinch Density Guidance on a local ComfyUI (Wan 2.2 TI2V-5B text-to-video).

Queues the same prompt and seed with several quantiles (0.5 = off) through the
ComfyUI HTTP API, then measures each result:

* png_kb: mean PNG size per frame (detail proxy; the paper correlates log-density with PNG size)
* lap_var: mean variance of the Laplacian per frame (sharpness / high-frequency energy)
* frame_mae: mean absolute difference between consecutive frames. It includes real motion,
  so it is not a flicker measure by itself; compare arms of the same prompt and seed only.

Writes results.csv and a contact sheet (middle frame of each variant, left to right).

Usage (ComfyUI running, ComfyUI-Flinch installed):
    python scripts/ab_density.py --output-dir C:/ComfyUI/output --seeds 1 2 3
Model file names can be changed with --unet / --clip / --vae.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from PIL import Image


def workflow(a: argparse.Namespace, seed: int, variant: dict, prefix: str) -> dict:
    sampler_node = {
        "class_type": "FlinchDensityGuidance",
        "inputs": {
            "sampler": ["10", 0], "quantile": variant["quantile"], "scale": a.scale,
            "strength": variant.get("strength", 1.0), "sigma_start": 0.97, "sigma_stop": 0.3775,
            "per_frame": variant.get("per_frame", False), "normalize_noise": False, "save_log": True,
        },
    }
    if variant.get("prior") is not None:
        sampler_node = {
            "class_type": "FlinchPriorGuidance",
            "inputs": {"sampler": ["10", 0], "norm_quantile": variant["prior"], "scale": a.scale},
        }
    if variant.get("stochastic"):
        sampler_node = {
            "class_type": "FlinchStochasticDensitySampler",
            "inputs": {
                "quantile": variant["quantile"], "scale": a.scale, "strength": variant.get("strength", 1.0),
                "sigma_start": 0.97, "sigma_stop": 0.3775, "per_frame": variant.get("per_frame", False),
                "normalize_noise": False, "noise_strength": variant["noise"], "noise_sigma_hi": 0.9,
                "noise_sigma_lo": 0.4, "num_probes": 1, "fd_eta": 0.01,
            },
        }
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": a.unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": a.clip, "type": "wan"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": a.vae}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": a.prompt, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": a.negative, "clip": ["2", 0]}},
        "6": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": a.shift}},
        "7": {"class_type": "Wan22ImageToVideoLatent",
              "inputs": {"vae": ["3", 0], "width": a.width, "height": a.height, "length": a.length, "batch_size": 1}},
        "8": {"class_type": "CFGGuider",
              "inputs": {"model": ["6", 0], "positive": ["4", 0], "negative": ["5", 0], "cfg": a.cfg}},
        "9": {"class_type": "BasicScheduler",
              "inputs": {"model": ["6", 0], "scheduler": "simple", "steps": a.steps, "denoise": 1.0}},
        "10": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": a.sampler}},
        "11": sampler_node,
        "12": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "13": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["12", 0], "guider": ["8", 0], "sampler": ["11", 0],
                          "sigmas": ["9", 0], "latent_image": ["7", 0]}},
        "14": {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["3", 0]}},
        "15": {"class_type": "SaveImage", "inputs": {"images": ["14", 0], "filename_prefix": prefix}},
    }


def queue(server: str, wf: dict) -> str:
    body = json.dumps({"prompt": wf, "client_id": str(uuid.uuid4())}).encode()
    req = urllib.request.Request(f"{server}/prompt", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())["prompt_id"]


def wait(server: str, prompt_id: str, poll: float = 5.0) -> dict:
    while True:
        with urllib.request.urlopen(f"{server}/history/{prompt_id}") as r:
            hist = json.loads(r.read())
        if prompt_id in hist:
            status = hist[prompt_id].get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(json.dumps(status, indent=1)[:2000])
            return hist[prompt_id]
        time.sleep(poll)


def frames_of(output_dir: Path, history: dict) -> list[Path]:
    files = []
    for node_out in history["outputs"].values():
        for im in node_out.get("images", []):
            files.append(output_dir / im.get("subfolder", "") / im["filename"])
    return sorted(files)


def laplacian_var(g: np.ndarray) -> float:
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    return float(lap.var())


def metrics(paths: list[Path]) -> dict:
    sizes, laps, prev, flick = [], [], None, []
    for p in paths:
        im = Image.open(p).convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        sizes.append(buf.tell() / 1024)
        g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
        laps.append(laplacian_var(g))
        if prev is not None:
            flick.append(float(np.abs(g - prev).mean()))
        prev = g
    return {"frames": len(paths), "png_kb": float(np.mean(sizes)), "lap_var": float(np.mean(laps)),
            "frame_mae": float(np.mean(flick)) if flick else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="http://127.0.0.1:8188")
    ap.add_argument("--output-dir", required=True, type=Path, help="ComfyUI output folder")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--quantiles", type=float, nargs="+", default=[0.5, 0.4, 0.3, 0.6])
    ap.add_argument("--stochastic", action="store_true", help="also run the stochastic sampler (noise 0.3)")
    ap.add_argument("--prior-quantiles", type=float, nargs="*", default=[],
                    help="also run Prior Guidance arms (cost-free control); above 0.5 = larger noise norm")
    ap.add_argument("--scale", default="image_equivalent", choices=["image_equivalent", "paper_exact"])
    ap.add_argument("--prompt", default="A street musician plays violin in light rain at night, "
                    "neon reflections on wet pavement, close-up of hands and face, handheld camera")
    ap.add_argument("--negative", default="blurry, low quality, static, distorted hands")
    ap.add_argument("--unet", default="wan2.2_ti2v_5B_fp16.safetensors")
    ap.add_argument("--clip", default="umt5_xxl_fp8_e4m3fn_scaled.safetensors")
    ap.add_argument("--vae", default="wan2.2_vae.safetensors")
    ap.add_argument("--width", type=int, default=1280, help="TI2V-5B native size is 1280x704")
    ap.add_argument("--height", type=int, default=704)
    ap.add_argument("--length", type=int, default=49)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--shift", type=float, default=8.0)
    ap.add_argument("--sampler", default="euler")
    a = ap.parse_args()

    variants = [{"name": f"q{q:g}", "quantile": q} for q in a.quantiles]
    variants += [{"name": f"prior{p:g}", "quantile": 0.5, "prior": p} for p in a.prior_quantiles]
    if a.stochastic:
        variants += [{"name": f"sdg_q{q:g}", "quantile": q, "stochastic": True, "noise": 0.3} for q in a.quantiles]

    run = time.strftime("flinch_ab_%Y%m%d_%H%M%S")
    rows = []
    for seed in a.seeds:
        mids = []
        for v in variants:
            prefix = f"{run}/s{seed}_{v['name']}"
            t0 = time.time()
            hist = wait(a.server, queue(a.server, workflow(a, seed, v, prefix)))
            paths = frames_of(a.output_dir, hist)
            m = metrics(paths)
            rows.append({"seed": seed, "variant": v["name"], "scale": a.scale, "width": a.width,
                         "height": a.height, "length": a.length, "steps": a.steps, "cfg": a.cfg,
                         "seconds": round(time.time() - t0, 1), **m})
            print(rows[-1], flush=True)
            mids.append(Image.open(paths[len(paths) // 2]).convert("RGB"))
        w, h = mids[0].size
        sheet = Image.new("RGB", (w * len(mids), h))
        for i, im in enumerate(mids):
            sheet.paste(im, (i * w, 0))
        sheet.save(a.output_dir / run / f"sheet_s{seed}.png")

    out = a.output_dir / run / "results.csv"
    with out.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
