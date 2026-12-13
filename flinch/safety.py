"""Checks run before guidance: model type and stateful patches (no ComfyUI imports).

See docs/dev/compatibility.md section 2 for why each patch is listed.
"""

from __future__ import annotations

from typing import Any


def _find_model_sampling(model: Any, depth: int = 4) -> Any | None:
    obj = model
    for _ in range(depth):
        ms = getattr(obj, "model_sampling", None)
        if ms is not None:
            return ms
        obj = getattr(obj, "inner_model", None)
        if obj is None:
            return None
    return None


def check_flow_model(model: Any) -> None:
    """Raise unless the model uses ComfyUI's CONST (rectified flow) with noise_scale 1.

    Models without a discoverable ``model_sampling`` (e.g. test doubles) are accepted.
    """
    ms = _find_model_sampling(model)
    if ms is None:
        return
    names = {c.__name__ for c in type(ms).__mro__}
    if "CONST" not in names:
        raise RuntimeError(
            "Flinch density guidance supports flow-matching models (ComfyUI CONST) only; "
            f"got {type(ms).__name__}."
        )
    scale = float(getattr(ms, "noise_scale", 1.0))
    if scale != 1.0:
        raise RuntimeError(f"noise_scale={scale} is not supported (needs 1.0).")


def _closure_values(fn: Any) -> dict[str, Any]:
    code = getattr(fn, "__code__", None)
    cells = getattr(fn, "__closure__", None)
    if code is None or cells is None:
        return {}
    out = {}
    for name, cell in zip(code.co_freevars, cells, strict=True):
        try:
            out[name] = cell.cell_contents
        except ValueError:
            continue
    return out


def find_stateful_patches(model_options: dict[str, Any]) -> list[str]:
    """Names of patches whose state would be corrupted by extra model calls."""
    found: list[str] = []
    to = model_options.get("transformer_options", {}) or {}
    if "easycache" in to:
        found.append("EasyCache/LazyCache")
    if any(k.startswith("magcache") or k == "enable_magcache" for k in to):
        found.append("MagCache")
    if "rel_l1_thresh" in to or "enable_teacache" in to or any("teacache" in k for k in to):
        found.append("TeaCache")
    wrappers = to.get("wrappers", {}) or {}
    for wtype, by_key in wrappers.items():
        for key in (by_key or {}):
            low = str(key).lower()
            if ("cache" in low) and "EasyCache/LazyCache" not in found:
                found.append(f"cache wrapper '{key}' ({wtype})")
    if "model_function_wrapper" in model_options:
        found.append("model_function_wrapper (MagCache/TeaCache style)")
    for fn in model_options.get("sampler_pre_cfg_function", []) or []:
        mod = getattr(fn, "__module__", "") or ""
        if "apg" in mod.lower():
            momentum = _closure_values(fn).get("momentum", None)
            if momentum is None or float(momentum) != 0.0:
                found.append("APG with momentum")
    return found
