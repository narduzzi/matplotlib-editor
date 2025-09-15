"""
Utilities for working with Matplotlib rcParams (load/save/apply/reset)
plus helpers for custom font registration.
"""
from __future__ import annotations

import enum
import io
import json
import os
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Tuple

import matplotlib as mpl
from matplotlib import font_manager

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover - optional at runtime
    yaml = None

# ──────────────────────────────────────────────────────────────────────────────
# Core helpers
# ──────────────────────────────────────────────────────────────────────────────

def get_all_rcparams() -> Dict[str, Any]:
    return {k: mpl.rcParams[k] for k in mpl.rcParams.keys()}


def group_rcparams(params: Mapping[str, Any]) -> Dict[str, List[Tuple[str, Any]]]:
    groups: Dict[str, List[Tuple[str, Any]]] = {}
    for k, v in params.items():
        pfx = k.split(".")[0] if "." in k else "(misc)"
        groups.setdefault(pfx, []).append((k, v))
    return groups


def enum_to_str(val: Any) -> str:
    if isinstance(val, enum.Enum):
        return val.name.lower()
    return str(val).lower()


def normalize_value_for_rc(key: str, val: Any) -> Any:
    """Normalize a value prior to assigning into mpl.rcParams.
    - Enums → lowercase name
    - Numeric strings → cast to int/float
    - Otherwise unchanged
    """
    default = mpl.rcParamsDefault.get(key)
    if isinstance(default, enum.Enum):
        if isinstance(val, enum.Enum):
            return val.name.lower()
        return str(val).lower()
    if isinstance(val, str):
        try:
            if any(ch in val for ch in ".eE") and not any(c in val for c in "()[]{}"):  # float-ish
                return float(val)
            if val.isdigit():
                return int(val)
        except Exception:
            pass
    return val


def apply_overrides(overrides: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    applied: Dict[str, Any] = {}
    errors: List[str] = []
    for k, v in overrides.items():
        if v not in ["none", "None", None, ""]:
            try:
                mpl.rcParams[k] = v
                applied[k] = v
            except Exception as e:  # keep going
                print("----", e)
                errors.append(f"{k}: {e}")
    return applied, errors


def reset_to_defaults() -> None:
    mpl.rcParams.update(mpl.rcParamsDefault)


# ──────────────────────────────────────────────────────────────────────────────
# Import / Export
# ──────────────────────────────────────────────────────────────────────────────

def _load_mplstyle_text(text: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if ":" in s:
            k, v = s.split(":", 1)
            k = k.strip(); v = v.strip()
            # attempt to parse Python literal; fallback to raw string
            try:
                out[k] = eval(v, {"__builtins__": {}}, {})  # safe-ish literal context
            except Exception:
                out[k] = v
    return out


def load_theme(file_or_buffer) -> Dict[str, Any]:
    """Load a theme from JSON, YAML or .mplstyle.
    Accepts a file path string, bytes, a file-like object, or Streamlit Upload.
    """
    # detect bytes → buffer
    name = getattr(file_or_buffer, "name", "")
    data = None
    if hasattr(file_or_buffer, "read"):
        data = file_or_buffer.read()
    elif isinstance(file_or_buffer, (bytes, bytearray)):
        data = bytes(file_or_buffer)
    elif isinstance(file_or_buffer, str) and os.path.exists(file_or_buffer):
        with open(file_or_buffer, "rb") as f:
            data = f.read()
    else:
        raise ValueError("Unsupported input for load_theme")

    # guess by extension
    ext = os.path.splitext(name)[1].lower()
    text = data.decode("utf-8")

    if ext in (".json", ""):
        try:
            return json.loads(text)
        except Exception:
            pass  # maybe it's not json; try yaml/mplstyle flow
    if ext in (".yaml", ".yml") and yaml is not None:
        return yaml.safe_load(text)  # type: ignore
    if ext == ".mplstyle" or ":" in text:
        return _load_mplstyle_text(text)
    # if yaml module available, try YAML parse as fallback
    if yaml is not None:
        try:
            return yaml.safe_load(text)
        except Exception:
            pass
    # final try JSON
    return json.loads(text)


def export_theme_dict(params: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in params.keys():
        v = params[k]
        if isinstance(v, enum.Enum):
            out[k] = v.name.lower()
        elif isinstance(v, (list, tuple)):
            out[k] = list(v)
        else:
            try:
                json.dumps(v)
                out[k] = v
            except TypeError:
                out[k] = str(v)
    return out


def save_theme(data: Mapping[str, Any], path: str) -> None:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    elif ext in (".yaml", ".yml"):
        if yaml is None:
            raise RuntimeError("PyYAML not installed")
        with open(path, "w", encoding="utf-8") as f:  # type: ignore
            f.write(yaml.safe_dump(data, sort_keys=True, allow_unicode=True))
    elif ext == ".mplstyle":
        lines = []
        for k, v in data.items():
            if isinstance(v, list):
                v = tuple(v)
            lines.append(f"{k}: {v}")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    else:
        raise ValueError("Unsupported file extension for save_theme")


# ──────────────────────────────────────────────────────────────────────────────
# Colormaps
# ──────────────────────────────────────────────────────────────────────────────

def list_cmaps() -> List[str]:
    return sorted(mpl.colormaps)


# ──────────────────────────────────────────────────────────────────────────────
# Fonts
# ──────────────────────────────────────────────────────────────────────────────

def register_fonts(files: Iterable) -> List[str]:
    """Register uploaded font files (.ttf/.otf). Returns family names.

    Works with Streamlit's UploadedFile objects or generic file-like
    objects. Fonts are written to a temp directory and added to the
    Matplotlib font manager. The function returns a list of registered
    family names so users can set ``font.family`` accordingly.
    """
    registered: List[str] = []
    tmpdir = tempfile.mkdtemp(prefix="mpl_fonts_")
    for f in files:
        name = getattr(f, "name", "uploaded.ttf")
        data = f.read() if hasattr(f, "read") else f
        if not data:
            continue
        path = os.path.join(tmpdir, name)
        with open(path, "wb") as out:
            out.write(data)
        try:
            font_manager.fontManager.addfont(path)
            # extract family name
            prop = font_manager.FontProperties(fname=path)
            fam = prop.get_name()
            if fam:
                registered.append(fam)
        except Exception:
            continue
    # refresh cache
    font_manager._rebuild()
    return registered