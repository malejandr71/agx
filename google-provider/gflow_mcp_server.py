#!/usr/bin/env python3
"""Zero-dependency stdio MCP server for Google Flow (`gflow-cli`) + local ffmpeg editing.

Designed for T3 Code agents (Claude Code, Antigravity, Codex) acting as autonomous
AI Film Directors & Video Editors:
- Drives Nano Banana 3 (images/layers/upscale) & Gemini Omni 1.2 Flash / Veo 3.1 (video)
- Automatic multi-account profile discovery & credit-aware rotation across Google Flow accounts
- Local ffmpeg frame/contact-sheet extraction for visual self-critique & prompt iteration
- Local credit-free ffmpeg video assembly, trimming, crossfades, audio mixing, and captions
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

SERVER_INFO = {
    "name": "google-flow",
    "version": "2.2.1",
}

DEFAULT_PROTOCOL_VERSION = "2025-03-26"

PROFILE_PROPERTY = {
    "type": "string",
    "description": (
        "Google Flow profile name, or 'auto' (default) to automatically pick an "
        "authenticated profile with available credits and rotate on quota/rate-limit errors."
    ),
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "flow_accounts_status",
        "description": (
            "List all Google Flow profiles configured in T3 Code and gflow-cli, their sign-in "
            "status, emails, and current Google Flow credit balances (spends 0 credits)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "include_credits": {
                    "type": "boolean",
                    "description": "Query live Flow credit balances for signed-in profiles (default true).",
                },
            },
        },
    },
    {
        "name": "flow_login",
        "description": (
            "Open a Chrome window for one-time interactive Google Flow sign-in on a profile. "
            "Use when a profile is not authenticated or its session was revoked."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "profile": {"type": "string", "description": "Profile name to sign in."},
                "account": {"type": "string", "description": "Optional Google email to assert during sign-in."},
                "browser": {
                    "type": "string",
                    "enum": ["auto", "chrome", "internal"],
                    "description": "Browser strategy (default 'auto': uses Chrome if installed, otherwise Playwright Chromium).",
                },
            },
            "required": ["profile"],
        },
    },
    {
        "name": "flow_models",
        "description": (
            "Query live/cached Google Flow image and video models, aliases, aspect ratios, durations, "
            "and reference image caps available to a profile (spends 0 credits)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "profile": PROFILE_PROPERTY,
                "refresh": {
                    "type": "boolean",
                    "description": "Bypass 24h cache and query Flow's live model catalog for this account (default false).",
                },
            },
        },
    },
    {
        "name": "flow_generate_image",
        "description": (
            "Generate or edit images via Google Flow using any model available on the account "
            "(Nano Banana 3 default up to 14 refs, Nano Banana 2.1, Nano Banana Pro, Nano Banana 2 Lite, Imagen 4). "
            "Supports all 14 aspect ratios, thinking_level, character reference_entities, optional automatic 2K/4K upscale, "
            "and automatic multi-account rotation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Detailed image generation or editing prompt."},
                "model": {
                    "type": "string",
                    "description": "Image model alias (default 'nano3' = Nano Banana 3; also 'nano2.1', 'nano-pro', 'nano2-lite', 'imagen4', or any live Flow alias).",
                },
                "aspect": {
                    "type": "string",
                    "enum": ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9", "3:2", "2:3", "4:5", "5:4", "4:1", "1:4", "8:1", "1:8"],
                    "description": "Aspect ratio (default '16:9').",
                },
                "count": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 4,
                    "description": "Number of images to generate (1-4, default 1).",
                },
                "upscale": {
                    "type": "string",
                    "enum": ["1k", "2k", "4k"],
                    "description": "Target output resolution: '1k' (native), '2k' (auto-upscale to 2K), or '4k' (auto-upscale to 4K Ultra). Default '1k'.",
                },
                "thinking_level": {
                    "type": "string",
                    "enum": ["low", "medium", "high"],
                    "description": "Optional image thinking level in Flow's settings pane.",
                },
                "refs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional local reference image paths or Flow media UUIDs for character/style consistency or i2i editing (up to 14 for nano3).",
                },
                "reference_entities": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional Flow CHARACTER entity IDs in the target project.",
                },
                "instruction": {"type": "string", "description": "Optional custom agent instruction (uses --ui-mode agentic)."},
                "ui_mode": {"type": "string", "enum": ["auto", "classic", "agentic"], "description": "Optional Flow UI mode."},
                "out_dir": {"type": "string", "description": "Directory to save generated PNGs."},
                "out_file": {"type": "string", "description": "Explicit output PNG file path (when count=1)."},
                "project": {"type": "string", "description": "Optional existing Flow project ID."},
                "project_name": {"type": "string", "description": "Optional title when creating a fresh Flow project."},
                "profile": PROFILE_PROPERTY,
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "flow_image_layers",
        "description": "Split a generated or local image into aligned background + transparent RGBA PNG layers using Google Flow (Nano Banana 3 Image Extract).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image": {"type": "string", "description": "Local image path or Flow media UUID."},
                "prompt": {"type": "string", "description": "Optional guidance describing which layers to separate."},
                "project": {"type": "string", "description": "Optional existing Flow project ID."},
                "out_dir": {"type": "string", "description": "Directory to save RGBA layer PNGs."},
                "profile": PROFILE_PROPERTY,
            },
            "required": ["image"],
        },
    },
    {
        "name": "flow_image_svg",
        "description": "Generate a structured layered SVG on Google Flow from a prompt and optional base/reference images.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "SVG design or layer decomposition prompt."},
                "aspect": {"type": "string", "enum": ["16:9", "9:16", "1:1", "4:3", "3:4"], "description": "Target SVG aspect ratio."},
                "image": {"type": "string", "description": "Optional base image (local path or Flow media UUID)."},
                "refs": {"type": "array", "items": {"type": "string"}, "description": "Optional additional reference images (up to 14 combined)."},
                "embed": {"type": "boolean", "description": "Inline layer PNG/JPEG bytes as base64 data URIs inside the SVG (default false)."},
                "project": {"type": "string", "description": "Optional existing Flow project ID."},
                "out_dir": {"type": "string", "description": "Directory to save the layered SVG and companion rasters."},
                "profile": PROFILE_PROPERTY,
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "flow_image_upscale",
        "description": "Upscale a Google Flow generated image to 2K or 4K (Ultra) and save it locally.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "media_id": {"type": "string", "description": "Flow media UUID of the image to upscale."},
                "scale": {"type": "string", "enum": ["2k", "4k"], "description": "Target resolution: '2k' or '4k' (default '2k')."},
                "resolution": {"type": "string", "enum": ["2k", "4k"], "description": "Alias for scale ('2k' or '4k')."},
                "project": {"type": "string", "description": "Optional Flow project ID owning the image."},
                "out_dir": {"type": "string", "description": "Directory to save the upscaled PNG."},
                "profile": PROFILE_PROPERTY,
            },
            "required": ["media_id"],
        },
    },
    {
        "name": "flow_generate_video",
        "description": (
            "Generate a video via Google Flow using any model available on the account "
            "(Gemini Omni 1.2 Flash 3-15s with audio & up to 7 refs, Veo 3.1 Lite / LP, etc.). "
            "Supports t2v, i2v (initial_frame/end_frame), r2v (refs/reference_entities), optional automatic "
            "upscaling (1080p/4k/720p/270p GIF), and multi-account rotation."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Cinematic video prompt (action, camera motion, lighting, dialogue/sound)."},
                "model": {
                    "type": "string",
                    "description": "Video model alias (default 'omni-1.2-flash'; also 'veo-lite', 'veo-lite-lp', or any live Flow video model alias).",
                },
                "aspect": {
                    "type": "string",
                    "enum": ["16:9", "9:16"],
                    "description": "Video aspect ratio (default '16:9').",
                },
                "duration": {
                    "type": "integer",
                    "minimum": 3,
                    "maximum": 15,
                    "description": "Optional clip length in seconds (3-15 for omni-1.2-flash; 4/6/8 for veo; omit for Flow's default).",
                },
                "resolution": {
                    "type": "string",
                    "enum": ["720p", "360p"],
                    "description": "Optional native video resolution for Omni models (omit for Flow's default).",
                },
                "upscale": {
                    "type": "string",
                    "enum": ["none", "1080p", "4k", "720p", "270p"],
                    "description": "Optional automatic post-generation upscale via Google Flow ('1080p', '4k', '720p', '270p' GIF, or 'none').",
                },
                "initial_frame": {"type": "string", "description": "Optional start frame local image path or Flow media UUID (i2v)."},
                "end_frame": {"type": "string", "description": "Optional end frame local image path or Flow media UUID (i2v interpolation)."},
                "refs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional reference image paths for character/prop/environment consistency (up to 7 for omni-1.2-flash).",
                },
                "reference_entities": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional Flow Character entity IDs for cross-scene identity consistency.",
                },
                "count": {"type": "integer", "minimum": 1, "maximum": 4, "description": "Number of variations (default 1)."},
                "ui_mode": {"type": "string", "enum": ["auto", "classic", "agentic"], "description": "Optional Flow UI mode."},
                "max_credits": {"type": "integer", "minimum": 0, "description": "Optional credit cap guard before submit."},
                "out_dir": {"type": "string", "description": "Directory to save generated .mp4."},
                "out_file": {"type": "string", "description": "Explicit output .mp4 file path."},
                "project": {"type": "string", "description": "Optional existing Flow project ID."},
                "project_name": {"type": "string", "description": "Optional title when creating a new Flow project."},
                "profile": PROFILE_PROPERTY,
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "flow_edit_video",
        "description": "Edit an existing local video file or Flow clip UUID with Gemini Omni (1.2 / 1.2 Flash), optional --ref images (up to 5), aspect, resolution, and project.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Local .mp4 path or Flow clip UUID."},
                "prompt": {"type": "string", "description": "Edit instruction prompt."},
                "refs": {"type": "array", "items": {"type": "string"}, "description": "Optional local reference image paths (up to 5, e.g. background/logo)."},
                "model": {"type": "string", "enum": ["omni-1.2", "omni-1.2-flash", "omni-flash"], "description": "Video edit model (default omni-1.2-flash)."},
                "aspect": {"type": "string", "enum": ["9:16", "16:9"], "description": "Optional aspect ratio for local video files."},
                "resolution": {"type": "string", "enum": ["360p", "720p"], "description": "Output resolution (default 720p)."},
                "project": {"type": "string", "description": "Optional existing Flow project ID."},
                "out_file": {"type": "string", "description": "Optional explicit output .mp4 path."},
                "out_dir": {"type": "string", "description": "Optional output directory."},
                "profile": PROFILE_PROPERTY,
            },
            "required": ["target", "prompt"],
        },
    },
    {
        "name": "flow_extend_video",
        "description": "Extend an existing Flow video clip or local video seamlessly with a continuation prompt, optional duration (3-10s), and up to 3 reference images.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "media_id": {"type": "string", "description": "Flow clip UUID or local .mp4 path to extend."},
                "prompt": {"type": "string", "description": "Continuation prompt."},
                "duration": {"type": "integer", "description": "Optional extension length in seconds (3-10)."},
                "refs": {"type": "array", "items": {"type": "string"}, "description": "Optional local reference image paths (up to 3)."},
                "project": {"type": "string", "description": "Optional existing Flow project ID."},
                "out_file": {"type": "string", "description": "Optional explicit output .mp4 path."},
                "out_dir": {"type": "string", "description": "Optional output directory."},
                "profile": PROFILE_PROPERTY,
            },
            "required": ["media_id", "prompt"],
        },
    },
    {
        "name": "flow_upscale_video",
        "description": "Upscale a Google Flow video clip to 1080p Full HD or 4K Ultra (or export 720p / 270p animated GIF).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "media_id": {"type": "string", "description": "Flow clip UUID."},
                "scale": {"type": "string", "enum": ["1080p", "4k", "720p", "270p"], "description": "Target quality: '1080p', '4k', '720p', or '270p' GIF (default '1080p')."},
                "resolution": {"type": "string", "enum": ["1080p", "4k", "720p", "270p"], "description": "Alias for scale."},
                "project": {"type": "string", "description": "Optional Flow project ID owning the clip."},
                "out_dir": {"type": "string", "description": "Directory to save upscaled video."},
                "profile": PROFILE_PROPERTY,
            },
            "required": ["media_id"],
        },
    },
    {
        "name": "flow_voice_tts",
        "description": "Synthesize speech from text into a local audio file via `gflow voice tts`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to synthesize."},
                "voice": {"type": "string", "description": "Optional voice preset name."},
                "out_file": {"type": "string", "description": "Optional output audio file path."},
            },
            "required": ["text"],
        },
    },
    {
        "name": "flow_data_list",
        "description": "List locally recorded Google Flow media generations (images and/or videos) with their media IDs and paths.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["all", "images", "videos"], "description": "Filter media type (default 'all')."},
                "profile": PROFILE_PROPERTY,
            },
        },
    },
    {
        "name": "flow_character_manage",
        "description": "Create or list Google Flow Character entities for consistent identity across multiple shots.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "create"], "description": "Action to perform."},
                "project": {"type": "string", "description": "Flow project ID."},
                "name": {"type": "string", "description": "Character name (for create)."},
                "face_prompt": {"type": "string", "description": "Detailed face description (for create)."},
                "body_prompt": {"type": "string", "description": "Detailed body/outfit description (for create)."},
                "profile": PROFILE_PROPERTY,
            },
            "required": ["action"],
        },
    },
    {
        "name": "flow_extract_frames",
        "description": (
            "Inspect a local video using ffprobe + ffmpeg: returns metadata (duration, resolution, fps, audio) "
            "and extracts evenly-spaced PNG keyframes plus a tiled contact-sheet PNG so you can visually "
            "inspect the clip with read_file to catch prompt/rendering errors before accepting it."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "video_path": {"type": "string", "description": "Absolute path to local video file."},
                "num_frames": {
                    "type": "integer",
                    "minimum": 2,
                    "maximum": 16,
                    "description": "Number of evenly-spaced frames to extract (default 6).",
                },
                "out_dir": {"type": "string", "description": "Optional directory to write inspection PNGs."},
            },
            "required": ["video_path"],
        },
    },
    {
        "name": "flow_edit_local_video",
        "description": (
            "Credit-free local video editing using ffmpeg: trim a clip, concatenate multiple clips "
            "(with optional crossfade), mix/replace background audio, burn SRT captions, resize, or change speed."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["trim", "concat", "add_audio", "captions", "speed", "resize"],
                    "description": "Editing operation to perform.",
                },
                "input_path": {"type": "string", "description": "Primary input video path (for trim, add_audio, captions, speed, resize)."},
                "inputs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ordered list of clip paths (for concat).",
                },
                "output_path": {"type": "string", "description": "Output .mp4 path."},
                "start_sec": {"type": "number", "description": "Start time in seconds (for trim)."},
                "end_sec": {"type": "number", "description": "End time in seconds (for trim)."},
                "crossfade_sec": {"type": "number", "description": "Crossfade duration in seconds between clips (for concat, default 0)."},
                "audio_path": {"type": "string", "description": "Audio file path (for add_audio)."},
                "audio_volume": {"type": "number", "description": "Added audio volume multiplier (default 0.35 when mixing, 1.0 when replacing)."},
                "replace_audio": {"type": "boolean", "description": "Replace existing audio instead of mixing (default false)."},
                "srt_path": {"type": "string", "description": "SubRip .srt file path (for captions)."},
                "speed_factor": {"type": "number", "description": "Playback speed factor e.g. 1.25 or 0.75 (for speed)."},
                "width": {"type": "integer", "description": "Target width in pixels (for resize, e.g. 1920)."},
                "height": {"type": "integer", "description": "Target height in pixels (for resize, e.g. 1080)."},
            },
            "required": ["operation", "output_path"],
        },
    },
    {
        "name": "flow_run_cli",
        "description": (
            "Run any advanced `gflow` CLI subcommand (e.g. movie, scene, audio, voice, download, "
            "project, media, doctor, video chain/assemble/transcribe) with optional automatic profile selection."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "args": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Arguments passed to `gflow` (without the leading 'gflow').",
                },
                "profile": PROFILE_PROPERTY,
                "cwd": {"type": "string", "description": "Optional working directory."},
                "timeout_sec": {"type": "integer", "description": "Timeout in seconds (default 600)."},
            },
            "required": ["args"],
        },
    },
]


def _find_bin(name: str) -> str | None:
    for candidate in (
        shutil.which(name),
        str(Path.home() / ".local" / "bin" / name),
        f"/usr/local/bin/{name}",
        f"/usr/bin/{name}",
    ):
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _env(*, for_login: bool = False) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("GFLOW_CLI_TELEMETRY", "0")
    if not for_login:
        # Keep all generation/upscale/edit calls invisible in the background (no popup browser window).
        env.setdefault("GFLOW_CLI_BROWSER_VISIBILITY", "headless")
    # Chromium puts SingletonSocket inside TMPDIR; Linux AF_UNIX sun_path is capped at 108 bytes.
    if len(env.get("TMPDIR", "")) > 40 and os.path.isdir("/tmp"):
        env["TMPDIR"] = "/tmp"
    local_bin = str(Path.home() / ".local" / "bin")
    if local_bin not in env.get("PATH", "").split(os.pathsep):
        env["PATH"] = f"{local_bin}{os.pathsep}{env.get('PATH', '')}"
    return env


def _parse_json_lenient(text: str) -> Any:
    s = (text or "").strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        for ch in ("{", "["):
            idx = s.find(ch)
            if idx != -1:
                try:
                    return json.loads(s[idx:])
                except json.JSONDecodeError:
                    pass
    return None


def _t3_flow_instances() -> list[dict[str, Any]]:
    t3_home = Path(os.environ.get("T3CODE_HOME") or (Path.home() / ".t3"))
    settings_path = t3_home / "userdata" / "settings.json"
    if not settings_path.exists():
        return []
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    result: list[dict[str, Any]] = []
    for iid, inst in (data.get("providerInstances") or {}).items():
        if not isinstance(inst, dict) or inst.get("driver") != "googleFlow":
            continue
        if inst.get("enabled") is False:
            continue
        cfg = inst.get("config") if isinstance(inst.get("config"), dict) else {}
        raw_profile = str(cfg.get("profile") or iid).strip()
        profile = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw_profile).strip("-") or "default"
        result.append(
            {
                "instanceId": iid,
                "displayName": inst.get("displayName") or iid,
                "profile": profile,
                "email": (cfg.get("accountEmail") or "").strip() or None,
            }
        )
    return result


def _gflow_profiles(gflow_bin: str) -> list[dict[str, Any]]:
    try:
        proc = subprocess.run(
            [gflow_bin, "auth", "list", "--json"],
            capture_output=True,
            text=True,
            timeout=20,
            env=_env(),
        )
        parsed = _parse_json_lenient(proc.stdout)
        if isinstance(parsed, list):
            return [p for p in parsed if isinstance(p, dict)]
    except Exception:
        pass
    return []


def _gflow_credits_map(gflow_bin: str) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [gflow_bin, "credits", "list", "--json"],
            capture_output=True,
            text=True,
            timeout=45,
            env=_env(),
        )
        parsed = _parse_json_lenient(proc.stdout)
        out: dict[str, Any] = {}
        if isinstance(parsed, list):
            for entry in parsed:
                if isinstance(entry, dict):
                    name = str(entry.get("profile") or entry.get("name") or "").strip()
                    if name:
                        out[name] = entry
        elif isinstance(parsed, dict):
            if "profiles" in parsed and isinstance(parsed["profiles"], list):
                for entry in parsed["profiles"]:
                    if isinstance(entry, dict):
                        name = str(entry.get("profile") or entry.get("name") or "").strip()
                        if name:
                            out[name] = entry
            else:
                for k, v in parsed.items():
                    out[str(k)] = v
        return out
    except Exception:
        return {}


def _extract_credit_number(entry: Any) -> int:
    if isinstance(entry, (int, float)):
        return int(entry)
    if isinstance(entry, dict):
        for k in ("credits", "balance", "remaining", "total", "available"):
            val = entry.get(k)
            if isinstance(val, (int, float)):
                return int(val)
    return -1


def _profile_is_signed_in(item: dict[str, Any] | None) -> bool:
    if not isinstance(item, dict):
        return False
    if "cookies_present" in item:
        return bool(item["cookies_present"])
    return item.get("logged_in") is not False


def _profile_has_video_consent(profile_name: str) -> bool:
    """Fast local read-only check for Flow's recorded video upload consent key in a profile's LevelDB logs."""
    leveldb_dir = Path.home() / ".local" / "share" / "gflow-cli" / f"profile_{profile_name}" / "Default" / "Local Storage" / "leveldb"
    if not leveldb_dir.is_dir():
        return False
    marker = b"flow-video-upload-consent-dismissed"
    last_val: bool | None = None
    try:
        for fp in sorted(leveldb_dir.iterdir(), key=lambda p: p.stat().st_mtime):
            if not fp.is_file() or fp.suffix not in (".log", ".ldb"):
                continue
            data = fp.read_bytes()
            pos = 0
            while True:
                idx = data.find(marker, pos)
                if idx == -1:
                    break
                window = data[idx + len(marker) : idx + len(marker) + 32].lower()
                if b"true" in window:
                    last_val = True
                elif b"false" in window:
                    last_val = False
                pos = idx + len(marker)
    except OSError:
        return False
    return bool(last_val)


def _profile_credits_healthy(entry: Any) -> bool:
    if not isinstance(entry, dict):
        return True
    if entry.get("status") == "error" or entry.get("authenticated") is False:
        return False
    return True


def _candidate_profiles(gflow_bin: str, requested: str | None) -> list[str]:
    req = (requested or "auto").strip()
    saved = _gflow_profiles(gflow_bin)
    signed_in_names: list[str] = []
    for item in saved:
        name = str(item.get("name") or item.get("profile") or "").strip()
        if not name or not _profile_is_signed_in(item):
            continue
        signed_in_names.append(name)

    def _ranked_pool() -> list[str]:
        t3_order = [item["profile"] for item in _t3_flow_instances()]
        ordered: list[str] = [p for p in t3_order if p in signed_in_names]
        for p in signed_in_names:
            if p not in ordered:
                ordered.append(p)
        if len(ordered) > 1:
            credits_map = _gflow_credits_map(gflow_bin)
            ordered.sort(
                key=lambda p: (
                    1 if _profile_credits_healthy(credits_map.get(p)) else 0,
                    1 if (_profile_has_video_consent(p) and _extract_credit_number(credits_map.get(p)) != 0) else 0,
                    _extract_credit_number(credits_map.get(p)),
                ),
                reverse=True,
            )
        return ordered

    if not req or req.lower() == "auto":
        return _ranked_pool()

    # Support comma-separated priority lists e.g. "mego,auto" or "mego,bokl393,safeone"
    if "," in req:
        out: list[str] = []
        pool_cache: list[str] | None = None
        for part in [p.strip() for p in req.split(",") if p.strip()]:
            if part.lower() == "auto":
                if pool_cache is None:
                    pool_cache = _ranked_pool()
                for p in pool_cache:
                    if p not in out:
                        out.append(p)
            elif part not in out:
                out.append(part)
        return out

    return [req]


def _is_rotatable_error(stderr: str, stdout: str, rc: int) -> bool:
    if rc == 0:
        return False
    if rc in (23, 46):
        return True
    combined = f"{stderr}\n{stdout}".lower()
    triggers = (
        "insufficient credits",
        "not enough credits",
        "out of credits",
        "credit balance",
        "quota",
        "rate limit",
        "429",
        "not logged in",
        "expired",
        "unauthenticated",
        "session",
        "max_credits",
        "upload-consent-required",
        "uploadconsentrequirederror",
        "ui-selector-drift",
        "did not become visible within",
        "flowapperror",
        "transporttimeouterror",
        "timed out",
    )
    return any(t in combined for t in triggers)


def _extract_gflow_error_details(stderr: str, stdout: str, rc: int, profile: str) -> dict[str, Any]:
    """Preserve structured gflow error metadata (especially full remediation_hint) without truncating."""
    entry: dict[str, Any] = {
        "profile": profile,
        "returncode": rc,
        "stderr": (stderr or "").strip()[-2400:],
        "stdout": (stdout or "").strip()[-2400:],
    }
    err_obj: dict[str, Any] | None = None
    for blob in (stdout, stderr):
        parsed = _parse_json_lenient(blob)
        if isinstance(parsed, dict):
            if isinstance(parsed.get("error"), dict):
                err_obj = parsed["error"]
                break
            if any(k in parsed for k in ("remediation_hint", "next_action", "type", "title", "detail")):
                err_obj = parsed
                break
        for ln in reversed((blob or "").splitlines()):
            ln_s = ln.strip()
            if ln_s.startswith("{") and ln_s.endswith("}"):
                try:
                    j = json.loads(ln_s)
                    if isinstance(j, dict) and isinstance(j.get("error"), dict):
                        err_obj = j["error"]
                        break
                except Exception:
                    pass
        if err_obj:
            break

    if err_obj:
        for k in ("type", "title", "detail", "route", "next_action", "charged", "remediation_hint"):
            if err_obj.get(k) is not None:
                entry[k] = err_obj[k]

    combined = f"{entry.get('detail', '')}\n{entry.get('remediation_hint', '')}\n{entry.get('route', '')}\n{stderr}\n{stdout}".lower()
    if rc == 46 or "upload-consent-required" in combined or "uploadconsentrequirederror" in combined or "flow-upload-consent-dialog" in combined:
        is_image_consent = (
            "rights to use this image" in combined
            or "any image by hand" in combined
            or "batchexecute:maseq" in combined
        )
        consent_kind = "image" if is_image_consent else "video"
        entry["consent_kind"] = consent_kind
        if is_image_consent:
            entry["owner_action"] = (
                f"IMAGE upload consent is required once on Google account for profile '{profile}' "
                f"(NOTE: `gflow auth accept-upload-terms` ONLY covers VIDEO consent and will NOT clear IMAGE consent!). "
                f"Ask the account owner to run: `gflow auth open --profile {profile}`, open a project on flow.google.com, "
                f"manually upload any 1 image, and click Accept on the one-time 'rights to use this image' dialog."
            )
        else:
            entry["owner_action"] = (
                f"VIDEO upload consent is required once on gflow profile '{profile}'. "
                f"Ask the account owner to run in a terminal: `gflow auth accept-upload-terms --profile {profile}`"
            )
    return entry


def _run_with_rotation(
    gflow_bin: str,
    build_cmd: Any,
    requested_profile: str | None,
    timeout_sec: int = 600,
    cwd: str | None = None,
) -> dict[str, Any]:
    candidates = _candidate_profiles(gflow_bin, requested_profile)
    if not candidates:
        configured = [i["profile"] for i in _t3_flow_instances()]
        hint = (
            f" Configured T3 Google Flow profiles: {configured}."
            if configured
            else ""
        )
        return {
            "ok": False,
            "error": (
                "No signed-in Google Flow profiles found."
                f"{hint} Sign in via T3 Code Settings → Providers → Google Flow, "
                "or call flow_login(profile='...')."
            ),
        }

    req_norm = (requested_profile or "auto").strip().lower()
    can_rotate = (req_norm == "auto") or ("," in req_norm)

    attempts: list[dict[str, Any]] = []
    for idx, prof in enumerate(candidates):
        cmd = list(build_cmd(prof))
        if idx > 0 and "--project" in cmd:
            # A --project UUID belongs to the earlier profile; omit it on cross-account fallback so the new profile creates its own project.
            pidx = cmd.index("--project")
            del cmd[pidx : pidx + 2]

        proc = None
        for transient_try in range(2):
            try:
                proc = subprocess.run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    cwd=cwd,
                    env=_env(),
                )
            except subprocess.TimeoutExpired:
                attempts.append({"profile": prof, "returncode": -1, "error": f"Timed out after {timeout_sec}s"})
                proc = None
                break
            if proc.returncode == 0:
                break
            if transient_try == 0 and proc.returncode == 23 and "did not become visible within" in f"{proc.stderr}\n{proc.stdout}".lower():
                import time as _t
                _t.sleep(2.0)
                continue
            break

        if proc is None:
            if can_rotate and idx + 1 < len(candidates):
                continue
            break

        parsed = _parse_json_lenient(proc.stdout)
        if proc.returncode == 0:
            return {
                "ok": True,
                "profile": prof,
                "command": cmd,
                "result": parsed if parsed is not None else proc.stdout.strip(),
                "attempts": attempts + [{"profile": prof, "returncode": 0}],
            }

        attempts.append(_extract_gflow_error_details(proc.stderr or "", proc.stdout or "", proc.returncode, prof))
        if can_rotate and idx + 1 < len(candidates):
            if _is_rotatable_error(proc.stderr or "", proc.stdout or "", proc.returncode):
                continue
        break

    return {
        "ok": False,
        "error": f"Google Flow command failed after {len(attempts)} attempt(s).",
        "attempts": attempts,
    }


def _collect_new_files(out_dir: Path, before: set[Path], payload: Any) -> list[str]:
    files: list[str] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, str):
            p = os.path.expanduser(obj)
            if p.startswith("/") and os.path.isfile(p) and p not in files:
                files.append(p)
        elif isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    walk(payload)
    if out_dir.exists():
        for p in sorted(set(out_dir.glob("*")) - before, key=lambda x: x.stat().st_mtime):
            sp = str(p.resolve())
            if p.is_file() and sp not in files:
                files.append(sp)
    return files


def _handle_extract_frames(args: dict[str, Any]) -> dict[str, Any]:
    video_path = os.path.expanduser(str(args.get("video_path") or "")).strip()
    if not video_path or not os.path.isfile(video_path):
        return {"ok": False, "error": f"Video file not found: {video_path}"}
    ffmpeg = _find_bin("ffmpeg")
    ffprobe = _find_bin("ffprobe")
    if not ffmpeg or not ffprobe:
        return {"ok": False, "error": "ffmpeg/ffprobe not found in PATH."}

    num_frames = max(2, min(16, int(args.get("num_frames") or 6)))
    probe = subprocess.run(
        [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            video_path,
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    meta = _parse_json_lenient(probe.stdout) or {}
    fmt = meta.get("format") or {}
    duration = float(fmt.get("duration") or 0.0)
    streams = meta.get("streams") or []
    vstream = next((s for s in streams if s.get("codec_type") == "video"), {})
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    vpath = Path(video_path).resolve()
    out_dir = Path(os.path.expanduser(str(args.get("out_dir") or ""))).resolve() if args.get("out_dir") else (vpath.parent / f"{vpath.stem}_inspect")
    out_dir.mkdir(parents=True, exist_ok=True)

    frames: list[str] = []
    if duration > 0.1:
        timestamps = [
            round(duration * (i + 0.5) / num_frames, 3) for i in range(num_frames)
        ]
    else:
        timestamps = [0.0]

    for idx, ts in enumerate(timestamps, start=1):
        fp = out_dir / f"frame_{idx:02d}_{ts:.2f}s.png"
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-ss",
                str(ts),
                "-i",
                str(vpath),
                "-frames:v",
                "1",
                "-vf",
                "scale='min(960,iw)':-2",
                str(fp),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if fp.is_file():
            frames.append(str(fp))

    # Build a single tiled contact sheet for quick single-call visual inspection
    contact_sheet = out_dir / "contact_sheet.png"
    cols = 3 if num_frames >= 3 else num_frames
    rows = (len(frames) + cols - 1) // cols if frames else 1
    if frames:
        fps_rate = max(0.1, num_frames / max(duration, 0.5))
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-i",
                str(vpath),
                "-vf",
                f"fps={fps_rate:.4f},scale=480:-2,tile={cols}x{rows}",
                "-frames:v",
                "1",
                str(contact_sheet),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )

    return {
        "ok": True,
        "video_path": str(vpath),
        "duration_sec": round(duration, 3),
        "width": vstream.get("width"),
        "height": vstream.get("height"),
        "fps": vstream.get("r_frame_rate"),
        "video_codec": vstream.get("codec_name"),
        "has_audio": astream is not None,
        "audio_codec": astream.get("codec_name") if astream else None,
        "contact_sheet": str(contact_sheet) if contact_sheet.is_file() else None,
        "frames": frames,
        "tip": "Inspect contact_sheet (and any suspicious individual frames) with read_file to verify quality and continuity.",
    }


def _handle_edit_local_video(args: dict[str, Any]) -> dict[str, Any]:
    ffmpeg = _find_bin("ffmpeg")
    ffprobe = _find_bin("ffprobe")
    if not ffmpeg:
        return {"ok": False, "error": "ffmpeg not found in PATH."}

    op = str(args.get("operation") or "").strip()
    out_path = Path(os.path.expanduser(str(args.get("output_path") or ""))).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if op == "trim":
        inp = os.path.expanduser(str(args.get("input_path") or ""))
        if not os.path.isfile(inp):
            return {"ok": False, "error": f"Input file not found: {inp}"}
        cmd = [ffmpeg, "-y"]
        if args.get("start_sec") is not None:
            cmd.extend(["-ss", str(args["start_sec"])])
        cmd.extend(["-i", inp])
        if args.get("end_sec") is not None:
            start = float(args.get("start_sec") or 0.0)
            dur = max(0.05, float(args["end_sec"]) - start)
            cmd.extend(["-t", str(dur)])
        cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac", "-b:a", "192k", str(out_path)])

    elif op == "concat":
        inputs = [os.path.expanduser(str(p)) for p in (args.get("inputs") or [])]
        if len(inputs) < 2:
            return {"ok": False, "error": "concat requires at least 2 input paths."}
        for p in inputs:
            if not os.path.isfile(p):
                return {"ok": False, "error": f"Input clip not found: {p}"}

        xfade = float(args.get("crossfade_sec") or 0.0)
        if xfade > 0 and ffprobe:
            # Measure clip durations & check audio presence
            durations: list[float] = []
            has_audio_all = True
            for p in inputs:
                pr = subprocess.run(
                    [ffprobe, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", p],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                meta = _parse_json_lenient(pr.stdout) or {}
                durations.append(float((meta.get("format") or {}).get("duration") or 5.0))
                if not any(s.get("codec_type") == "audio" for s in (meta.get("streams") or [])):
                    has_audio_all = False

            cmd = [ffmpeg, "-y"]
            for p in inputs:
                cmd.extend(["-i", p])
            filter_parts: list[str] = []
            for i in range(len(inputs)):
                filter_parts.append(f"[{i}:v]fps=30,format=yuv420p,setsar=1[v{i}]")
            prev_v = "v0"
            offset = durations[0] - xfade
            for i in range(1, len(inputs)):
                nxt = f"vx{i}"
                filter_parts.append(f"[{prev_v}][v{i}]xfade=transition=fade:duration={xfade}:offset={max(0.1, offset):.3f}[{nxt}]")
                prev_v = nxt
                offset += durations[i] - xfade
            map_args = ["-map", f"[{prev_v}]"]
            if has_audio_all:
                prev_a = "0:a"
                for i in range(1, len(inputs)):
                    nxt_a = f"ax{i}"
                    filter_parts.append(f"[{prev_a}][{i}:a]acrossfade=d={xfade}[{nxt_a}]")
                    prev_a = nxt_a
                map_args.extend(["-map", f"[{prev_a}]"])
            cmd.extend(["-filter_complex", ";".join(filter_parts), *map_args, "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac", "-b:a", "192k", str(out_path)])
        else:
            list_file = out_path.with_suffix(".concat.txt")
            list_file.write_text(
                "\n".join(f"file '{os.path.abspath(p)}'" for p in inputs) + "\n",
                encoding="utf-8",
            )
            cmd = [
                ffmpeg,
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(list_file),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(out_path),
            ]

    elif op == "add_audio":
        inp = os.path.expanduser(str(args.get("input_path") or ""))
        aud = os.path.expanduser(str(args.get("audio_path") or ""))
        if not os.path.isfile(inp) or not os.path.isfile(aud):
            return {"ok": False, "error": f"Video or audio file missing: video={inp}, audio={aud}"}
        replace = bool(args.get("replace_audio"))
        vol = float(args.get("audio_volume") if args.get("audio_volume") is not None else (1.0 if replace else 0.35))
        if replace:
            cmd = [
                ffmpeg, "-y", "-i", inp, "-i", aud,
                "-map", "0:v:0", "-map", "1:a:0",
                "-filter:a", f"volume={vol}",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_path),
            ]
        else:
            cmd = [
                ffmpeg, "-y", "-i", inp, "-i", aud,
                "-filter_complex", f"[1:a]volume={vol}[bg];[0:a][bg]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                "-map", "0:v:0", "-map", "[aout]",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", str(out_path),
            ]

    elif op == "captions":
        inp = os.path.expanduser(str(args.get("input_path") or ""))
        srt = os.path.expanduser(str(args.get("srt_path") or ""))
        if not os.path.isfile(inp) or not os.path.isfile(srt):
            return {"ok": False, "error": f"Video or SRT missing: video={inp}, srt={srt}"}
        escaped_srt = srt.replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
        cmd = [
            ffmpeg, "-y", "-i", inp,
            "-vf", f"subtitles='{escaped_srt}'",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "copy", str(out_path),
        ]

    elif op == "speed":
        inp = os.path.expanduser(str(args.get("input_path") or ""))
        factor = max(0.25, min(4.0, float(args.get("speed_factor") or 1.0)))
        if not os.path.isfile(inp):
            return {"ok": False, "error": f"Input file not found: {inp}"}
        cmd = [
            ffmpeg, "-y", "-i", inp,
            "-filter_complex", f"[0:v]setpts={1.0 / factor:.4f}*PTS[v];[0:a]atempo={factor:.4f}[a]",
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac", str(out_path),
        ]

    elif op == "resize":
        inp = os.path.expanduser(str(args.get("input_path") or ""))
        w = int(args.get("width") or 1920)
        h = int(args.get("height") or 1080)
        if not os.path.isfile(inp):
            return {"ok": False, "error": f"Input file not found: {inp}"}
        cmd = [
            ffmpeg, "-y", "-i", inp,
            "-vf", f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "copy", str(out_path),
        ]
    else:
        return {"ok": False, "error": f"Unsupported operation: {op}"}

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        return {
            "ok": False,
            "error": f"ffmpeg failed (exit {proc.returncode})",
            "stderr": (proc.stderr or "").strip()[-1200:],
        }
    return {"ok": True, "operation": op, "output_path": str(out_path)}


def handle_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "flow_extract_frames":
        return _handle_extract_frames(args)
    if name == "flow_edit_local_video":
        return _handle_edit_local_video(args)

    gflow_bin = _find_bin("gflow")
    if not gflow_bin:
        return {
            "ok": False,
            "error": "gflow-cli is not installed. Run `uv tool install gflow-cli` (or `./scripts/t3code-fork/install-google-flow.sh`).",
        }

    if name == "flow_accounts_status":
        saved = _gflow_profiles(gflow_bin)
        t3_instances = _t3_flow_instances()
        include_credits = args.get("include_credits", True) is not False
        credits_map = _gflow_credits_map(gflow_bin) if (include_credits and saved) else {}
        saved_by_name = {
            str(p.get("name") or p.get("profile") or "").strip(): p for p in saved
        }
        accounts: list[dict[str, Any]] = []
        seen: set[str] = set()
        for inst in t3_instances:
            prof = inst["profile"]
            seen.add(prof)
            sp = saved_by_name.get(prof)
            accounts.append(
                {
                    "profile": prof,
                    "instanceId": inst["instanceId"],
                    "displayName": inst["displayName"],
                    "email": inst["email"] or (sp.get("google_account") or sp.get("email") if sp else None),
                    "signed_in": _profile_is_signed_in(sp),
                    "video_consent_accepted": _profile_has_video_consent(prof),
                    "credits": credits_map.get(prof),
                }
            )
        for prof, sp in saved_by_name.items():
            if prof and prof not in seen:
                accounts.append(
                    {
                        "profile": prof,
                        "instanceId": None,
                        "displayName": prof,
                        "email": sp.get("google_account") or sp.get("email") or sp.get("account"),
                        "signed_in": _profile_is_signed_in(sp),
                        "video_consent_accepted": _profile_has_video_consent(prof),
                        "credits": credits_map.get(prof),
                    }
                )
        return {
            "ok": True,
            "gflow_bin": gflow_bin,
            "signed_in_count": sum(1 for a in accounts if a["signed_in"]),
            "total_configured": len(accounts),
            "accounts": accounts,
        }

    if name == "flow_models":
        req_profile = str(args.get("profile") or "").strip()
        cmd = [gflow_bin, "models", "list", "--json"]
        if req_profile and req_profile.lower() != "auto":
            cmd.extend(["--profile", req_profile])
        else:
            cands = _candidate_profiles(gflow_bin, "auto")
            if cands:
                cmd.extend(["--profile", cands[0]])
        if args.get("refresh"):
            cmd.append("--refresh")
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, env=_env())
        parsed = _parse_json_lenient(proc.stdout)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "result": parsed if parsed is not None else proc.stdout.strip(),
            "stderr": (proc.stderr or "").strip()[-800:],
        }

    if name == "flow_login":
        profile = str(args.get("profile") or "").strip()
        if not profile:
            return {"ok": False, "error": "profile is required."}
        browser = str(args.get("browser") or "auto").strip()
        cmd = [gflow_bin, "auth", "login", "--profile", profile, "--browser", browser]
        if args.get("account"):
            cmd.extend(["--account", str(args["account"]).strip()])
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600, env=_env(for_login=True))
        return {
            "ok": proc.returncode == 0,
            "profile": profile,
            "returncode": proc.returncode,
            "stdout": (proc.stdout or "").strip()[-1000:],
            "stderr": (proc.stderr or "").strip()[-1000:],
        }

    if name == "flow_generate_image":
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            return {"ok": False, "error": "prompt is required."}
        model = str(args.get("model") or "nano3").strip()
        aspect = str(args.get("aspect") or "16:9").strip()
        count = int(args.get("count") or 1)
        upscale_scale = str(args.get("upscale") or "1k").strip().lower()
        out_dir = Path(os.path.expanduser(str(args.get("out_dir") or (Path.home() / "gflow-cli" / "images")))).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        before = set(out_dir.glob("*"))

        def build(prof: str) -> list[str]:
            cmd = [gflow_bin, "image", "gen", "--profile", prof, "--model", model, "--aspect", aspect, "-n", str(count), "--json"]
            if args.get("out_file") and count == 1:
                out_f = Path(os.path.expanduser(str(args["out_file"]))).resolve()
                out_f.parent.mkdir(parents=True, exist_ok=True)
                cmd.extend(["--out-file", str(out_f)])
            else:
                cmd.extend(["--out", str(out_dir)])
            if args.get("thinking_level"):
                cmd.extend(["--thinking-level", str(args["thinking_level"])])
            if args.get("project"):
                cmd.extend(["--project", str(args["project"])])
            if args.get("project_name"):
                cmd.extend(["--project-name", str(args["project_name"])])
            for ent in (args.get("reference_entities") or []):
                cmd.extend(["--reference-entity", str(ent)])
            if args.get("instruction"):
                cmd.extend(["--instruction", str(args["instruction"]), "--ui-mode", "agentic"])
            elif args.get("ui_mode"):
                cmd.extend(["--ui-mode", str(args["ui_mode"])])
            for ref in (args.get("refs") or []):
                ref_s = str(ref)
                cmd.extend(["--ref", os.path.expanduser(ref_s) if not re.fullmatch(r"[0-9a-fA-F-]{32,36}", ref_s) else ref_s])
            cmd.append(prompt)
            return cmd

        res = _run_with_rotation(gflow_bin, build, args.get("profile"))
        if res.get("ok"):
            res["files"] = _collect_new_files(out_dir, before, res.get("result"))
            if args.get("out_file") and os.path.isfile(os.path.expanduser(str(args["out_file"]))):
                p = str(Path(os.path.expanduser(str(args["out_file"]))).resolve())
                if p not in res["files"]:
                    res["files"].insert(0, p)
            # Optional automatic 2K / 4K upscale
            if upscale_scale in ("2k", "4k") and isinstance(res.get("result"), dict):
                prof_used = res.get("profile")
                proj_id = res["result"].get("project_id")
                upscaled_files: list[str] = []
                upscale_errors: list[str] = []
                for item in (res["result"].get("images") or []):
                    mid = item.get("media_name") if isinstance(item, dict) else None
                    if not mid:
                        continue
                    up_before = set(out_dir.glob("*"))
                    up_cmd = [gflow_bin, "image", "upscale", "--profile", str(prof_used), "--scale", upscale_scale, "--out", str(out_dir), "--json"]
                    if proj_id:
                        up_cmd.extend(["--project", str(proj_id)])
                    up_cmd.append(str(mid))
                    up_proc = subprocess.run(up_cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=600, env=_env())
                    up_parsed = _parse_json_lenient(up_proc.stdout)
                    if up_proc.returncode == 0:
                        upscaled_files.extend(_collect_new_files(out_dir, up_before, up_parsed))
                    else:
                        upscale_errors.append((up_proc.stderr or up_proc.stdout or "").strip()[-400:])
                if upscaled_files:
                    res["upscaled_files"] = upscaled_files
                if upscale_errors:
                    res["upscale_errors"] = upscale_errors
        return res

    if name == "flow_image_layers":
        image = os.path.expanduser(str(args.get("image") or "")).strip()
        out_dir = Path(os.path.expanduser(str(args.get("out_dir") or (Path.home() / "gflow-cli" / "layers")))).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        before = set(out_dir.glob("*"))

        def build(prof: str) -> list[str]:
            cmd = [gflow_bin, "image", "layers", "--profile", prof, "--out-dir", str(out_dir), "--json"]
            if args.get("prompt"):
                cmd.extend(["--prompt", str(args["prompt"])])
            if args.get("project"):
                cmd.extend(["--project", str(args["project"])])
            cmd.append(image)
            return cmd

        res = _run_with_rotation(gflow_bin, build, args.get("profile"))
        if res.get("ok"):
            res["files"] = _collect_new_files(out_dir, before, res.get("result"))
        return res

    if name == "flow_image_svg":
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            return {"ok": False, "error": "prompt is required."}
        out_dir = Path(os.path.expanduser(str(args.get("out_dir") or (Path.home() / "gflow-cli" / "svg")))).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        before = set(out_dir.glob("*"))

        def build(prof: str) -> list[str]:
            cmd = [gflow_bin, "image", "svg", "--profile", prof, "--out-dir", str(out_dir), "--json"]
            if args.get("aspect"):
                cmd.extend(["--aspect", str(args["aspect"])])
            if args.get("image"):
                cmd.extend(["--image", os.path.expanduser(str(args["image"]))])
            for ref in (args.get("refs") or []):
                cmd.extend(["--ref", os.path.expanduser(str(ref))])
            if args.get("embed"):
                cmd.append("--embed")
            if args.get("project"):
                cmd.extend(["--project", str(args["project"])])
            cmd.append(prompt)
            return cmd

        res = _run_with_rotation(gflow_bin, build, args.get("profile"))
        if res.get("ok"):
            res["files"] = _collect_new_files(out_dir, before, res.get("result"))
        return res

    if name == "flow_image_upscale":
        media_id = str(args.get("media_id") or "").strip()
        scale = str(args.get("scale") or args.get("resolution") or "2k").strip().lower()
        out_dir = Path(os.path.expanduser(str(args.get("out_dir") or (Path.home() / "gflow-cli" / "images")))).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        before = set(out_dir.glob("*"))

        def build(prof: str) -> list[str]:
            cmd = [gflow_bin, "image", "upscale", "--profile", prof, "--scale", scale, "--out", str(out_dir), "--json"]
            if args.get("project"):
                cmd.extend(["--project", str(args["project"])])
            cmd.append(media_id)
            return cmd

        res = _run_with_rotation(gflow_bin, build, args.get("profile"))
        if res.get("ok"):
            res["files"] = _collect_new_files(out_dir, before, res.get("result"))
        return res

    if name == "flow_generate_video":
        prompt = str(args.get("prompt") or "").strip()
        if not prompt:
            return {"ok": False, "error": "prompt is required."}
        model = str(args.get("model") or "omni-1.2-flash").strip()
        aspect = str(args.get("aspect") or "16:9").strip()
        duration = args.get("duration")
        resolution = args.get("resolution")
        upscale_scale = str(args.get("upscale") or "none").strip().lower()
        count = int(args.get("count") or 1)
        out_dir = Path(os.path.expanduser(str(args.get("out_dir") or (Path.home() / "gflow-cli" / "videos")))).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        before = set(out_dir.glob("*"))

        def build(prof: str) -> list[str]:
            cmd = [gflow_bin, "video", "gen", "--profile", prof, "--model", model, "--aspect", aspect, "--count", str(count), "--json"]
            if duration is not None:
                cmd.extend(["--duration", str(int(duration))])
            if resolution and model.startswith("omni"):
                cmd.extend(["--resolution", str(resolution)])
            if args.get("ui_mode"):
                cmd.extend(["--ui-mode", str(args["ui_mode"])])
            if args.get("max_credits") is not None:
                cmd.extend(["--max-credits", str(int(args["max_credits"]))])
            if args.get("out_file") and count == 1:
                out_f = Path(os.path.expanduser(str(args["out_file"]))).resolve()
                out_f.parent.mkdir(parents=True, exist_ok=True)
                cmd.extend(["--out-file", str(out_f)])
            else:
                cmd.extend(["--out-dir", str(out_dir)])
            if args.get("initial_frame"):
                cmd.extend(["--initial-frame", os.path.expanduser(str(args["initial_frame"]))])
            if args.get("end_frame"):
                cmd.extend(["--end-frame", os.path.expanduser(str(args["end_frame"]))])
            for ref in (args.get("refs") or []):
                cmd.extend(["--ref", os.path.expanduser(str(ref))])
            for ent in (args.get("reference_entities") or []):
                cmd.extend(["--reference-entity", str(ent)])
            if args.get("project"):
                cmd.extend(["--project", str(args["project"])])
            if args.get("project_name"):
                cmd.extend(["--project-name", str(args["project_name"])])
            cmd.append(prompt)
            return cmd

        res = _run_with_rotation(gflow_bin, build, args.get("profile"), timeout_sec=900)
        if res.get("ok"):
            res["files"] = _collect_new_files(out_dir, before, res.get("result"))
            if args.get("out_file") and os.path.isfile(os.path.expanduser(str(args["out_file"]))):
                p = str(Path(os.path.expanduser(str(args["out_file"]))).resolve())
                if p not in res["files"]:
                    res["files"].insert(0, p)
            if upscale_scale in ("1080p", "4k", "720p", "270p") and isinstance(res.get("result"), dict):
                prof_used = res.get("profile")
                proj_id = res["result"].get("project_id")
                mids = list(res["result"].get("media_ids") or [])
                if res["result"].get("media_id") and res["result"]["media_id"] not in mids:
                    mids.append(res["result"]["media_id"])
                upscaled_files: list[str] = []
                upscale_errors: list[str] = []
                for mid in mids:
                    up_before = set(out_dir.glob("*"))
                    up_cmd = [gflow_bin, "video", "upscale", "--profile", str(prof_used), "--scale", upscale_scale, "--out", str(out_dir), "--json"]
                    if proj_id:
                        up_cmd.extend(["--project", str(proj_id)])
                    up_cmd.append(str(mid))
                    up_proc = subprocess.run(up_cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=900, env=_env())
                    up_parsed = _parse_json_lenient(up_proc.stdout)
                    if up_proc.returncode == 0:
                        upscaled_files.extend(_collect_new_files(out_dir, up_before, up_parsed))
                    else:
                        upscale_errors.append((up_proc.stderr or up_proc.stdout or "").strip()[-400:])
                if upscaled_files:
                    res["upscaled_files"] = upscaled_files
                if upscale_errors:
                    res["upscale_errors"] = upscale_errors
        return res

    if name == "flow_edit_video":
        target = os.path.expanduser(str(args.get("target") or "")).strip()
        prompt = str(args.get("prompt") or "").strip()
        out_dir = Path(os.path.expanduser(str(args.get("out_dir") or (Path.home() / "gflow-cli" / "videos")))).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        before = set(out_dir.glob("*"))

        def build(prof: str) -> list[str]:
            cmd = [gflow_bin, "video", "edit", "--profile", prof, "--json"]
            if args.get("model"):
                cmd.extend(["--model", str(args["model"]).strip()])
            if args.get("aspect"):
                cmd.extend(["--aspect", str(args["aspect"]).strip()])
            if args.get("resolution"):
                cmd.extend(["--resolution", str(args["resolution"]).strip()])
            if args.get("project"):
                cmd.extend(["--project", str(args["project"]).strip()])
            for ref in (args.get("refs") or []):
                if ref:
                    cmd.extend(["--ref", os.path.expanduser(str(ref))])
            if args.get("out_file"):
                cmd.extend(["--out-file", os.path.expanduser(str(args["out_file"]))])
            else:
                cmd.extend(["--out-dir", str(out_dir)])
            cmd.extend([target, prompt])
            return cmd

        res = _run_with_rotation(gflow_bin, build, args.get("profile"), timeout_sec=900)
        if res.get("ok"):
            res["files"] = _collect_new_files(out_dir, before, res.get("result"))
        return res

    if name == "flow_extend_video":
        media_id = os.path.expanduser(str(args.get("media_id") or "")).strip()
        prompt = str(args.get("prompt") or "").strip()
        out_dir = Path(os.path.expanduser(str(args.get("out_dir") or (Path.home() / "gflow-cli" / "videos")))).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        before = set(out_dir.glob("*"))

        def build(prof: str) -> list[str]:
            cmd = [gflow_bin, "video", "extend", "--profile", prof, "--yes", "--json"]
            if args.get("duration") is not None:
                cmd.extend(["--duration", str(int(args["duration"]))])
            if args.get("project"):
                cmd.extend(["--project", str(args["project"]).strip()])
            for ref in (args.get("refs") or []):
                if ref:
                    cmd.extend(["--ref", os.path.expanduser(str(ref))])
            if args.get("out_file"):
                cmd.extend(["--out-file", os.path.expanduser(str(args["out_file"]))])
            else:
                cmd.extend(["--out-dir", str(out_dir)])
            cmd.extend([media_id, prompt])
            return cmd

        res = _run_with_rotation(gflow_bin, build, args.get("profile"), timeout_sec=900)
        if res.get("ok"):
            res["files"] = _collect_new_files(out_dir, before, res.get("result"))
        return res

    if name == "flow_upscale_video":
        media_id = str(args.get("media_id") or "").strip()
        scale = str(args.get("scale") or args.get("resolution") or "1080p").strip().lower()
        out_dir = Path(os.path.expanduser(str(args.get("out_dir") or (Path.home() / "gflow-cli" / "videos")))).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        before = set(out_dir.glob("*"))

        def build(prof: str) -> list[str]:
            cmd = [gflow_bin, "video", "upscale", "--profile", prof, "--scale", scale, "--out", str(out_dir), "--json"]
            if args.get("project"):
                cmd.extend(["--project", str(args["project"])])
            cmd.append(media_id)
            return cmd

        res = _run_with_rotation(gflow_bin, build, args.get("profile"), timeout_sec=900)
        if res.get("ok"):
            res["files"] = _collect_new_files(out_dir, before, res.get("result"))
        return res

    if name == "flow_voice_tts":
        text = str(args.get("text") or "").strip()
        if not text:
            return {"ok": False, "error": "text is required."}
        out_file = os.path.expanduser(str(args.get("out_file") or (Path.home() / "gflow-cli" / "audio" / "tts.mp3")))
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        cmd = [gflow_bin, "voice", "tts", "--out", out_file]
        if args.get("voice"):
            cmd.extend(["--voice", str(args["voice"])])
        cmd.append(text)
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=180, env=_env())
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "file": out_file if os.path.isfile(out_file) else None,
            "stdout": (proc.stdout or "").strip()[-800:],
            "stderr": (proc.stderr or "").strip()[-800:],
        }

    if name == "flow_data_list":
        kind = str(args.get("kind") or "all").strip().lower()
        cmd = [gflow_bin, "data", "list"]
        if kind in ("images", "videos"):
            cmd.append(kind)
        req_profile = str(args.get("profile") or "").strip()
        if req_profile and req_profile.lower() != "auto":
            cmd.extend(["--profile", req_profile])
        cmd.append("--json")
        proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, env=_env())
        parsed = _parse_json_lenient(proc.stdout)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "result": parsed if parsed is not None else proc.stdout.strip(),
            "stderr": (proc.stderr or "").strip()[-800:],
        }

    if name == "flow_character_manage":
        action = str(args.get("action") or "list").strip()

        def build(prof: str) -> list[str]:
            if action == "create":
                cmd = [gflow_bin, "character", "create", "--profile", prof, "--json"]
                if args.get("project"):
                    cmd.extend(["--project", str(args["project"])])
                if args.get("name"):
                    cmd.extend(["--name", str(args["name"])])
                if args.get("face_prompt"):
                    cmd.extend(["--face-prompt", str(args["face_prompt"])])
                if args.get("body_prompt"):
                    cmd.extend(["--body-prompt", str(args["body_prompt"])])
                return cmd
            cmd = [gflow_bin, "character", "list", "--profile", prof, "--json"]
            if args.get("project"):
                cmd.extend(["--project", str(args["project"])])
            return cmd

        return _run_with_rotation(gflow_bin, build, args.get("profile"))

    if name == "flow_run_cli":
        cli_args = [str(a) for a in (args.get("args") or [])]
        if not cli_args:
            return {"ok": False, "error": "args must be a non-empty list."}
        timeout_sec = int(args.get("timeout_sec") or 600)
        cwd = os.path.expanduser(str(args["cwd"])) if args.get("cwd") else None
        if args.get("profile"):
            def build(prof: str) -> list[str]:
                if "--profile" in cli_args:
                    return [gflow_bin, *cli_args]
                return [gflow_bin, *cli_args, "--profile", prof]
            return _run_with_rotation(gflow_bin, build, args.get("profile"), timeout_sec=timeout_sec, cwd=cwd)
        proc = subprocess.run([gflow_bin, *cli_args], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_sec, cwd=cwd, env=_env())
        parsed = _parse_json_lenient(proc.stdout)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "result": parsed if parsed is not None else proc.stdout.strip(),
            "stderr": (proc.stderr or "").strip()[-1200:],
        }

    return {"ok": False, "error": f"Unknown tool: {name}"}


def _write_msg(msg: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(msg, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            msg = json.loads(line)
            req_id = msg.get("id")
            method = msg.get("method")
            params = msg.get("params") or {}

            if method == "initialize":
                _write_msg(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION,
                            "capabilities": {"tools": {}},
                            "serverInfo": SERVER_INFO,
                        },
                    }
                )
            elif method == "notifications/initialized":
                continue
            elif method == "ping":
                if req_id is not None:
                    _write_msg({"jsonrpc": "2.0", "id": req_id, "result": {}})
            elif method == "tools/list":
                _write_msg({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}})
            elif method == "tools/call":
                tname = str(params.get("name") or "")
                targs = params.get("arguments") or {}
                out = handle_tool(tname, targs if isinstance(targs, dict) else {})
                is_err = not bool(out.get("ok", True))
                _write_msg(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False, indent=2)}],
                            "isError": is_err,
                        },
                    }
                )
            elif req_id is not None:
                _write_msg(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32601, "message": f"Method not found: {method}"},
                    }
                )
        except Exception as exc:
            if req_id is not None:
                _write_msg(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32603, "message": f"Internal error: {exc}"},
                    }
                )


if __name__ == "__main__":
    main()
