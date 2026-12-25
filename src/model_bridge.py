#!/usr/bin/env python3
"""agx 多协议模型选择器网关桥接层（OpenAI / Anthropic / Gemini 工具调用转译与客户端接入）。

职责：
1. 将 OpenAI (`/v1/models`, `/v1/chat/completions`, `/v1/responses`) 与 Anthropic (`/v1/messages`, `/v1/messages/count_tokens`)
   协议转换为 `agx` 上游 BG3 流式对话引擎，让主流 IDE 与 Agent CLI 可直接在 `/model` 或底部模型选择器中切换 `4 Carbon` / `4 Neon` / `4 Hydrogen`。
2. 提供带每轮随机隔离标签（nonce）的双向工具调用合成器（Tool-Call Synthesis），兼容 OpenAI `tool_calls`、
   OpenAI Responses `function_call`、Anthropic `tool_use` 与 Gemini/Vertex `functionCall`。
3. 提供 `agx connect`（模型选择器配置生成与非破坏性注入/回滚）与 `agx launch`（零污染单会话接管 `agy` / `claude` / `codex` / `opencode` 的 `/model`）。

依赖要求：仅使用 Python 3 标准库。
"""

from __future__ import annotations

import argparse
import base64
import copy
import json
import mimetypes
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

import agx_cli as ga


# 离线/冷启动回退预设目录（当已同步账号 otAQ7b `available_models` 时，优先按当前账号真实拥有的模型动态生成选择器条目）
SELECTOR_PRIMARY_MODELS: tuple[tuple[str, str, str, str], ...] = (
    ("gemini-4-carbon-max", "Gemini 4 Carbon · Deep Think (Max)", "4 Carbon with max Deep Think effort", "MODE_CATEGORY_ULTRA"),
    ("gemini-4-carbon", "Gemini 4 Carbon (High / Ultra)", "4 Carbon frontier architecture & reasoning model", "MODE_CATEGORY_ULTRA"),
    ("gemini-4-neon-xhigh", "Gemini 4 Neon · Extra High", "4 Neon coding flagship with Extra High reasoning", "MODE_CATEGORY_PRO"),
    ("gemini-4-neon", "Gemini 4 Neon (Pro)", "4 Neon high-speed coding & agentic model", "MODE_CATEGORY_PRO"),
    ("gemini-4-hydrogen", "Gemini 4 Hydrogen (Fast)", "4 Hydrogen low-latency execution model", "MODE_CATEGORY_FAST"),
    ("gemini-auto", "Gemini Auto", "Automatic Gemini Web routing", "MODE_CATEGORY_AUTO"),
)

# 跨生态客户端（Claude Code / Codex / OpenAI 兼容工具）模型家族 -> 抽象能力档位（flagship / coding / fast）
EXTERNAL_MODEL_TIER_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^claude-.*opus", re.IGNORECASE), "flagship"),
    (re.compile(r"^claude-.*sonnet", re.IGNORECASE), "coding"),
    (re.compile(r"^claude-.*haiku", re.IGNORECASE), "fast"),
    (re.compile(r"^(?:o1|o3|gpt-5)(?:$|[-_])", re.IGNORECASE), "flagship"),
    (re.compile(r"^gpt-4\.1-(?:mini|nano)", re.IGNORECASE), "fast"),
    (re.compile(r"^gpt-4o-mini", re.IGNORECASE), "fast"),
    (re.compile(r"^(?:gpt-4|o4-mini)", re.IGNORECASE), "coding"),
    (re.compile(r"^deepseek-reasoner", re.IGNORECASE), "flagship"),
    (re.compile(r"^deepseek-chat", re.IGNORECASE), "coding"),
)


def _selector_slug_from_display(display_name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", (display_name or "").strip().lower()).strip("-")
    if not cleaned:
        return ""
    return cleaned if cleaned.startswith("gemini-") else f"gemini-{cleaned}"


def build_account_selector_models(state: dict[str, Any] | None = None) -> list[tuple[str, str, str, str]]:
    """根据当前登录账号 `available_models` 动态生成模型选择器条目（非 Ultra 账号不强塞无法调用的 Ultra 条目）。"""
    st = state if isinstance(state, dict) else ga.load_state()
    avail = st.get("available_models") if isinstance(st, dict) else None
    if not isinstance(avail, list) or not avail:
        return list(SELECTOR_PRIMARY_MODELS)

    ucfg = ga._load_user_cfg()
    expose_presets = bool(((ucfg.get("gateway") or {}).get("expose_preset_aliases", True)))
    owned_cats = {
        str(r.get("mode_category") or "").strip()
        for r in avail
        if isinstance(r, dict) and str(r.get("mode_category") or "").strip()
    }
    items: list[tuple[str, str, str, str]] = []
    seen: set[str] = set()

    def _add(slug: str, disp: str, desc: str, cat: str) -> None:
        if slug and slug not in seen:
            seen.add(slug)
            items.append((slug, disp, desc, cat))

    cat_rank = {
        "MODE_CATEGORY_ULTRA": 0,
        "MODE_CATEGORY_PRO": 1,
        "MODE_CATEGORY_THINKING": 2,
        "MODE_CATEGORY_FAST_DYNAMIC_THINKING": 3,
        "MODE_CATEGORY_FLASH_PLUS": 4,
        "MODE_CATEGORY_FAST": 5,
        "MODE_CATEGORY_FLASH_LITE": 6,
        "MODE_CATEGORY_AUTO": 7,
    }
    sorted_avail = sorted(
        (r for r in avail if isinstance(r, dict)),
        key=lambda r: cat_rank.get(str(r.get("mode_category") or "").strip(), 6),
    )
    for rec in sorted_avail:
        raw_disp = ga.model_display_name_from_record(rec)
        slug = _selector_slug_from_display(raw_disp)
        if not slug:
            continue
        cat = str(rec.get("mode_category") or "").strip()
        desc = str(rec.get("description") or raw_disp).strip()
        prefixed_disp = raw_disp if raw_disp.lower().startswith("gemini") else f"Gemini {raw_disp}"
        if cat == "MODE_CATEGORY_ULTRA":
            _add(f"{slug}-max", f"{prefixed_disp} · Deep Think (Max)", f"{raw_disp} with max Deep Think effort", cat)
            _add(slug, f"{prefixed_disp} (Ultra)", desc, cat)
        elif cat in ("MODE_CATEGORY_PRO", "MODE_CATEGORY_THINKING", "MODE_CATEGORY_FAST_DYNAMIC_THINKING"):
            _add(f"{slug}-xhigh", f"{prefixed_disp} · Extra High", f"{raw_disp} with Extra High reasoning effort", cat)
            _add(slug, f"{prefixed_disp} (Pro)", desc, cat)
        elif cat in ("MODE_CATEGORY_FAST", "MODE_CATEGORY_FLASH_PLUS", "MODE_CATEGORY_FLASH_LITE"):
            _add(slug, f"{prefixed_disp} (Fast)", desc, cat)
        else:
            _add(slug, prefixed_disp, desc, cat)

    if expose_presets:
        for p_slug, p_disp, p_desc, p_cat in SELECTOR_PRIMARY_MODELS:
            if p_cat == "MODE_CATEGORY_AUTO" or (not owned_cats) or (p_cat in owned_cats):
                _add(p_slug, p_disp, p_desc, p_cat)

    return items or list(SELECTOR_PRIMARY_MODELS)


def resolve_tier_selector_slug(tier: str, state: dict[str, Any] | None = None) -> str:
    """将抽象档位（`flagship` / `coding` / `fast`）解析为当前账号配置或实时可用的最佳模型选择器 ID。"""
    norm_tier = (tier or "flagship").strip().lower()
    ucfg = ga._load_user_cfg()
    tm = ucfg.get("tier_mapping") if isinstance(ucfg.get("tier_mapping"), dict) else {}
    configured = str(tm.get(norm_tier) or "auto").strip()
    if configured and configured.lower() != "auto":
        return configured

    selector_items = build_account_selector_models(state)
    if norm_tier == "flagship":
        pref_cats = ("MODE_CATEGORY_ULTRA", "MODE_CATEGORY_PRO", "MODE_CATEGORY_THINKING", "MODE_CATEGORY_FAST_DYNAMIC_THINKING", "MODE_CATEGORY_FAST")
    elif norm_tier == "coding":
        pref_cats = ("MODE_CATEGORY_PRO", "MODE_CATEGORY_ULTRA", "MODE_CATEGORY_THINKING", "MODE_CATEGORY_FAST_DYNAMIC_THINKING", "MODE_CATEGORY_FAST")
    else:
        pref_cats = ("MODE_CATEGORY_FAST", "MODE_CATEGORY_FLASH_PLUS", "MODE_CATEGORY_FLASH_LITE", "MODE_CATEGORY_AUTO", "MODE_CATEGORY_PRO")

    for cat in pref_cats:
        for slug, _disp, _desc, item_cat in selector_items:
            if item_cat == cat:
                return slug
    return selector_items[0][0] if selector_items else "gemini-auto"

# 模型名末尾携带的可选思考档位后缀（仅当剥离后缀后仍是合法模型名时生效）
EFFORT_SUFFIX_RULES: tuple[tuple[str, str], ...] = (
    ("-deep-think", "max"),
    ("-xhigh", "max"),
    ("-max", "max"),
    ("-extended", "high"),
    ("-high", "high"),
    ("-medium", "medium"),
    ("-minimal", "low"),
    ("-standard", "low"),
    ("-low", "low"),
)


class ProtocolApiError(Exception):
    """按目标协议（openai / anthropic）格式化 HTTP 错误响应体。"""

    def __init__(
        self,
        protocol: str,
        http_code: int,
        error_type: str,
        message: str,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.protocol = protocol
        self.http_code = int(http_code)
        self.error_type = error_type
        self.message = message
        self.code = code

    def to_payload(self) -> dict[str, Any]:
        if self.protocol == "anthropic":
            return {
                "type": "error",
                "error": {
                    "type": self.error_type,
                    "message": self.message,
                },
            }
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "param": None,
                "code": self.code or self.error_type,
            }
        }


def map_http_code_to_error_type(protocol: str, http_code: int) -> str:
    if http_code == 400:
        return "invalid_request_error"
    if http_code == 401:
        return "authentication_error"
    if http_code == 403:
        return "permission_error"
    if http_code == 404:
        return "not_found_error"
    if http_code == 413:
        return "request_too_large" if protocol == "anthropic" else "invalid_request_error"
    if http_code == 429:
        return "rate_limit_error"
    return "api_error"


def strip_provider_prefix(raw_model: str) -> str:
    """剥离客户端可能冠上的 provider 前缀（如 `agx/gemini-4-carbon` 或 `models/gemini-4-carbon`）。"""
    m = (raw_model or "").strip().strip("/")
    for pfx in ("agx/", "agx-local/", "google/", "vertex_ai/", "vertex/", "openai/", "anthropic/", "models/"):
        if m.lower().startswith(pfx):
            m = m[len(pfx) :]
            break
    if "/models/" in m:
        m = m.rsplit("/models/", 1)[1]
    return m.strip()


def split_model_and_effort_suffix(
    raw_model: str,
    resolver_fn: Callable[[str], tuple[str, str, str]],
) -> tuple[str, str, str, str, str]:
    """解析带外部生态别名与思考强度后缀的模型标识。

    返回: `(bg3_model_arg, mode_id, canonical_selector_id, inferred_effort, base_canonical)`。
    """
    cleaned = strip_provider_prefix(raw_model)
    for pat, tier_name in EXTERNAL_MODEL_TIER_RULES:
        if pat.search(cleaned):
            cleaned = resolve_tier_selector_slug(tier_name)
            break

    low = re.sub(r"[\s_]+", "-", cleaned.lower())
    for suffix, eff in EFFORT_SUFFIX_RULES:
        if low.endswith(suffix) and len(low) > len(suffix):
            candidate_base = cleaned[: len(cleaned) - len(suffix)]
            try:
                bg3_model, mode_id, base_canonical = resolver_fn(candidate_base)
                selector_id = f"{base_canonical}{suffix}"
                return bg3_model, mode_id, selector_id, eff, base_canonical
            except Exception:  # noqa: BLE001
                continue

    bg3_model, mode_id, base_canonical = resolver_fn(cleaned)
    return bg3_model, mode_id, base_canonical, "", base_canonical


def build_unified_models_payload(
    vertex_models: list[dict[str, Any]],
    state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """生成同时兼容 OpenAI (`object: list`, `data: [...]`)、Anthropic (`data`, `has_more`) 与 Gemini (`models`) 的动态账号模型目录。"""
    created_ts = 1767225600  # 2026-01-01T00:00:00Z
    created_iso = "2026-01-01T00:00:00Z"
    data_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add_item(mid: str, display: str, desc: str) -> None:
        if not mid or mid in seen_ids:
            return
        seen_ids.add(mid)
        data_items.append({
            "id": mid,
            "object": "model",
            "type": "model",
            "created": created_ts,
            "created_at": created_iso,
            "owned_by": "agx",
            "display_name": display,
            "description": desc,
            "context_window": 1048576,
            "max_input_tokens": 1048576,
            "max_tokens": 65536,
            "max_output_tokens": 65536,
        })

    for slug, disp, desc, _cat in build_account_selector_models(state):
        _add_item(slug, disp, desc)

    for vm in vertex_models:
        slug = str(vm.get("baseModelId") or "").strip()
        disp = str(vm.get("displayName") or slug).strip()
        desc = str(vm.get("description") or disp).strip()
        _add_item(slug, disp, desc)

    first_id = data_items[0]["id"] if data_items else ""
    last_id = data_items[-1]["id"] if data_items else ""
    return {
        "object": "list",
        "data": data_items,
        "has_more": False,
        "first_id": first_id,
        "last_id": last_id,
        "models": vertex_models,
    }


# ==============================================================================
# 双向工具调用合成器（Per-Turn Nonce 隔离标签 + 增量流式拦截解析）
# ==============================================================================


def new_tool_call_nonce() -> str:
    """生成每轮独立的 8 位十六进制隔离标签后缀，防止源码字面量或外部文件内容误触发工具调用。"""
    return secrets.token_hex(4)


def make_tool_tags(nonce: str) -> tuple[str, str]:
    if not nonce:
        return "", ""
    return f"<agx_call_{nonce}>", f"</agx_call_{nonce}>"


def normalize_openai_tools(
    tools: Any,
    legacy_functions: Any = None,
    tool_choice: Any = None,
) -> tuple[list[dict[str, Any]], str, str]:
    """将 OpenAI Chat Completions / Responses API 的 `tools` 与 `tool_choice` 归一化。

    返回: `(canonical_tools, mode, forced_tool_name)`，其中 `mode` 为 `none` / `auto` / `required` / `forced`。
    """
    mode = "auto"
    forced_name = ""
    if isinstance(tool_choice, str):
        tc_low = tool_choice.strip().lower()
        if tc_low == "none":
            return [], "none", ""
        if tc_low in ("required", "any"):
            mode = "required"
    elif isinstance(tool_choice, dict):
        tc_type = str(tool_choice.get("type") or "").strip().lower()
        if tc_type == "none":
            return [], "none", ""
        if tc_type in ("required", "any"):
            mode = "required"
        elif tc_type == "function":
            fn_obj = tool_choice.get("function")
            if isinstance(fn_obj, dict) and fn_obj.get("name"):
                mode = "forced"
                forced_name = str(fn_obj["name"]).strip()
            elif tool_choice.get("name"):
                mode = "forced"
                forced_name = str(tool_choice["name"]).strip()
        elif tool_choice.get("name"):
            mode = "forced"
            forced_name = str(tool_choice["name"]).strip()

    normalized: list[dict[str, Any]] = []
    raw_list: list[Any] = []
    if isinstance(tools, list):
        raw_list.extend(tools)
    if isinstance(legacy_functions, list):
        raw_list.extend(legacy_functions)

    for item in raw_list:
        if not isinstance(item, dict):
            continue
        t_type = str(item.get("type") or "function").strip().lower()
        if t_type == "function" and isinstance(item.get("function"), dict):
            fn = item["function"]
            name = str(fn.get("name") or "").strip()
            desc = str(fn.get("description") or "").strip()
            params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object", "properties": {}}
        else:
            # OpenAI Responses API 扁平 function 或旧版 functions 项
            name = str(item.get("name") or "").strip()
            desc = str(item.get("description") or "").strip()
            params = item.get("parameters") if isinstance(item.get("parameters"), dict) else {"type": "object", "properties": {}}
        if name:
            normalized.append({
                "name": name,
                "description": desc,
                "parameters": params,
            })

    if not normalized:
        return [], "none", ""
    return normalized, mode, forced_name


def normalize_anthropic_tools(
    tools: Any,
    tool_choice: Any = None,
) -> tuple[list[dict[str, Any]], str, str]:
    """将 Anthropic Messages API 的 `tools` 与 `tool_choice` 归一化。"""
    mode = "auto"
    forced_name = ""
    if isinstance(tool_choice, dict):
        tc_type = str(tool_choice.get("type") or "auto").strip().lower()
        if tc_type == "none":
            return [], "none", ""
        if tc_type == "any":
            mode = "required"
        elif tc_type == "tool" and tool_choice.get("name"):
            mode = "forced"
            forced_name = str(tool_choice["name"]).strip()

    if not isinstance(tools, list):
        return [], "none", ""

    normalized: list[dict[str, Any]] = []
    for item in tools:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        desc = str(item.get("description") or "").strip()
        schema = item.get("input_schema")
        if not isinstance(schema, dict):
            schema = item.get("parameters") if isinstance(item.get("parameters"), dict) else {"type": "object", "properties": {}}
        normalized.append({
            "name": name,
            "description": desc,
            "parameters": schema,
        })

    if not normalized:
        return [], "none", ""
    return normalized, mode, forced_name


def normalize_vertex_tools(
    body: dict[str, Any],
) -> tuple[list[dict[str, Any]], str, str]:
    """将 Gemini / Vertex AI 请求中的 `tools[].functionDeclarations` 与 `toolConfig` 归一化。"""
    tool_cfg = body.get("toolConfig") or body.get("tool_config") or {}
    fn_cfg = (
        (tool_cfg.get("functionCallingConfig") or tool_cfg.get("function_calling_config") or {})
        if isinstance(tool_cfg, dict)
        else {}
    )
    mode = "auto"
    forced_name = ""
    allowed_names: set[str] | None = None
    if isinstance(fn_cfg, dict):
        raw_mode = str(fn_cfg.get("mode") or "AUTO").strip().upper()
        if raw_mode == "NONE":
            return [], "none", ""
        if raw_mode == "ANY":
            mode = "required"
        allowed = fn_cfg.get("allowedFunctionNames") or fn_cfg.get("allowed_function_names")
        if isinstance(allowed, list) and allowed:
            allowed_names = {str(x).strip() for x in allowed if str(x).strip()}
            if mode == "required" and len(allowed_names) == 1:
                mode = "forced"
                forced_name = next(iter(allowed_names))

    raw_tools = body.get("tools")
    if not isinstance(raw_tools, list):
        return [], "none", ""

    normalized: list[dict[str, Any]] = []
    for t_entry in raw_tools:
        if not isinstance(t_entry, dict):
            continue
        decls = t_entry.get("functionDeclarations") or t_entry.get("function_declarations")
        if not isinstance(decls, list):
            continue
        for decl in decls:
            if not isinstance(decl, dict):
                continue
            name = str(decl.get("name") or "").strip()
            if not name:
                continue
            if allowed_names is not None and name not in allowed_names:
                continue
            desc = str(decl.get("description") or "").strip()
            params = (
                decl.get("parametersJsonSchema")
                or decl.get("parameters_json_schema")
                or decl.get("parameters")
            )
            if not isinstance(params, dict):
                params = {"type": "object", "properties": {}}
            normalized.append({
                "name": name,
                "description": desc,
                "parameters": params,
            })

    if not normalized:
        return [], "none", ""
    return normalized, mode, forced_name


def build_tool_protocol_directive(
    tools: list[dict[str, Any]],
    *,
    nonce: str,
    mode: str = "auto",
    forced_name: str = "",
) -> str:
    """构造注入到 System Prompt 的确定性客户端工具调用协议指令。"""
    if not tools or not nonce or mode == "none":
        return ""
    open_tag, close_tag = make_tool_tags(nonce)
    compact_specs = json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
    lines = [
        "[Client-Side Tool Execution Protocol]",
        "The caller provides external tools that run on the caller's local machine (NOT inside your own cloud container).",
        "Rules for using these client tools:",
        "1. NEVER run or simulate these client tools inside your own Python/shell sandbox, and NEVER fabricate tool results.",
        f'2. Whenever you need to call a client tool, output an invocation envelope using exact tags {open_tag} and {close_tag} containing raw valid JSON (do NOT wrap the tags inside markdown code fences):',
        f'   {open_tag}{{"name":"TOOL_NAME","arguments":{{"arg1":"val1"}}}}{close_tag}',
        "3. You may emit multiple envelopes in one turn if several independent calls are needed. Immediately STOP generating after the closing tag and wait for the caller's [Tool Result] turn.",
        "4. If no tool call is needed, answer the user directly without emitting those tags.",
    ]
    if mode == "forced" and forced_name:
        lines.append(f'5. MANDATORY FOR THIS TURN: You MUST invoke tool "{forced_name}" using {open_tag}...{close_tag}.')
    elif mode == "required":
        lines.append(f"5. MANDATORY FOR THIS TURN: You MUST invoke at least one available tool using {open_tag}...{close_tag}.")
    lines.append(f"Available client tools: {compact_specs}")
    return "\n".join(lines)


_JSON_ESCAPE_RE = re.compile(r'\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4})|\\')


def _repair_invalid_json_escapes(text: str) -> str:
    return _JSON_ESCAPE_RE.sub(lambda m: m.group(0) if len(m.group(0)) > 1 else r"\\", text)


def _try_load_json_object(text: str) -> tuple[Any | None, str]:
    """Try progressively more tolerant JSON parses for tool-call payloads."""
    last_err = "empty payload"
    candidates = [text]
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start and (start > 0 or end < len(text) - 1):
        candidates.append(text[start : end + 1])

    for cand in candidates:
        repaired = _repair_invalid_json_escapes(cand)
        attempts: list[tuple[str, bool]] = [
            (cand, True),
            (cand, False),
            (repaired, False),
            (re.sub(r",(\s*[}\]])", r"\1", repaired), False),
        ]
        for body_text, strict_mode in attempts:
            try:
                return json.loads(body_text, strict=strict_mode), ""
            except json.JSONDecodeError as exc:
                last_err = f"{exc.msg} (pos {exc.pos})"
    return None, last_err


def _parse_single_tool_call_json_with_error(
    raw_inner: str,
    allowed_names: set[str] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """容错解析单个工具调用标签内的 JSON 载荷，并返回 (call_dict, error_reason)。"""
    cleaned = (raw_inner or "").strip()
    if not cleaned:
        return None, "empty payload"
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json|xml|text)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()
        if not cleaned:
            return None, "empty fenced payload"

    parsed, parse_err = _try_load_json_object(cleaned)
    if parsed is None:
        return None, f"JSONDecodeError: {parse_err}"
    if not isinstance(parsed, dict):
        return None, "expected JSON object"

    name = str(parsed.get("name") or parsed.get("tool") or parsed.get("function") or "").strip()
    if not name:
        return None, "missing tool name"
    if allowed_names and name not in allowed_names:
        # 大小写容错修正
        lower_map = {n.lower(): n for n in allowed_names}
        if name.lower() in lower_map:
            name = lower_map[name.lower()]

    raw_args = parsed.get("arguments")
    if raw_args is None:
        raw_args = parsed.get("input")
    if raw_args is None:
        raw_args = parsed.get("args")
    if raw_args is None:
        raw_args = parsed.get("parameters")

    args_dict: dict[str, Any]
    if isinstance(raw_args, dict):
        args_dict = raw_args
    elif isinstance(raw_args, str):
        s_arg = raw_args.strip()
        if not s_arg:
            args_dict = {}
        else:
            loaded_arg, _ = _try_load_json_object(s_arg)
            if isinstance(loaded_arg, dict):
                args_dict = loaded_arg
            elif loaded_arg is not None:
                args_dict = {"value": loaded_arg}
            else:
                args_dict = {"raw": raw_args}
    elif raw_args is None:
        args_dict = {}
    else:
        args_dict = {"value": raw_args}

    args_json = json.dumps(args_dict, ensure_ascii=False, separators=(",", ":"))
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "anthropic_id": f"toolu_{uuid.uuid4().hex[:24]}",
        "name": name,
        "arguments": args_dict,
        "arguments_json": args_json,
    }, ""


_BARE_CALL_START_RE = re.compile(r'^(?:```(?:json)?\s*)?\{\s*"(?:name|tool|function)"\s*:', re.IGNORECASE)


def _may_be_bare_tool_call(text: str) -> bool:
    """Whether a reply so far could still be a bare JSON tool call (checked again at the end)."""
    probe = text.lstrip()
    if not probe:
        return True
    if len(text) > 64_000:
        return False
    if _BARE_CALL_START_RE.match(probe):
        return True
    # Still too short to tell: a prefix of ```json{"name": or {"name":
    for sample in ('```json\n{"name":', '```\n{"name":', '{"name":', '{ "name":', '{"tool":'):
        if sample.startswith(probe):
            return True
    return False


def parse_bare_tool_call(text: str, allowed_names: set[str] | None) -> dict[str, Any] | None:
    """A whole reply that is only `{"name": <known tool>, "arguments": {...}}` (optionally fenced)."""
    if not allowed_names or not _BARE_CALL_START_RE.match(text.lstrip()):
        return None
    call, _ = _parse_single_tool_call_json_with_error(text, allowed_names)
    if call is None or call["name"] not in allowed_names:
        return None
    return call


def _parse_single_tool_call_json(
    raw_inner: str,
    allowed_names: set[str] | None = None,
) -> dict[str, Any] | None:
    """容错解析单个工具调用标签内的 JSON 载荷。"""
    parsed_call, _ = _parse_single_tool_call_json_with_error(raw_inner, allowed_names)
    return parsed_call


# ==============================================================================
# Prompt budget: Gemini Web rejects any prompt above ~1,000,000 characters with
# "Request contains an invalid argument" (code=3). Agent harnesses resend their
# whole history every turn and size it against the API model's token window, so
# long sessions cross that limit before they compact. Shrink the oldest history
# so the newest turns, the system prompt and the original task always fit.
# ==============================================================================

GEMINI_WEB_MAX_PROMPT_CHARS = 1_000_000
_DEFAULT_PROMPT_CHAR_BUDGET = 900_000
_KEEP_RECENT_TURNS = 8
_OLD_TURN_KEEP_CHARS = 6_000
_FIRST_TURN_KEEP_CHARS = 60_000


def prompt_char_budget() -> int:
    raw = os.environ.get("AGX_PROMPT_CHAR_BUDGET", "").strip()
    try:
        value = int(raw) if raw else _DEFAULT_PROMPT_CHAR_BUDGET
    except ValueError:
        value = _DEFAULT_PROMPT_CHAR_BUDGET
    return max(20_000, min(value, GEMINI_WEB_MAX_PROMPT_CHARS - 10_000))


def shorten_middle(text: str, keep: int) -> str:
    """Keep the head and tail of `text`, replacing the middle with an omission note."""
    if len(text) <= keep:
        return text
    room = max(keep - 80, 0)
    head = room * 2 // 3
    tail = room - head
    omitted = len(text) - head - tail
    tail_text = text[len(text) - tail :] if tail else ""
    return f"{text[:head]}\n…[{omitted} characters omitted to fit Gemini Web's input limit]…\n{tail_text}"


def fit_turns_to_budget(
    turns: list[tuple[str, str]],
    reserved: int = 0,
    budget: int | None = None,
) -> list[tuple[str, str]]:
    """Trim a transcript of (label, text) turns so the rendered prompt stays under the budget.

    `reserved` is the size of everything else in the prompt (system instruction, tool protocol).
    Order of cuts: long old turns are shortened, then the oldest middle turns are dropped, then
    whatever is still too large (the first task or the newest turn) is shortened in the middle.
    """
    limit = (budget if budget is not None else prompt_char_budget()) - max(reserved, 0)
    limit = max(limit, 10_000)

    def size(items: list[tuple[str, str]]) -> int:
        return sum(len(label) + len(text) + 6 for label, text in items)

    if not turns or size(turns) <= limit:
        return turns

    out = list(turns)
    recent_from = max(1, len(out) - _KEEP_RECENT_TURNS)

    for i in range(1, recent_from):
        if size(out) <= limit:
            return out
        label, text = out[i]
        if len(text) > _OLD_TURN_KEEP_CHARS:
            out[i] = (label, shorten_middle(text, _OLD_TURN_KEEP_CHARS))

    if size(out) > limit and len(out[0][1]) > _FIRST_TURN_KEEP_CHARS:
        out[0] = (out[0][0], shorten_middle(out[0][1], _FIRST_TURN_KEEP_CHARS))

    dropped = 0
    while size(out) > limit and len(out) > 2:
        del out[1]
        dropped += 1
    if dropped:
        out.insert(
            1,
            (
                "Context Note",
                f"{dropped} earlier turns of this conversation were omitted to fit Gemini Web's input limit. "
                "Re-read files or re-run commands if you need details from them.",
            ),
        )

    while size(out) > limit:
        idx = max(range(len(out)), key=lambda k: len(out[k][1]))
        label, text = out[idx]
        target = max(len(text) - (size(out) - limit) - 200, 2_000)
        if target >= len(text):
            break
        out[idx] = (label, shorten_middle(text, target))
    return out


_DANGLING_OPEN_FENCE_RE = re.compile(r"(?:^|\n)```(?:[a-zA-Z_]{0,12})?[ \t]*\r?\n?$")
_PARTIAL_TAIL_FENCE_RE = re.compile(r"(?:^|\n)`{1,3}(?:[a-zA-Z_]{0,12})?[ \t]*\r?\n?$")
_LEADING_CLOSE_FENCE_RE = re.compile(r"^[ \t]*\r?\n?```[ \t]*\r?\n?")


def _json_object_end(text: str) -> int | None:
    """Index just past the JSON object that starts at text[0] ('{'), or None while it is open."""
    depth = 0
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
    return None


_LINE_BRACE_RE = re.compile(r"(?m)^[ \t]*\{")
_BARE_CALL_MAX_CHARS = 2_000_000


class _BareCallExtractor:
    """Turns bare `{"name": <tool>, "arguments": {...}}` lines in visible text into tool calls.

    Gemini Web sometimes drops the envelope tags in the middle of a reply (after some text or
    after an enveloped call) and writes the call as plain JSON on its own line. Only whole JSON
    objects that start a line outside code fences and name a known client tool are taken.
    """

    def __init__(self, allowed_names: set[str] | None) -> None:
        self.allowed_names = allowed_names
        self.buf = ""
        self.holding = False
        self.line_start = True
        self.fences = 0

    def _emit(self, chunk: str, out: list[str]) -> None:
        if chunk:
            out.append(chunk)
            self.fences += chunk.count("```")
            self.line_start = chunk.endswith("\n")

    def process(self, text: str, final: bool = False) -> tuple[str, list[dict[str, Any]]]:
        if not self.allowed_names:
            return text, []
        self.buf += text
        out: list[str] = []
        calls: list[dict[str, Any]] = []
        while self.buf:
            if self.holding:
                end = _json_object_end(self.buf)
                if end is None:
                    if final or len(self.buf) > _BARE_CALL_MAX_CHARS or not _may_be_bare_tool_call(self.buf[:200]):
                        self.holding = False
                        self._emit(self.buf, out)
                        self.buf = ""
                    break
                cand, rest = self.buf[:end], self.buf[end:]
                self.holding = False
                call = parse_bare_tool_call(cand, self.allowed_names)
                if call is not None:
                    calls.append(call)
                    self.buf = rest[1:] if rest.startswith("\n") else rest
                    self.line_start = True
                else:
                    self._emit(cand, out)
                    self.buf = rest
                continue
            m = None
            pos = 0
            while True:
                m = _LINE_BRACE_RE.search(self.buf, pos)
                if m is None or m.start() > 0 or self.line_start:
                    break
                pos = m.start() + 1
            if m is not None and self.fences % 2 == 0:
                before = self.buf[: m.start()]
                if self.fences % 2 == 0 and before.count("```") % 2 == 0:
                    brace = m.end() - 1
                    self._emit(before + self.buf[m.start() : brace], out)
                    self.buf = self.buf[brace:]
                    if _may_be_bare_tool_call(self.buf):
                        self.holding = True
                        continue
                    self._emit(self.buf[:1], out)
                    self.buf = self.buf[1:]
                    continue
            # No candidate: keep a trailing blank partial line, the next text may start one.
            nl = self.buf.rfind("\n")
            tail = self.buf[nl + 1 :] if nl != -1 else self.buf
            if not final and not tail.strip() and (nl != -1 or self.line_start):
                head = self.buf[: len(self.buf) - len(tail)]
                self._emit(head, out)
                self.buf = tail
                if head:
                    self.line_start = head.endswith("\n")
            else:
                self._emit(self.buf, out)
                self.buf = ""
            break
        return "".join(out), calls


class StreamingToolCallParser:
    """零泄漏增量流式工具调用解析器（支持任意 1 字节分片边界截断与并发多工具调用）。"""

    def __init__(self, nonce: str, allowed_names: set[str] | None = None) -> None:
        self.nonce = nonce
        self.open_tag, self.close_tag = make_tool_tags(nonce)
        self.allowed_names = allowed_names
        self._buf = ""
        self._in_tag = False
        self._eat_closing_fence = False
        self._emitted_fences = 0
        self._at_line_start = True
        self.all_calls: list[dict[str, Any]] = []
        self.parse_errors: list[dict[str, str]] = []
        # A reply that starts like a bare JSON tool call (no envelope tags) is held until the end,
        # so it becomes a tool call instead of leaking to the user as text.
        self._lead = ""
        self._lead_done = not allowed_names
        # Whitespace before the first real text (often blank lines ahead of a tool call) is held
        # back: sent alone it shows up in the client as an empty assistant message.
        self._pending_ws = ""
        self._seen_text = False
        self._bare = _BareCallExtractor(allowed_names)

    @property
    def enabled(self) -> bool:
        return bool(self.open_tag and self.close_tag)

    def _record_visible(self, chunk: str, out_list: list[str]) -> None:
        if not chunk:
            return
        out_list.append(chunk)
        self._emitted_fences += chunk.count("```")
        self._at_line_start = chunk.endswith("\n")

    def _gate(self, visible: str) -> str:
        if self._seen_text or not visible:
            return visible
        self._pending_ws += visible
        if not self._pending_ws.strip():
            return ""
        self._seen_text = True
        out, self._pending_ws = self._pending_ws.lstrip("\r\n"), ""
        return out

    def _extract_bare(self, visible: str, final: bool) -> tuple[str, list[dict[str, Any]]]:
        if not self.enabled:
            return visible, []
        visible, bare = self._bare.process(visible, final=final)
        self.all_calls.extend(bare)
        return visible, bare

    def feed(self, delta: str) -> tuple[str, list[dict[str, Any]]]:
        visible, calls = self._feed(delta)
        visible, bare = self._extract_bare(visible, final=False)
        return self._gate(visible), calls + bare

    def flush(self) -> tuple[str, list[dict[str, Any]]]:
        visible, calls = self._flush()
        visible, bare = self._extract_bare(visible, final=True)
        visible = self._gate(visible)
        self._pending_ws = ""
        return visible, calls + bare

    def _feed(self, delta: str) -> tuple[str, list[dict[str, Any]]]:
        """推入新增文本分片，返回 `(立即可安全下发的可见文本, 本次闭合解析出的工具调用列表)`。"""
        if not delta:
            return "", []
        if not self.enabled:
            return delta, []

        if not self._lead_done:
            self._lead += delta
            if self.open_tag not in self._lead and _may_be_bare_tool_call(self._lead):
                return "", []
            self._lead_done = True
            delta, self._lead = self._lead, ""

        self._buf += delta
        visible_out: list[str] = []
        ready_calls: list[dict[str, Any]] = []

        while self._buf:
            if self._eat_closing_fence and not self._in_tag:
                # 等待至少凑够闭合 ``` 及其后一个字符，或识别同一代码围栏内的连续下一个 open_tag
                stripped_l = self._buf.lstrip(" \t\r\n")
                if not stripped_l:
                    if len(self._buf) < 32:
                        break
                    self._eat_closing_fence = False
                elif self.open_tag.startswith(stripped_l) or stripped_l.startswith(self.open_tag):
                    # 同一代码围栏内紧跟第二个工具调用：仅吞掉中间空白，保留 _eat_closing_fence 待末尾闭合 ```
                    self._buf = stripped_l
                elif ("```".startswith(stripped_l) and len(stripped_l) < 3) or stripped_l == "```":
                    break
                else:
                    m_close = _LEADING_CLOSE_FENCE_RE.match(self._buf)
                    if m_close:
                        self._buf = self._buf[m_close.end() :]
                    self._eat_closing_fence = False
                    if not self._buf:
                        break

            if not self._in_tag:
                idx = self._buf.find(self.open_tag)
                if idx != -1:
                    before = self._buf[:idx]
                    m_open = _DANGLING_OPEN_FENCE_RE.search(before)
                    if m_open and (m_open.start() > 0 or self._at_line_start or before.startswith("`")):
                        total_fences = self._emitted_fences + before.count("```")
                        if total_fences % 2 == 1:
                            prefix_keep = before[: m_open.start()]
                            if prefix_keep and before[m_open.start() : m_open.start() + 1] == "\n":
                                prefix_keep += "\n"
                            before = prefix_keep
                            self._eat_closing_fence = True
                    self._record_visible(before, visible_out)
                    self._buf = self._buf[idx + len(self.open_tag) :]
                    self._in_tag = True
                    continue

                # 1. 检查缓冲区末尾是否可能是尚未收齐的 open_tag 前缀
                hold_from = len(self._buf)
                max_prefix = min(len(self._buf), len(self.open_tag) - 1)
                for k in range(max_prefix, 0, -1):
                    if self._buf.endswith(self.open_tag[:k]):
                        hold_from = len(self._buf) - k
                        break

                # 2. 若潜在 open_tag 前缀前紧邻悬挂代码块开头（或当前末尾正处于未完成的 ```lang\n 行首），一并暂扣
                head_before_tag = self._buf[:hold_from]
                tail_start = max(0, len(head_before_tag) - 20)
                tail_slice = head_before_tag[tail_start:]
                if hold_from < len(self._buf):
                    m_fence = _DANGLING_OPEN_FENCE_RE.search(tail_slice)
                    if m_fence and (tail_start + m_fence.start() > 0 or self._at_line_start):
                        hold_from = tail_start + m_fence.start()
                else:
                    m_part = _PARTIAL_TAIL_FENCE_RE.search(tail_slice)
                    if m_part and (tail_start + m_part.start() > 0 or self._at_line_start):
                        if (self._emitted_fences + head_before_tag[: tail_start + m_part.start()].count("```")) % 2 == 0:
                            hold_from = tail_start + m_part.start()

                if hold_from > 0:
                    self._record_visible(self._buf[:hold_from], visible_out)
                    self._buf = self._buf[hold_from:]
                break
            else:
                cidx = self._buf.find(self.close_tag)
                next_oidx = self._buf.find(self.open_tag)
                if next_oidx != -1 and (cidx == -1 or next_oidx < cidx):
                    raw_inner = self._buf[:next_oidx]
                    self._buf = self._buf[next_oidx:]
                    self._in_tag = False
                    parsed_call, err_reason = _parse_single_tool_call_json_with_error(raw_inner, self.allowed_names)
                    if parsed_call is not None:
                        self.all_calls.append(parsed_call)
                        ready_calls.append(parsed_call)
                    else:
                        self.parse_errors.append({
                            "reason": f"missing_close_tag: {err_reason}",
                            "snippet": raw_inner.strip()[:240],
                        })
                        self._record_visible(raw_inner, visible_out)
                    continue
                if cidx != -1:
                    raw_inner = self._buf[:cidx]
                    self._buf = self._buf[cidx + len(self.close_tag) :]
                    self._in_tag = False
                    parsed_call, err_reason = _parse_single_tool_call_json_with_error(raw_inner, self.allowed_names)
                    if parsed_call is not None:
                        self.all_calls.append(parsed_call)
                        ready_calls.append(parsed_call)
                    else:
                        self.parse_errors.append({
                            "reason": err_reason,
                            "snippet": raw_inner.strip()[:240],
                        })
                        self._record_visible(raw_inner, visible_out)
                    continue
                break

        return "".join(visible_out), ready_calls

    def _flush(self) -> tuple[str, list[dict[str, Any]]]:
        """流结束时冲刷残余缓冲区。"""
        if not self._lead_done:
            self._lead_done = True
            lead, self._lead = self._lead, ""
            bare = parse_bare_tool_call(lead, self.allowed_names)
            if bare is not None:
                self.all_calls.append(bare)
                return "", [bare]
            if lead:
                vis, calls = self._feed(lead)
                rest_vis, rest_calls = self._flush()
                return vis + rest_vis, calls + rest_calls
        if not self.enabled or not self._buf:
            rem = self._buf
            self._buf = ""
            return rem, []

        buf = self._buf
        self._buf = ""
        if self._eat_closing_fence and not self._in_tag:
            m_close = _LEADING_CLOSE_FENCE_RE.match(buf)
            if m_close:
                buf = buf[m_close.end() :]
            self._eat_closing_fence = False

        if self._in_tag:
            self._in_tag = False
            parsed_call, err_reason = _parse_single_tool_call_json_with_error(buf, self.allowed_names)
            if parsed_call is not None:
                self.all_calls.append(parsed_call)
                return "", [parsed_call]
            self.parse_errors.append({
                "reason": f"unclosed_tag: {err_reason}",
                "snippet": buf.strip()[:240],
            })
            return buf, []
        if buf and self.open_tag.startswith(buf.lstrip()):
            self.parse_errors.append({"reason": "truncated_open_tag", "snippet": buf.strip()[:240]})
            return "", []
        return buf, []


# ==============================================================================
# Multimodal attachment extraction (shared by Vertex / OpenAI / Anthropic)
# ==============================================================================

MAX_MEDIA_ATTACHMENTS = 10
MAX_MEDIA_BYTES = 100 * 1024 * 1024
_MIME_EXT_OVERRIDES: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/ogg": ".ogg",
    "audio/mp4": ".m4a",
    "application/pdf": ".pdf",
}
_DATA_URL_RE = re.compile(r"^data:([^;,]*)(;base64)?,(.*)$", re.S | re.I)


def _ext_for_mime(mime: str, fallback_name: str = "") -> str:
    if fallback_name:
        ext = Path(fallback_name).suffix.lower()
        if ext and len(ext) <= 8 and ext.startswith("."):
            return ext
    low = (mime or "").strip().lower().split(";", 1)[0]
    if low in _MIME_EXT_OVERRIDES:
        return _MIME_EXT_OVERRIDES[low]
    return mimetypes.guess_extension(low) or ".bin"


def add_media_from_base64(
    media: list[dict[str, Any]],
    b64_data: str,
    *,
    mime: str = "",
    filename: str = "",
) -> dict[str, Any] | None:
    if len(media) >= MAX_MEDIA_ATTACHMENTS:
        return None
    raw_str = (b64_data or "").strip()
    if not raw_str:
        return None
    m = _DATA_URL_RE.match(raw_str)
    if m:
        mime = (m.group(1) or mime).strip().lower()
        is_b64 = bool(m.group(2))
        payload = m.group(3)
        try:
            raw = base64.b64decode(re.sub(r"\s+", "", payload)) if is_b64 else payload.encode("utf-8")
        except Exception:  # noqa: BLE001
            return None
    else:
        try:
            raw = base64.b64decode(re.sub(r"\s+", "", raw_str))
        except Exception:  # noqa: BLE001
            return None
    if not raw or len(raw) > MAX_MEDIA_BYTES:
        return None
    ext = _ext_for_mime(mime, filename)
    idx = len(media) + 1
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).name) if filename else f"attachment_{idx}{ext}"
    if not safe_name or safe_name in (".", ".."):
        safe_name = f"attachment_{idx}{ext}"
    if not Path(safe_name).suffix:
        safe_name += ext
    entry = {"mime": mime or "application/octet-stream", "data": raw, "filename": safe_name}
    media.append(entry)
    return entry


def add_media_from_ref(
    media: list[dict[str, Any]],
    ref: str,
    *,
    mime: str = "",
    filename: str = "",
) -> dict[str, Any] | None:
    ref = (ref or "").strip()
    if not ref or len(media) >= MAX_MEDIA_ATTACHMENTS:
        return None
    if ref.startswith("data:"):
        return add_media_from_base64(media, ref, mime=mime, filename=filename)
    if ref.startswith("file://") or (ref.startswith("/") and not ref.startswith("//")):
        path = Path(ref.removeprefix("file://")).expanduser()
        if path.is_file():
            try:
                size = path.stat().st_size
                if 0 < size <= MAX_MEDIA_BYTES:
                    guessed = mime or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
                    entry = {"mime": guessed, "path": str(path), "filename": filename or path.name}
                    media.append(entry)
                    return entry
            except OSError:
                return None
    return None


def attached_media_placeholder(entry: dict[str, Any]) -> str:
    return f"[Attached {entry.get('mime') or 'file'}: {entry.get('filename') or 'attachment'} (uploaded with this message)]"


# ==============================================================================
# OpenAI / Responses / Anthropic 消息历史 -> BG3 提示词编译器
# ==============================================================================


def _flatten_openai_content(content: Any, media: list[dict[str, Any]] | None = None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                btype = str(item.get("type") or "text").strip().lower()
                if btype in ("text", "input_text", "output_text") and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif btype == "refusal" and isinstance(item.get("refusal"), str):
                    parts.append(item["refusal"])
                elif btype in ("image_url", "input_image"):
                    raw_img = item.get("image_url")
                    url = (
                        raw_img.get("url", "")
                        if isinstance(raw_img, dict)
                        else (raw_img if isinstance(raw_img, str) else str(item.get("url") or ""))
                    )
                    entry = add_media_from_ref(media, url, mime="image/png") if media is not None else None
                    if entry is not None:
                        parts.append(attached_media_placeholder(entry))
                    elif isinstance(url, str) and url.startswith(("http://", "https://")):
                        parts.append(f"[Image URL: {url}]")
                    else:
                        parts.append("[Earlier image attachment]")
                elif btype == "input_audio":
                    audio_obj = item.get("input_audio") if isinstance(item.get("input_audio"), dict) else {}
                    fmt = str(audio_obj.get("format") or "wav").strip().lower()
                    data = str(audio_obj.get("data") or "")
                    entry = (
                        add_media_from_base64(media, data, mime=f"audio/{fmt}")
                        if media is not None and data
                        else None
                    )
                    parts.append(attached_media_placeholder(entry) if entry is not None else f"[Earlier audio/{fmt} attachment]")
                elif btype == "file":
                    file_obj = item.get("file") if isinstance(item.get("file"), dict) else item
                    fdata = str(file_obj.get("file_data") or file_obj.get("data") or "")
                    fname = str(file_obj.get("filename") or "")
                    mime = str(file_obj.get("mime_type") or file_obj.get("media_type") or "")
                    entry = (
                        add_media_from_base64(media, fdata, mime=mime, filename=fname)
                        if media is not None and fdata
                        else None
                    )
                    parts.append(attached_media_placeholder(entry) if entry is not None else f"[Earlier file attachment: {fname or 'file'}]")
        return "\n".join(p for p in parts if p)
    if isinstance(content, dict) and isinstance(content.get("text"), str):
        return content["text"]
    return str(content)


def compile_openai_chat_to_prompt(
    body: dict[str, Any],
    *,
    default_effort: str = "",
    header_effort: str = "",
    model_inferred_effort: str = "",
) -> dict[str, Any]:
    """将 OpenAI `/v1/chat/completions` 请求体编译为 BG3 上游执行计划。"""
    raw_msgs = body.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise ProtocolApiError(
            "openai",
            400,
            "invalid_request_error",
            "Field 'messages' is required and must be a non-empty array.",
        )

    tools, tool_mode, forced_tool = normalize_openai_tools(
        body.get("tools"),
        body.get("functions"),
        body.get("tool_choice") if "tool_choice" in body else body.get("function_call"),
    )
    nonce = new_tool_call_nonce() if tools else ""

    sys_parts: list[str] = []
    turns: list[tuple[str, str]] = []
    media_attachments: list[dict[str, Any]] = []
    current_turn_start = 0
    for idx in range(len(raw_msgs) - 1, -1, -1):
        m_item = raw_msgs[idx]
        if isinstance(m_item, dict) and str(m_item.get("role") or "").strip().lower() == "assistant":
            current_turn_start = idx + 1
            break

    for idx, msg in enumerate(raw_msgs):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        msg_media = media_attachments if idx >= current_turn_start and role not in ("system", "developer", "assistant") else None
        text = _flatten_openai_content(msg.get("content"), media=msg_media)

        if role in ("system", "developer"):
            if text.strip():
                sys_parts.append(text.strip())
            continue

        if role == "assistant":
            segs: list[str] = []
            if text.strip():
                segs.append(text)
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    cid = str(tc.get("id") or "")
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    fname = str(fn.get("name") or "")
                    fargs = str(fn.get("arguments") or "{}")
                    segs.append(f'[Assistant Tool Call id={cid} name={fname}]\n{fargs}')
            elif isinstance(msg.get("function_call"), dict):
                fc = msg["function_call"]
                segs.append(f'[Assistant Tool Call name={fc.get("name", "")}]\n{fc.get("arguments", "{}")}')
            if segs:
                turns.append(("Model", "\n".join(segs)))
            continue

        if role in ("tool", "function"):
            cid = str(msg.get("tool_call_id") or "")
            tname = str(msg.get("name") or "")
            header = f"[Tool Result"
            if tname:
                header += f" name={tname}"
            if cid:
                header += f" id={cid}"
            header += "]"
            turns.append(("Tool", f"{header}\n{text}"))
            continue

        if text:
            turns.append(("User", text))

    # JSON / Structured Output 指令合成
    resp_fmt = body.get("response_format")
    if isinstance(resp_fmt, dict):
        fmt_type = str(resp_fmt.get("type") or "").strip().lower()
        if fmt_type == "json_object":
            sys_parts.append("Respond strictly with valid raw JSON (no markdown code fences or prose).")
        elif fmt_type == "json_schema":
            js_spec = resp_fmt.get("json_schema") or {}
            schema_obj = js_spec.get("schema") if isinstance(js_spec, dict) else None
            if schema_obj:
                sys_parts.append(
                    "Respond strictly with valid raw JSON matching this schema (no markdown fences): "
                    + json.dumps(schema_obj, ensure_ascii=False, separators=(",", ":"))
                )
            else:
                sys_parts.append("Respond strictly with valid raw JSON (no markdown fences).")

    tool_directive = build_tool_protocol_directive(tools, nonce=nonce, mode=tool_mode, forced_name=forced_tool)
    if tool_directive:
        sys_parts.append(tool_directive)

    if not turns and not sys_parts:
        raise ProtocolApiError("openai", 400, "invalid_request_error", "Messages contain no usable text.")

    full_sys = "\n\n".join(sys_parts)
    turns = fit_turns_to_budget(turns, reserved=len(full_sys) + 2_000)
    if len(turns) == 1 and turns[0][0] == "User" and not full_sys:
        prompt = turns[0][1]
    else:
        blocks: list[str] = []
        if full_sys:
            blocks.append(f"[System Instruction]\n{full_sys}")
        if len(turns) == 1 and turns[0][0] == "User":
            blocks.append(turns[0][1])
        else:
            for label, content_txt in turns:
                blocks.append(f"[{label}]\n{content_txt}")
        if tools and nonce and tool_mode != "none" and len(turns) > 1:
            open_tag, close_tag = make_tool_tags(nonce)
            tool_names = ", ".join(t["name"] for t in tools[:64])
            blocks.append(
                f"[Client Tool Call Protocol — ACTIVE]\n"
                f"All client tools are LIVE and caller-executed ({tool_names}). "
                f'To invoke any tool now, emit {open_tag}{{"name":"TOOL_NAME","arguments":{{...}}}}{close_tag} '
                f"in plain response text (parsed by the caller, NOT native Gemini functions). "
                f"Never claim these tools are unavailable or undeclared."
            )
        prompt = "\n\n".join(blocks)

    # 解析思考强度与 reasoning_content 开关
    include_reasoning = True
    if body.get("include_reasoning") is False or body.get("enable_thinking") is False:
        include_reasoning = False

    effort = (header_effort or "").strip().lower()
    thinking_obj = body.get("thinking")
    if isinstance(thinking_obj, dict):
        t_type = str(thinking_obj.get("type") or "").strip().lower()
        if t_type == "disabled":
            include_reasoning = False
            if not effort:
                effort = "low"
        elif not effort and isinstance(thinking_obj.get("budget_tokens"), (int, float)):
            b = int(thinking_obj["budget_tokens"])
            effort = "low" if b <= 2048 else ("medium" if b <= 8192 else ("high" if b <= 24576 else "max"))

    if not effort:
        re_eff = str(body.get("reasoning_effort") or "").strip().lower()
        if re_eff:
            eff_map = {
                "none": "low",
                "minimal": "low",
                "low": "low",
                "medium": "medium",
                "high": "high",
                "xhigh": "max",
                "max": "max",
            }
            effort = eff_map.get(re_eff, re_eff)

    if not effort:
        effort = model_inferred_effort or (default_effort or "").strip().lower() or "auto"

    raw_stop = body.get("stop")
    stop_sequences: list[str] = []
    if isinstance(raw_stop, str) and raw_stop:
        stop_sequences = [raw_stop]
    elif isinstance(raw_stop, list):
        stop_sequences = [s for s in raw_stop if isinstance(s, str) and s]

    stream_opts = body.get("stream_options")
    include_usage = bool(isinstance(stream_opts, dict) and stream_opts.get("include_usage"))

    return {
        "prompt": prompt,
        "effort": effort,
        "include_thoughts": include_reasoning,
        "stop_sequences": stop_sequences,
        "tools": tools,
        "tool_nonce": nonce,
        "allowed_tool_names": {t["name"] for t in tools},
        "stream": bool(body.get("stream")),
        "include_usage": include_usage,
        "media_attachments": media_attachments,
    }


def compile_openai_responses_to_prompt(
    body: dict[str, Any],
    *,
    default_effort: str = "",
    header_effort: str = "",
    model_inferred_effort: str = "",
) -> dict[str, Any]:
    """将 OpenAI `/v1/responses`（Codex CLI 默认协议）请求体编译为 BG3 上游执行计划。"""
    messages: list[dict[str, Any]] = []
    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions.strip()})

    raw_input = body.get("input")
    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            itype = str(item.get("type") or "").strip().lower()
            if itype == "function_call":
                messages.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": str(item.get("call_id") or item.get("id") or ""),
                        "type": "function",
                        "function": {
                            "name": str(item.get("name") or ""),
                            "arguments": str(item.get("arguments") or "{}"),
                        },
                    }],
                })
            elif itype == "function_call_output":
                out_val = item.get("output")
                if isinstance(out_val, list):
                    messages.append({
                        "role": "tool",
                        "tool_call_id": str(item.get("call_id") or ""),
                        "content": out_val,
                    })
                else:
                    out_txt = out_val if isinstance(out_val, str) else json.dumps(out_val, ensure_ascii=False)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": str(item.get("call_id") or ""),
                        "content": out_txt,
                    })
            elif itype == "reasoning":
                continue
            else:
                role = str(item.get("role") or "user").strip().lower()
                messages.append({"role": role, "content": item.get("content", "")})
    else:
        raise ProtocolApiError(
            "openai",
            400,
            "invalid_request_error",
            "Field 'input' is required in /v1/responses request.",
        )

    reasoning_cfg = body.get("reasoning")
    r_effort = ""
    if isinstance(reasoning_cfg, dict) and reasoning_cfg.get("effort"):
        r_effort = str(reasoning_cfg["effort"]).strip().lower()

    chat_equiv: dict[str, Any] = {
        "messages": messages,
        "tools": body.get("tools"),
        "tool_choice": body.get("tool_choice"),
        "reasoning_effort": r_effort or body.get("reasoning_effort"),
        "stream": bool(body.get("stream")),
    }
    text_cfg = body.get("text")
    if isinstance(text_cfg, dict) and isinstance(text_cfg.get("format"), dict):
        fmt_obj = text_cfg["format"]
        ftype = str(fmt_obj.get("type") or "").strip().lower()
        if ftype == "json_object":
            chat_equiv["response_format"] = {"type": "json_object"}
        elif ftype == "json_schema":
            chat_equiv["response_format"] = {"type": "json_schema", "json_schema": fmt_obj}

    return compile_openai_chat_to_prompt(
        chat_equiv,
        default_effort=default_effort,
        header_effort=header_effort,
        model_inferred_effort=model_inferred_effort,
    )


def _flatten_anthropic_blocks_text(blocks: Any, media: list[dict[str, Any]] | None = None) -> str:
    if isinstance(blocks, str):
        return blocks
    if not isinstance(blocks, list):
        return ""
    out: list[str] = []
    for blk in blocks:
        if isinstance(blk, str):
            out.append(blk)
        elif isinstance(blk, dict):
            btype = str(blk.get("type") or "text").strip().lower()
            if btype == "text" and isinstance(blk.get("text"), str):
                out.append(blk["text"])
            elif btype in ("image", "document"):
                src = blk.get("source") if isinstance(blk.get("source"), dict) else {}
                src_type = str(src.get("type") or "").strip().lower()
                mime = str(src.get("media_type") or ("image/png" if btype == "image" else "application/pdf"))
                title = str(blk.get("title") or "")
                if btype == "document" and src_type == "text" and isinstance(src.get("data"), str):
                    out.append(src["data"])
                elif src_type == "base64" and isinstance(src.get("data"), str):
                    entry = (
                        add_media_from_base64(media, src["data"], mime=mime, filename=title)
                        if media is not None
                        else None
                    )
                    out.append(attached_media_placeholder(entry) if entry is not None else f"[Earlier {mime} attachment]")
                elif src_type == "url" and isinstance(src.get("url"), str):
                    entry = (
                        add_media_from_ref(media, src["url"], mime=mime, filename=title)
                        if media is not None
                        else None
                    )
                    out.append(attached_media_placeholder(entry) if entry is not None else f"[Attached {btype} URL: {src['url']}]")
                else:
                    out.append(f"[Earlier {mime or btype} attachment]")
    return "\n".join(p for p in out if p)


def compile_anthropic_messages_to_prompt(
    body: dict[str, Any],
    *,
    default_effort: str = "",
    header_effort: str = "",
    model_inferred_effort: str = "",
) -> dict[str, Any]:
    """将 Anthropic `/v1/messages` 请求体编译为 BG3 上游执行计划。"""
    raw_msgs = body.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        raise ProtocolApiError(
            "anthropic",
            400,
            "invalid_request_error",
            "Field 'messages' is required and must be a non-empty array.",
        )

    tools, tool_mode, forced_tool = normalize_anthropic_tools(body.get("tools"), body.get("tool_choice"))
    nonce = new_tool_call_nonce() if tools else ""

    sys_parts: list[str] = []
    raw_sys = body.get("system")
    if isinstance(raw_sys, str) and raw_sys.strip():
        sys_parts.append(raw_sys.strip())
    elif isinstance(raw_sys, list):
        sys_txt = _flatten_anthropic_blocks_text(raw_sys).strip()
        if sys_txt:
            sys_parts.append(sys_txt)

    tool_directive = build_tool_protocol_directive(tools, nonce=nonce, mode=tool_mode, forced_name=forced_tool)
    if tool_directive:
        sys_parts.append(tool_directive)

    turns: list[tuple[str, str]] = []
    media_attachments: list[dict[str, Any]] = []
    current_turn_start = 0
    for idx in range(len(raw_msgs) - 1, -1, -1):
        m_item = raw_msgs[idx]
        if isinstance(m_item, dict) and str(m_item.get("role") or "").strip().lower() == "assistant":
            current_turn_start = idx + 1
            break

    for idx, msg in enumerate(raw_msgs):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        msg_media = media_attachments if idx >= current_turn_start and role != "assistant" else None
        content = msg.get("content")
        if isinstance(content, str):
            if content:
                turns.append(("User" if role == "user" else "Model", content))
            continue
        if not isinstance(content, list):
            continue

        segs: list[str] = []
        for blk in content:
            if not isinstance(blk, dict):
                continue
            btype = str(blk.get("type") or "text").strip().lower()
            if btype in ("thinking", "redacted_thinking"):
                continue
            if btype == "text":
                txt = str(blk.get("text") or "")
                if txt:
                    segs.append(txt)
            elif btype == "tool_use":
                tid = str(blk.get("id") or "")
                tname = str(blk.get("name") or "")
                tinp = json.dumps(blk.get("input") or {}, ensure_ascii=False, separators=(",", ":"))
                segs.append(f"[Assistant Tool Call id={tid} name={tname}]\n{tinp}")
            elif btype == "tool_result":
                tid = str(blk.get("tool_use_id") or "")
                is_err = bool(blk.get("is_error"))
                res_txt = _flatten_anthropic_blocks_text(blk.get("content"), media=msg_media)
                err_tag = " error=true" if is_err else ""
                segs.append(f"[Tool Result id={tid}{err_tag}]\n{res_txt}")
            elif btype in ("image", "document"):
                doc_txt = _flatten_anthropic_blocks_text([blk], media=msg_media)
                if doc_txt:
                    segs.append(doc_txt)

        if segs:
            turns.append(("User" if role == "user" else "Model", "\n".join(segs)))

    if not turns:
        raise ProtocolApiError("anthropic", 400, "invalid_request_error", "Messages contain no usable text.")

    full_sys = "\n\n".join(sys_parts)
    turns = fit_turns_to_budget(turns, reserved=len(full_sys) + 2_000)
    if len(turns) == 1 and turns[0][0] == "User" and not full_sys:
        prompt = turns[0][1]
    else:
        blocks: list[str] = []
        if full_sys:
            blocks.append(f"[System Instruction]\n{full_sys}")
        if len(turns) == 1 and turns[0][0] == "User":
            blocks.append(turns[0][1])
        else:
            for label, txt in turns:
                blocks.append(f"[{label}]\n{txt}")
        prompt = "\n\n".join(blocks)

    # Anthropic thinking 仅在客户端显式开启 thinking (enabled / adaptive) 时返回 thinking content block
    include_thinking_block = False
    effort = (header_effort or "").strip().lower()
    thinking_cfg = body.get("thinking")
    if isinstance(thinking_cfg, dict):
        ttype = str(thinking_cfg.get("type") or "").strip().lower()
        if ttype in ("enabled", "adaptive"):
            include_thinking_block = True
            if not effort and isinstance(thinking_cfg.get("budget_tokens"), (int, float)):
                b = int(thinking_cfg["budget_tokens"])
                effort = "low" if b <= 2048 else ("medium" if b <= 8192 else ("high" if b <= 24576 else "max"))
        elif ttype == "disabled" and not effort:
            effort = "low"

    output_cfg = body.get("output_config")
    if not effort and isinstance(output_cfg, dict) and output_cfg.get("effort"):
        oc_eff = str(output_cfg["effort"]).strip().lower()
        effort = "max" if oc_eff in ("max", "xhigh") else oc_eff

    if not effort:
        effort = model_inferred_effort or (default_effort or "").strip().lower() or "auto"

    raw_stops = body.get("stop_sequences")
    stop_sequences = [s for s in raw_stops if isinstance(s, str) and s] if isinstance(raw_stops, list) else []

    return {
        "prompt": prompt,
        "effort": effort,
        "include_thoughts": include_thinking_block,
        "stop_sequences": stop_sequences,
        "tools": tools,
        "tool_nonce": nonce,
        "allowed_tool_names": {t["name"] for t in tools},
        "stream": bool(body.get("stream")),
        "media_attachments": media_attachments,
    }


# ==============================================================================
# 一键模型选择器接入 (`agx connect`) 与零污染会话接管 (`agx launch`)
# ==============================================================================

CONNECT_TARGETS = ("all", "opencode", "codex", "cursor", "cherry-studio", "claude", "agy")
LAUNCH_TARGETS = ("agy", "claude", "codex", "opencode")


def _backup_file_0600(path: Path, *, skip_if_exists: bool = False) -> Path | None:
    if not path.exists():
        return None
    bak = path.with_name(f"{path.name}.agx.bak")
    if skip_if_exists and bak.exists():
        return bak
    raw = path.read_bytes()
    fd = os.open(str(bak), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(bak, 0o600)
    return bak


def _atomic_write_user_config(path: Path, content: str, mode: int = 0o600, *, enforce_mode: bool = True) -> None:
    real_path = path.resolve() if path.is_symlink() else path
    real_path.parent.mkdir(parents=True, exist_ok=True)
    if not enforce_mode and real_path.exists():
        try:
            mode = real_path.stat().st_mode & 0o777
        except OSError:
            pass
    tmp = real_path.with_name(f".{real_path.name}.agx.tmp.{os.getpid()}")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        os.write(fd, content.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(tmp, mode)
    os.replace(str(tmp), str(real_path))


def build_opencode_provider_block(base_url: str, api_key: str, state: dict[str, Any] | None = None) -> dict[str, Any]:
    models_obj: dict[str, Any] = {}
    for slug, disp, _desc, _cat in build_account_selector_models(state):
        models_obj[slug] = {
            "name": f"agx · {disp}",
            "tool_call": True,
            "reasoning": True,
            "limit": {
                "context": 1048576,
                "output": 65536,
            },
        }
    return {
        "npm": "@ai-sdk/openai-compatible",
        "name": "agx (Gemini Web)",
        "options": {
            "baseURL": f"{base_url.rstrip('/')}/v1",
            "apiKey": api_key,
        },
        "models": models_obj,
    }


def apply_opencode_config(base_url: str, api_key: str, *, remove: bool = False, cfg_path: Path | None = None) -> tuple[Path, Path | None, bool]:
    """安全合并或移除 `~/.config/opencode/opencode.json` 中的 `provider.agx`（保留所有其它字段）。"""
    target = cfg_path or (Path.home() / ".config" / "opencode" / "opencode.json")
    data: dict[str, Any] = {}
    if target.exists():
        raw = target.read_text(encoding="utf-8").strip()
        if raw:
            loaded = json.loads(raw)
            if not isinstance(loaded, dict):
                raise ValueError(f"{target} 顶层不是 JSON 对象，已中止写入。")
            data = loaded

    providers = data.get("provider")
    already_has_agx = isinstance(providers, dict) and "agx" in providers
    if remove:
        bak_path = target.with_name(f"{target.name}.agx.bak")
        existing_bak = bak_path if bak_path.exists() else None
        if already_has_agx:
            del providers["agx"]
            _atomic_write_user_config(target, json.dumps(data, ensure_ascii=False, indent=2) + "\n", mode=0o600, enforce_mode=True)
            return target, existing_bak, True
        return target, existing_bak, False

    bak = _backup_file_0600(target, skip_if_exists=already_has_agx)
    if not isinstance(providers, dict):
        providers = {}
        data["provider"] = providers
    if "$schema" not in data:
        data["$schema"] = "https://opencode.ai/config.json"
    providers["agx"] = build_opencode_provider_block(base_url, api_key)
    _atomic_write_user_config(target, json.dumps(data, ensure_ascii=False, indent=2) + "\n", mode=0o600, enforce_mode=True)
    return target, bak, True


_CODEX_BEGIN_MARK = "# >>> agx-model-provider begin >>>"
_CODEX_END_MARK = "# <<< agx-model-provider end <<<"


def build_codex_toml_block(base_url: str, state: dict[str, Any] | None = None) -> str:
    v1_url = f"{base_url.rstrip('/')}/v1"
    best_slug = resolve_tier_selector_slug("flagship", state)
    return (
        f"{_CODEX_BEGIN_MARK}\n"
        "[model_providers.agx]\n"
        'name = "agx (Gemini Web)"\n'
        f'base_url = "{v1_url}"\n'
        'env_key = "AGX_API_KEY"\n'
        'wire_api = "responses"\n'
        "\n"
        "[profiles.agx]\n"
        'model_provider = "agx"\n'
        f'model = "{best_slug}"\n'
        f"{_CODEX_END_MARK}\n"
    )


def apply_codex_config(base_url: str, *, remove: bool = False, cfg_path: Path | None = None) -> tuple[Path, Path | None, bool]:
    """以受控标记块方式更新或移除 `~/.codex/config.toml` 中的 `[model_providers.agx]`，不破坏原有字节与注释。"""
    target = cfg_path or (Path.home() / ".codex" / "config.toml")
    existing = target.read_text(encoding="utf-8") if target.exists() else ""
    already_managed = _CODEX_BEGIN_MARK in existing

    pattern = re.compile(
        re.escape(_CODEX_BEGIN_MARK) + r".*?" + re.escape(_CODEX_END_MARK) + r"\n?",
        flags=re.DOTALL,
    )
    cleaned = pattern.sub("", existing)

    if remove:
        bak_path = target.with_name(f"{target.name}.agx.bak")
        existing_bak = bak_path if bak_path.exists() else None
        if cleaned != existing:
            _atomic_write_user_config(target, cleaned, mode=0o600, enforce_mode=True)
            return target, existing_bak, True
        return target, existing_bak, False

    if re.search(r"^\s*\[(?:model_providers|profiles)\.agx\]\s*$", cleaned, flags=re.MULTILINE):
        raise ValueError(f"{target} 中已存在手工编写的 [model_providers.agx] 或 [profiles.agx]，为避免覆盖未自动改写。")

    bak = _backup_file_0600(target, skip_if_exists=already_managed)
    sep = "" if (not cleaned or cleaned.endswith("\n\n")) else ("\n" if cleaned.endswith("\n") else "\n\n")
    updated = cleaned + sep + build_codex_toml_block(base_url)
    _atomic_write_user_config(target, updated, mode=0o600, enforce_mode=True)
    return target, bak, True


def render_connect_guide(
    target: str,
    *,
    base_url: str,
    api_key: str,
    show_secrets: bool,
) -> str:
    """渲染各客户端把 `agx` 加入底部模型选择器或 `/model` 菜单的配置说明。"""
    key_disp = api_key if show_secrets else (ga.mask_secret(api_key, False) if api_key else "<YOUR_AGX_GATEWAY_KEY>")
    v1_url = f"{base_url.rstrip('/')}/v1"
    st = ga.load_state()
    dyn_ids = " | ".join(slug for slug, _d, _desc, _c in build_account_selector_models(st)[:6])
    flagship_disp = next((d for s, d, _desc, _c in build_account_selector_models(st) if s == resolve_tier_selector_slug("flagship", st)), "Gemini Best")
    sections: list[str] = []

    if target in ("all", "cursor", "cherry-studio"):
        sections.append(
            "Cursor / Cline / Roo Code / Cherry Studio / Chatbox / LobeChat (底部模型选择器直选):\n"
            "  协议类型:          OpenAI Compatible (兼容 DeepSeek-R1 reasoning_content 思考流)\n"
            f"  Base URL:          {v1_url}\n"
            f"  API Key:           {key_disp}\n"
            f"  当前账号可选模型:   {dyn_ids}"
        )

    if target in ("all", "opencode"):
        sections.append(
            "OpenCode (`/models` 菜单与现有提供商并排热切):\n"
            "  一键写入配置:      agx connect opencode --write\n"
            "  回滚移除配置:      agx connect opencode --remove\n"
            f"  使用方式:          启动 `opencode` 后输入 `/models`，直接选择 `agx · {flagship_disp}`"
        )

    if target in ("all", "codex"):
        sections.append(
            "Codex CLI (`/model` 切换 + Responses API 工具调用):\n"
            "  零配置临时启动:    agx launch codex\n"
            "  持久化写入 profile: agx connect codex --write  (随后用 `AGX_API_KEY=... codex -p agx` 启动)"
        )

    if target in ("all", "claude"):
        sections.append(
            "Claude Code (`/model` 切换 Opus=4 Carbon Max / Sonnet=4 Neon XHigh / Haiku=4 Hydrogen):\n"
            "  零污染隔离启动:    agx launch claude   (独立隔离目录，不影响主账号 `~/.claude` 官方订阅登录态)\n"
            f"  手动环境变量:      ANTHROPIC_BASE_URL={base_url} ANTHROPIC_AUTH_TOKEN={key_disp} claude"
        )

    if target in ("all", "agy"):
        sections.append(
            "Antigravity CLI (`agy` 单会话接管 `/model`):\n"
            "  零污染隔离启动:    agx launch agy      (通过 `--settings '{\"modelProvider\":\"gemini\"}'` 单会话指向本地网关，不改 settings.json)\n"
            f"  手动环境变量:      GOOGLE_GEMINI_BASE_URL={base_url} GEMINI_API_KEY={key_disp} agy --settings '{{\"modelProvider\":\"gemini\"}}'"
        )

    return "\n\n".join(sections)


def _resolve_real_binary(cmd_name: str) -> str | None:
    """在 PATH 中定位真实可执行文件路径（避免被同名 shell alias 吞掉环境变量）。"""
    self_path = ga.get_self_entrypoint_path().resolve()
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if not entry:
            continue
        cand = Path(entry) / cmd_name
        try:
            if cand.is_file() and os.access(str(cand), os.X_OK) and cand.resolve() != self_path:
                return str(cand)
        except OSError:
            continue
    return shutil.which(cmd_name)


def _ensure_daemon_gateway_running(vg_mod: Any, pal: ga.AnsiPalette) -> tuple[dict[str, Any], dict[str, str], str]:
    """确保本地后台网关在运行，若未运行则自动拉起守护进程。"""
    cfg, _, _ = vg_mod.ensure_gateway_config()
    urls = vg_mod.build_gateway_urls(cfg)
    api_key = vg_mod.get_primary_api_key(cfg)
    if vg_mod.probe_gateway_health(urls["base_url"], timeout=0.5) is not None:
        return cfg, urls, api_key

    ns = argparse.Namespace(
        host=None,
        port=None,
        project=None,
        location=None,
        model=None,
        effort=None,
        mode=None,
        feature_mode=None,
        key_style="vertex",
        key=None,
        daemon=True,
        timeout=vg_mod.DEFAULT_GW_TIMEOUT,
        allow_unauth=False,
        show_secrets=False,
        color="auto",
    )
    rc = vg_mod._cmd_gw_start(ns)
    if rc != 0:
        raise RuntimeError(f"无法自动拉起本地网关 ({urls['base_url']})，请先运行 `agx gateway start` 排查端口占用。")
    cfg = vg_mod.load_gateway_config() or cfg
    urls = vg_mod.build_gateway_urls(cfg)
    api_key = vg_mod.get_primary_api_key(cfg)
    return cfg, urls, api_key


def _prepare_isolated_claude_dir() -> Path:
    """为 `agx launch claude` 准备 0700 独立配置目录，隔离官方 OAuth 登录态并写入免引导标记。"""
    iso_dir = ga.BASE_DIR / "harnesses" / "claude"
    iso_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(iso_dir, 0o700)

    onboarding_file = iso_dir / ".claude.json"
    if not onboarding_file.exists():
        _atomic_write_user_config(
            onboarding_file,
            json.dumps({"hasCompletedOnboarding": True}, indent=2) + "\n",
            mode=0o600,
            enforce_mode=True,
        )

    # 软链用户原有的只读 skills / commands（不复制 .credentials.json / oauth token）
    orig_claude = Path.home() / ".claude"
    for subdir_name in ("skills", "commands", "agents"):
        src = orig_claude / subdir_name
        dst = iso_dir / subdir_name
        if src.exists() and not dst.exists():
            try:
                dst.symlink_to(src)
            except OSError:
                pass
    return iso_dir


def build_launch_command_and_env(
    target: str,
    extra_args: list[str],
    *,
    base_url: str,
    api_key: str,
    model_override: str = "",
) -> tuple[list[str], dict[str, str]]:
    """构造 `agx launch <target>` 所需的子进程 argv 与隔离环境变量字典。"""
    env = dict(os.environ)
    v1_url = f"{base_url.rstrip('/')}/v1"

    if target == "agy":
        bin_path = _resolve_real_binary("agy")
        if not bin_path:
            raise FileNotFoundError("未在 PATH 中找到 `agy` (Antigravity CLI)。")
        env["GEMINI_API_KEY"] = api_key
        env["GOOGLE_GEMINI_BASE_URL"] = base_url
        cmd = [bin_path, "--settings", '{"modelProvider":"gemini"}']
        if model_override:
            cmd.extend(["--model", model_override])
        cmd.extend(extra_args)
        return cmd, env

    st = ga.load_state()
    flagship_slug = resolve_tier_selector_slug("flagship", st)
    coding_slug = resolve_tier_selector_slug("coding", st)
    fast_slug = resolve_tier_selector_slug("fast", st)

    if target == "claude":
        bin_path = _resolve_real_binary("claude")
        if not bin_path:
            raise FileNotFoundError("未在 PATH 中找到 `claude` (Claude Code CLI)。")
        iso_dir = _prepare_isolated_claude_dir()
        primary_mdl = model_override or flagship_slug
        env["CLAUDE_CONFIG_DIR"] = str(iso_dir)
        env["ANTHROPIC_BASE_URL"] = base_url
        env["ANTHROPIC_AUTH_TOKEN"] = api_key
        env.pop("ANTHROPIC_API_KEY", None)
        env["ANTHROPIC_MODEL"] = primary_mdl
        env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = flagship_slug
        env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = coding_slug
        env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = fast_slug
        env["CLAUDE_CODE_SUBAGENT_MODEL"] = fast_slug
        cmd = [bin_path]
        if model_override:
            cmd.extend(["--model", model_override])
        cmd.extend(extra_args)
        return cmd, env

    if target == "codex":
        bin_path = _resolve_real_binary("codex")
        if not bin_path:
            raise FileNotFoundError("未在 PATH 中找到 `codex` (OpenAI Codex CLI)。")
        primary_mdl = model_override or flagship_slug
        env["AGX_API_KEY"] = api_key
        env["OPENAI_BASE_URL"] = v1_url
        cmd = [
            bin_path,
            "-c", 'model_provider="agx"',
            "-c", 'model_providers.agx.name="agx"',
            "-c", f'model_providers.agx.base_url="{v1_url}"',
            "-c", 'model_providers.agx.env_key="AGX_API_KEY"',
            "-c", 'model_providers.agx.wire_api="responses"',
            "-m", primary_mdl,
        ]
        cmd.extend(extra_args)
        return cmd, env

    if target == "opencode":
        bin_path = _resolve_real_binary("opencode")
        if not bin_path:
            raise FileNotFoundError("未在 PATH 中找到 `opencode`。")
        primary_mdl = model_override or f"agx/{flagship_slug}"
        if "/" not in primary_mdl:
            primary_mdl = f"agx/{primary_mdl}"
        inline_cfg = json.dumps({"provider": {"agx": build_opencode_provider_block(base_url, api_key, st)}}, ensure_ascii=False)
        env["OPENCODE_CONFIG_CONTENT"] = inline_cfg
        cmd = [bin_path, "-m", primary_mdl]
        cmd.extend(extra_args)
        return cmd, env

    raise ValueError(f"不支持的目标客户端 '{target}'，可选: {', '.join(LAUNCH_TARGETS)}")


def _cmd_connect(args: argparse.Namespace) -> int:
    import vertex_gateway as vg

    pal = ga.get_palette(args)
    cfg, _, _ = vg.ensure_gateway_config()
    urls = vg.build_gateway_urls(cfg)
    api_key = vg.get_primary_api_key(cfg)
    base_url = urls["base_url"]
    target = args.target

    if args.start or (args.write and not args.no_start and not args.remove):
        try:
            cfg, urls, api_key = _ensure_daemon_gateway_running(vg, pal)
            base_url = urls["base_url"]
        except RuntimeError as exc:
            print(pal.error(str(exc)), file=sys.stderr)
            return 1

    if args.remove:
        if target not in ("opencode", "codex", "all"):
            print(pal.warn(f"目标 '{target}' 未写入持久配置文件，无需回滚。"))
            return 0
        targets_to_clean = ("opencode", "codex") if target == "all" else (target,)
        for t_item in targets_to_clean:
            if t_item == "opencode":
                path, _bak, changed = apply_opencode_config(base_url, api_key, remove=True)
            else:
                path, _bak, changed = apply_codex_config(base_url, remove=True)
            if changed:
                print(pal.ok(f"✓ 已从 {path} 移除 agx 模型提供商配置。"))
            else:
                print(pal.meta(f"• {path} 中不存在 agx 配置，跳过。"))
        return 0

    if args.write:
        if target not in ("opencode", "codex", "all"):
            print(
                pal.warn(
                    f"目标 '{target}' 为 GUI 设置项或推荐零污染启动（`agx launch {target}`），不直接改写其全局文件；下方为即用配置："
                )
            )
        else:
            targets_to_write = ("opencode", "codex") if target == "all" else (target,)
            for t_item in targets_to_write:
                try:
                    if t_item == "opencode":
                        path, bak, _ = apply_opencode_config(base_url, api_key, remove=False)
                    else:
                        path, bak, _ = apply_codex_config(base_url, remove=False)
                    bak_note = f" (原文件已备份至 {bak})" if bak else ""
                    print(pal.ok(f"✓ 已将 agx 模型列表写入 {path}{bak_note}"))
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    print(pal.error(f"写入 {t_item} 配置失败: {exc}"), file=sys.stderr)
                    return 1

    alive = vg.probe_gateway_health(base_url) is not None
    print(pal.header(f"agx 模型选择器网关接入指南 ({'运行中' if alive else '未启动'}: {base_url})"))
    print(
        render_connect_guide(
            target,
            base_url=base_url,
            api_key=api_key,
            show_secrets=bool(args.show_secrets),
        )
    )
    if not alive:
        print(pal.warn("\n提示: 本地网关当前未运行，使用前请执行 `agx gateway start --daemon`（或加 `--start`）。"))
    return 0


def _cmd_launch(args: argparse.Namespace) -> int:
    import vertex_gateway as vg

    pal = ga.get_palette(args)
    extra = list(getattr(args, "extra_client_args", None) or [])
    if extra and extra[0] == "--":
        extra = extra[1:]

    if args.dry_run:
        cfg, _, _ = vg.ensure_gateway_config()
        urls = vg.build_gateway_urls(cfg)
        api_key = vg.get_primary_api_key(cfg)
    else:
        try:
            cfg, urls, api_key = _ensure_daemon_gateway_running(vg, pal)
        except RuntimeError as exc:
            print(pal.error(str(exc)), file=sys.stderr)
            return 1

    try:
        cmd, env = build_launch_command_and_env(
            args.client,
            extra,
            base_url=urls["base_url"],
            api_key=api_key,
            model_override=args.model or "",
        )
    except (FileNotFoundError, ValueError) as exc:
        print(pal.error(str(exc)), file=sys.stderr)
        return 1

    if args.dry_run:
        masked = ga.mask_secret(api_key, False)
        safe_cmd = " ".join(shlex.quote(c).replace(api_key, masked) for c in cmd)
        print(pal.header(f"Dry-Run: agx launch {args.client}"))
        print(f"Gateway URL: {urls['base_url']}")
        print(f"Exec Command: {safe_cmd}")
        return 0

    proc = subprocess.run(cmd, env=env, check=False)
    return int(proc.returncode)


def register_bridge_subparsers(
    subparsers: argparse._SubParsersAction[Any],
    add_color_fn: Callable[[argparse.ArgumentParser], None],
) -> None:
    """向主 CLI 注册 `connect` 与 `launch`（别名 `wrap`）子命令。"""
    p_conn = subparsers.add_parser(
        "connect",
        allow_abbrev=False,
        help="将 agx 接入 Cursor / Cherry Studio / OpenCode / Codex / Claude / AGY 的 `/model` 模型选择器",
    )
    p_conn.add_argument(
        "target",
        nargs="?",
        default="all",
        choices=CONNECT_TARGETS,
        help="目标客户端（默认 all 输出全部配置指南）",
    )
    p_conn.add_argument("--write", action="store_true", help="非破坏性合并写入本地配置文件（支持 opencode / codex，自动生成 .agx.bak 备份）")
    p_conn.add_argument("--remove", action="store_true", help="精准回滚移除由 agx connect 写入的提供商配置块")
    p_conn.add_argument("--start", action="store_true", help="同时确保本地 `agx gateway` 后台守护进程已启动")
    p_conn.add_argument("--no-start", action="store_true", help="配合 --write 时不自动拉起后台网关")
    p_conn.add_argument("--show-secrets", action="store_true", help="在输出中展示完整明文本地网关 API Key")
    add_color_fn(p_conn)
    p_conn.set_defaults(func=_cmd_connect)

    p_launch = subparsers.add_parser(
        "launch",
        aliases=["wrap"],
        allow_abbrev=False,
        help="自动拉起本地网关并以零污染隔离环境启动 agy / claude / codex / opencode（会话内 `/model` 直走 agx）",
    )
    p_launch.add_argument("client", choices=LAUNCH_TARGETS, help="要启动的客户端 CLI (agy / claude / codex / opencode)")
    p_launch.add_argument("-m", "--model", default="", help="指定初始模型（如 gemini-4-carbon-max / gemini-4-neon-xhigh）")
    p_launch.add_argument("--dry-run", action="store_true", help="仅打印隔离启动参数而不实际执行目标进程")
    add_color_fn(p_launch)
    p_launch.set_defaults(func=_cmd_launch)
