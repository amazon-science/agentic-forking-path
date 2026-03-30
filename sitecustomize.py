# sitecustomize.py
# Auto-imported by Python if present on sys.path. We use it to inject
# long Bedrock timeouts for BOTH boto3 (sync) and aiobotocore (async).

from __future__ import annotations
import os
import types
import hashlib
import json
import threading
import time
from typing import Any, Dict, List, Tuple

import boto3 as _boto3

# Tunables - Increased defaults for better reliability with long-running operations
# Using DeepSeek-friendly timeouts by default since they work for all models
READ_TIMEOUT = int(os.environ.get("BEDROCK_READ_TIMEOUT", "10800"))   # 3 hours default (DeepSeek needs this)
CONNECT_TIMEOUT = int(os.environ.get("BEDROCK_CONNECT_TIMEOUT", "180"))  # 3 minutes
MAX_ATTEMPTS = int(os.environ.get("BEDROCK_MAX_ATTEMPTS", "15"))         # More retries (DeepSeek needs this)
RETRY_MODE = os.environ.get("BEDROCK_RETRY_MODE", "adaptive")            # Adaptive retry mode

# ---- boto3 (sync) patch ----------------------------------------------------
try:
    import boto3
    from botocore.config import Config

    _BOTO_CFG = Config(
        read_timeout=READ_TIMEOUT,
        connect_timeout=CONNECT_TIMEOUT,
        retries={"max_attempts": MAX_ATTEMPTS, "mode": RETRY_MODE},
    )

    _orig_boto3_client = boto3.client

    def _patched_boto3_client(service_name, *args, **kwargs):
        if service_name == "bedrock-runtime":
            cfg = kwargs.get("config")
            kwargs["config"] = _BOTO_CFG if cfg is None else _BOTO_CFG.merge(cfg)
        return _orig_boto3_client(service_name, *args, **kwargs)

    boto3.client = _patched_boto3_client
except Exception:
    # Don't fail if boto3 isn't imported yet
    pass

# ---- aiobotocore (async) patch ---------------------------------------------
# Inspect uses aiobotocore AioSession for async calls.
try:
    import aiobotocore.session as aio_session_mod
    from botocore.config import Config as _Config

    _AIO_CFG = _Config(
        read_timeout=READ_TIMEOUT,
        connect_timeout=CONNECT_TIMEOUT,
        retries={"max_attempts": MAX_ATTEMPTS, "mode": RETRY_MODE},
    )

    # Patch AioSession.create_client to merge our Config
    _orig_AioSession = aio_session_mod.AioSession
    _orig_create_client = _orig_AioSession.create_client

    def _patched_create_client(self, service_name, *args, **kwargs):
        if service_name == "bedrock-runtime":
            cfg = kwargs.get("config")
            kwargs["config"] = _AIO_CFG if cfg is None else _AIO_CFG.merge(cfg)
        return _orig_create_client(self, service_name, *args, **kwargs)

    # Create a new subclass that overrides create_client
    class _PatchedAioSession(_orig_AioSession):  # type: ignore[misc]
        def create_client(self, service_name, *args, **kwargs):
            return _patched_create_client(self, service_name, *args, **kwargs)

    # Replace the symbol AI uses
    aio_session_mod.AioSession = _PatchedAioSession

except Exception:
    # Keep silent if aiobotocore isn't present yet
    pass




################### THIS IS THE SHIM FOR TRANSPARENT BEDROCK PROMPT CACHING ####################
# sitecustomize.py  (load order: this file is auto-imported by Python; you already `import sitecustomize`)

try:
    # ---- Tuning knobs ----
    PROMOTE_EVERY_N_TURNS = 4    # grow cached prefix every N calls in a given conversation
    KEEP_RECENT_PAIRS = 2        # keep last K (user,assistant) pairs dynamic
    CACHE_TTL_SECONDS = 300      # ~5 min Bedrock prompt-cache TTL (sliding)

    # ---- Internal state (per process) ----
    _lock = threading.Lock()
    _sessions: Dict[str, Dict[str, Any]] = {}  # key -> {turns, last_promoted_len, last_hit_ts}

    # Get the current client function (which may already be patched with timeouts)
    _current_client = boto3.client

    def _session_key(model_id: str, system_blocks: List[Dict[str, Any]], messages: List[Dict[str, Any]]) -> str:
        # Use first system text + first user text as a cheap convo fingerprint
        sys_text = ""
        if system_blocks:
            blk = system_blocks[0]
            sys_text = blk.get("text") or _coalesce_system_block(blk)
        first_user = ""
        for m in messages:
            if m.get("role") == "user":
                first_user = _coalesce_text(m)
                break
        h = hashlib.sha256((model_id + "\n" + sys_text + "\n" + first_user).encode("utf-8")).hexdigest()
        return h

    def _coalesce_system_block(b: Dict[str, Any]) -> str:
        # Bedrock system blocks are usually {"text": "..."} already
        # Fallback for odd shapes:
        if "text" in b:
            return str(b["text"])
        return json.dumps(b, separators=(",", ":"), sort_keys=True)

    def _coalesce_text(m: Dict[str, Any]) -> str:
        c = m.get("content", "")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            texts = [blk.get("text") for blk in c if isinstance(blk, dict) and "text" in blk]
            return "\n".join(t for t in texts if t)
        return str(c)

    def _serialize_chat(turns: List[Dict[str, Any]]) -> str:
        # Deterministic, timestamp-free, role-tagged
        buf = []
        for m in turns:
            role = m.get("role", "user")
            buf.append(f"[{role}] { _coalesce_text(m).strip() }")
        return "\n\n".join(buf)

    class _BedrockClientProxy:
        def __init__(self, real):
            self._real = real

        # Delegate all unknown attrs to real client
        def __getattr__(self, name):
            return getattr(self._real, name)

        def converse(self, **kwargs):
            # Expect kwargs: modelId, system=[...], messages=[...], inferenceConfig={...}
            model_id = kwargs.get("modelId") or kwargs.get("model_id")
            system = kwargs.get("system") or []
            messages = kwargs.get("messages") or []

            # Skip caching for models that don't support it (like Deepseek)
            if model_id and ('deepseek' in model_id.lower()):
                return self._real.converse(**kwargs)
                
            # # Handle Nova models' token limit (max 10,000 tokens, use 9,000 for safety)
            # if model_id and ('nova' in model_id.lower()):
            #     inference_config = kwargs.get("inferenceConfig", {})
            #     max_tokens = inference_config.get("maxTokens", 16000)
            #     if max_tokens > 9000:
            #         # Create a copy of kwargs to avoid modifying the original
            #         kwargs = dict(kwargs)
            #         inference_config = dict(inference_config)
            #         inference_config["maxTokens"] = 9000
            #         kwargs["inferenceConfig"] = inference_config

            # Compute a session key to track promotion cadence per conversation
            key = _session_key(model_id or "", system, messages)

            with _lock:
                s = _sessions.get(key)
                now = time.time()
                if not s:
                    s = {"turns": 0, "last_promoted_len": 0, "last_hit_ts": now}
                    _sessions[key] = s
                s["turns"] += 1
                s["last_hit_ts"] = now

                # Heartbeat: if nearing TTL, force a promotion to rewrite cache before expiry
                heartbeat = (now - s.get("last_heartbeat_ts", 0)) > (CACHE_TTL_SECONDS / 2)
                if heartbeat:
                    s["last_heartbeat_ts"] = now

                # Choose how much of the dialog to promote into the cached prefix:
                keep_msgs = 2 * max(0, KEEP_RECENT_PAIRS)  # approx msgs for K pairs
                stable_tail_start = max(0, len(messages) - keep_msgs)
                target_promote = stable_tail_start

                should_promote = (s["turns"] % PROMOTE_EVERY_N_TURNS == 0) or heartbeat
                if should_promote:
                    s["last_promoted_len"] = max(s["last_promoted_len"], target_promote)

                promote_until = s["last_promoted_len"]

            # Build new system prefix: existing system + serialized early dialog + cachePoint
            new_system = list(system)
            if promote_until > 0:
                new_system.append({"text": _serialize_chat(messages[:promote_until])})
            new_system.append({"cachePoint": {"type": "default"}})

            new_kwargs = dict(kwargs)
            new_kwargs["system"] = new_system
            new_kwargs["messages"] = messages[promote_until:]

            return self._real.converse(**new_kwargs)

    def client(service_name, *a, **kw):
        real = _current_client(service_name, *a, **kw)
        if service_name == "bedrock-runtime":
            return _BedrockClientProxy(real)
        return real

    # Install the caching wrapper on top of any existing patches
    boto3.client = client

except Exception:
    # Keep silent if boto3 or other dependencies aren't available or if patching fails
    pass
