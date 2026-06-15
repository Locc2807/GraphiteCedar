"""Langflow file upload helper.

Wraps the Langflow ``/api/v1/upload/{flow_id}`` endpoint using the
``langflow_sdk.Client``'s own authenticated HTTP client (no raw HTTP
calls outside the SDK).

Returns the tweak dict that Read File components must receive — the
Langflow server resolves the uploaded file path and the Read File
component consumes it.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from langflow_sdk import Client as LangflowClient

logger = logging.getLogger(__name__)


def upload_to_flow(
    sdk: "LangflowClient",
    flow_id: str,
    file_path: "Path | str",
    *,
    file_component_id: str,
) -> dict[str, dict[str, str]]:
    """Upload *file_path* to Langflow and return the tweaks for Read File.

    Args:
        sdk: The ``langflow_sdk.Client`` instance — provides the auth headers.
        flow_id: Target flow ID (used as the upload scope).
        file_path: Absolute path to the file to upload.
        file_component_id: The flow's Read File component node_id.  After
            upload, the tweak sets the component's ``path`` input.

    Returns:
        ``{file_component_id: {"path": <uploaded_path>}}`` ready to pass as
        ``tweaks`` to ``client.run(flow_id, ...)``.
    """
    # Reach into the SDK's pre-configured httpx.Client so we keep the API-key
    # header and base_url wiring the SDK already established — this is the
    # same wire the SDK uses for its own API calls.
    http = getattr(sdk, "_http", None)
    if http is None:
        raise RuntimeError(
            "langflow_sdk.Client has no internal HTTP client; cannot upload"
        )

    base_url = getattr(sdk, "_base_url", "").rstrip("/")
    url = f"{base_url}/api/v1/files/upload/{flow_id}"
    path_str = str(file_path)
    # Temporarily remove ``content-type: application/json`` so that httpx
    # generates the correct ``multipart/form-data`` boundary for file uploads.
    # Restore it after the request so other SDK calls are unaffected.
    saved_ct = http.headers.pop("content-type", None)
    try:
        with open(path_str, "rb") as fp:
            resp = http.post(url, files={"file": fp})
    finally:
        if saved_ct is not None:
            http.headers["content-type"] = saved_ct
    if resp.status_code not in {200, 201}:
        raise RuntimeError(
            f"langflow upload failed: HTTP {resp.status_code}: {resp.text[:200]}"
        )
    body: dict[str, Any] = resp.json()
    uploaded_path = body.get("file_path")
    if not uploaded_path:
        raise RuntimeError(
            f"langflow upload returned no file_path: {body!r}"
        )
    logger.info("uploaded %s -> %s", path_str, uploaded_path)
    return {file_component_id: {"path": uploaded_path}}
