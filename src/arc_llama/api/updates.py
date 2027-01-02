"""Package update notice requested independently from dashboard status."""

import asyncio
from typing import Any

from fastapi import Depends, FastAPI, Request

from arc_llama.bline_runtime import refresh_releases
from arc_llama.update_notice import CHECK_INTERVAL, check_for_update, updates_enabled


def register_update_routes(app: FastAPI, *, require_admin: Any) -> None:
    @app.get("/admin/update-notice")
    async def update_notice(request: Request, _auth: None = Depends(require_admin)) -> dict[str, Any]:
        cfg = request.app.state.cfg
        if cfg.bline.image and updates_enabled(cfg):
            await asyncio.to_thread(refresh_releases, cfg, max_age=CHECK_INTERVAL)
        return {"update": await check_for_update(cfg)}
