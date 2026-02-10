from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response

from api.services import image_service

router = APIRouter(prefix="/api/documents/{doc_id}/redactions", tags=["redactions"])


@router.get("/{idx}/edges/{edge_type}/image")
async def get_edge_image(doc_id: str, idx: int, edge_type: str,
                         variant: str = Query("raw")):
    if edge_type not in ("left", "right", "top", "bottom"):
        raise HTTPException(400, "edge_type must be left, right, top, or bottom")
    if variant not in ("raw", "enhanced", "filtered", "normalized", "inverted"):
        raise HTTPException(400, "variant must be raw, enhanced, filtered, normalized, or inverted")

    path = image_service.get_edge_image_path(doc_id, idx, edge_type, variant)
    if path is None:
        raise HTTPException(404, "Edge image not found")
    return FileResponse(path, media_type="image/png")


@router.get("/{idx}/artifacts")
async def get_artifact_image(doc_id: str, idx: int,
                             variant: str = Query("only")):
    path = image_service.get_artifact_image_path(doc_id, idx, variant)
    if path is None:
        raise HTTPException(404, "Artifact image not found")
    return FileResponse(path, media_type="image/png")


@router.get("/{idx}/overlay")
async def get_overlay_image(doc_id: str, idx: int):
    path = image_service.get_overlay_image_path(doc_id, idx)
    if path is None:
        raise HTTPException(404, "Overlay image not found")
    return FileResponse(path, media_type="image/png")


@router.get("/{idx}/collision_mask")
async def get_collision_mask(doc_id: str, idx: int):
    path = image_service.get_collision_mask_path(doc_id, idx)
    if path is None:
        raise HTTPException(404, "Collision mask not found")
    return FileResponse(path, media_type="image/png")


@router.get("/{idx}/preview")
async def get_preview_image(doc_id: str, idx: int,
                            opacity: float = Query(0.2, ge=0.0, le=1.0)):
    png_bytes = image_service.generate_preview_image(doc_id, idx,
                                                     redaction_opacity=opacity)
    if png_bytes is None:
        raise HTTPException(404, "Preview image could not be generated")
    return Response(content=png_bytes, media_type="image/png")
