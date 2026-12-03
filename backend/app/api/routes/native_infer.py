from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from app.services import native_infer

router = APIRouter(prefix="/api/native-infer", tags=["native-infer"])


def _create_response_from_cached(model_id: str) -> dict:
    found = native_infer.session_has(model_id)
    if not found:
        raise HTTPException(status_code=404, detail="session not found")
    return {k: v for k, v in found.items() if k != "found"}


@router.get("/health")
def native_health():
    return native_infer.health_payload()


@router.get("/has")
def native_has(id: str):
    found = native_infer.session_has(id)
    if found:
        return found
    return {"found": False}


@router.post("/create")
async def native_create(request: Request, id: str | None = None):
    if id and native_infer.session_has(id):
        return _create_response_from_cached(id)

    try:
        body = await request.body()
    except ClientDisconnect:
        if id and native_infer.session_has(id):
            return _create_response_from_cached(id)
        raise HTTPException(status_code=400, detail="client disconnected before upload") from None

    if not body:
        if id and native_infer.session_has(id):
            return _create_response_from_cached(id)
        raise HTTPException(status_code=400, detail="empty model upload")

    try:
        digest, meta = await run_in_threadpool(native_infer.load_or_get, body, id)
        return {"id": digest, **meta}
    except ClientDisconnect:
        if id and native_infer.session_has(id):
            return _create_response_from_cached(id)
        raise HTTPException(status_code=400, detail="client disconnected during upload") from None
    except Exception as exc:
        if id and native_infer.session_has(id):
            return _create_response_from_cached(id)
        raise HTTPException(status_code=400, detail=f"model load failed: {exc}") from None


@router.post("/run")
async def native_run(
    request: Request,
    id: str,
    input: str = "",
    shape: str = "",
):
    body = await request.body()
    try:
        raw, out_name, dims = await run_in_threadpool(
            native_infer.run_inference, id, body, input, shape
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="session not found") from None
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return Response(
        content=raw,
        media_type="application/octet-stream",
        headers={"X-Output-Name": out_name, "X-Output-Dims": dims},
    )


infer_router = APIRouter(prefix="/api", tags=["native-infer"])


@infer_router.get("/calibration")
def calibration_get():
    return {}


@infer_router.post("/calibration")
async def calibration_post(request: Request):
    if request.headers.get("content-length", "0") != "0":
        try:
            await request.body()
        except ClientDisconnect:
            pass
    return {}


@infer_router.post("/infer")
async def infer_frame(
    request: Request,
    id: str,
    input: str = "",
    shape: str = "",
):
    """Alias for Live Lab frame inference on the backend."""
    return await native_run(request, id=id, input=input, shape=shape)