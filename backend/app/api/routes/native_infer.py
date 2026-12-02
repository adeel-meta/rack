from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from app.services import native_infer

router = APIRouter(prefix="/api/native-infer", tags=["native-infer"])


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
    body = await request.body()
    try:
        digest, meta = await run_in_threadpool(native_infer.load_or_get, body, id)
        return {"id": digest, **meta}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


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


@infer_router.post("/infer")
async def infer_frame(
    request: Request,
    id: str,
    input: str = "",
    shape: str = "",
):
    """Alias for Live Lab frame inference on the backend."""
    return await native_run(request, id=id, input=input, shape=shape)