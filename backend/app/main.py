from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routes import analytics, auth, cameras, dashboard, events, members, rules
from app.config import settings
from app.db.database import Base, SessionLocal, engine
from app.db.seed import seed_initial_data


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        seed_initial_data(db)
    finally:
        db.close()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description=(
        "ALL Rack AI-Powered Gym Compliance & Reward Platform Web MVP Backend "
        "powered by YOLOv8s (ALL_Rack_YOLOv8s_baselineB.pt)."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

media_path = Path(settings.media_dir)
media_path.mkdir(parents=True, exist_ok=True)
app.mount("/media", StaticFiles(directory=str(media_path)), name="media")

app.include_router(auth.router)
app.include_router(dashboard.router)
app.include_router(cameras.router)
app.include_router(events.router)
app.include_router(members.router)
app.include_router(rules.router)
app.include_router(analytics.router)


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.version,
        "mvp_cameras": ["CAM_01", "CAM_02", "CAM_03"],
    }


@app.websocket("/ws/events")
async def websocket_events(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            msg = await ws.receive_text()
            await ws.send_json({"type": "ack", "received": msg})
    except WebSocketDisconnect:
        pass
