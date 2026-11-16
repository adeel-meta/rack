from fastapi import APIRouter, HTTPException

from app.config import settings
from app.schemas import LoginRequest, LoginResponse

router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login", response_model=LoginResponse)
def login_operator(payload: LoginRequest):
    if not payload.email or len(payload.password) < 6:
        raise HTTPException(status_code=400, detail="Valid operator email and security key required")
    return LoginResponse(
        authenticated=True,
        operator_email=payload.email,
        operator_role="Admin (Shift Lead)",
        version=settings.version,
        token="allrack-edge-operator-jwt-v1",
    )
