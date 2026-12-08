from typing import Literal

from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    image_base64: str = Field(min_length=4, max_length=5_600_000)
    steps: int = Field(default=6, ge=1, le=30)
    resolution: Literal[32, 64, 96] = 64
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    priority: Literal["online", "bulk"] = "online"
    queue_timeout_s: float = Field(default=8.0, gt=0, le=60)
