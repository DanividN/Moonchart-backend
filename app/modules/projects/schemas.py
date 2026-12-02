from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class InstrumentTrackBase(BaseModel):
    instrument_type: str
    difficulty: str
    track_metadata: dict[str, Any] = {}


class InstrumentTrackCreate(InstrumentTrackBase):
    pass


class InstrumentTrackResponse(InstrumentTrackBase):
    id: UUID
    project_id: UUID

    model_config = ConfigDict(from_attributes=True)


class ProjectBase(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    artist: str = Field(min_length=1, max_length=200)
    bpm_base: float = Field(default=120.0, ge=20.0, le=400.0)
    visibility: str = "private"


class ProjectCreate(ProjectBase):
    chart_data: dict[str, Any] | None = None


class ProjectUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    artist: str | None = Field(default=None, min_length=1, max_length=200)
    bpm_base: float | None = Field(default=None, ge=20.0, le=400.0)
    visibility: str | None = None
    chart_data: dict[str, Any] | None = None


class ProjectResponse(ProjectBase):
    id: UUID
    owner_id: UUID
    chart_data: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime
    tracks: list[InstrumentTrackResponse] = []

    model_config = ConfigDict(from_attributes=True)
