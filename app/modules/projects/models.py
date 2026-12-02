from datetime import datetime, timezone
import uuid

from sqlalchemy import ForeignKey
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.database import Base


def _naive_utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    owner_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id"), index=True)
    title: Mapped[str]
    artist: Mapped[str]
    bpm_base: Mapped[float | None] = mapped_column(default=None)
    visibility: Mapped[str] = mapped_column(default="private")  # 'private' or 'public'
    chart_data: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=_naive_utc_now)
    updated_at: Mapped[datetime] = mapped_column(default=_naive_utc_now, onupdate=_naive_utc_now)

    tracks: Mapped[list["InstrumentTrack"]] = relationship(
        "InstrumentTrack",
        cascade="all, delete-orphan",
        lazy="selectin",
    )


class InstrumentTrack(Base):
    __tablename__ = "instruments_tracks"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id"), index=True)
    instrument_type: Mapped[str]  # e.g., 'guitar', 'bass', 'drums'
    difficulty: Mapped[str]  # e.g., 'expert', 'hard'
    track_metadata: Mapped[dict] = mapped_column(JSONB, default=dict)
