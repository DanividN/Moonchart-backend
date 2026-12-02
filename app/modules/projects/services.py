from uuid import UUID

from sqlalchemy import delete, desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.audio_processor.models import AudioAsset, ProcessingJob
from app.modules.projects.models import Project
from app.modules.projects.schemas import ProjectCreate, ProjectUpdate


async def get_projects_by_user(
    db: AsyncSession, user_id: UUID, skip: int = 0, limit: int = 100
) -> list[Project]:
    result = await db.execute(
        select(Project)
        .where(Project.owner_id == user_id)
        .order_by(desc(Project.updated_at))
        .offset(skip)
        .limit(limit)
    )
    return list(result.scalars().all())


async def create_project(db: AsyncSession, project_in: ProjectCreate, user_id: UUID) -> Project:
    db_project = Project(
        owner_id=user_id,
        title=project_in.title,
        artist=project_in.artist,
        bpm_base=project_in.bpm_base,
        visibility=project_in.visibility,
        chart_data=project_in.chart_data,
    )
    db.add(db_project)
    await db.commit()
    await db.refresh(db_project)
    return db_project


async def get_project(db: AsyncSession, project_id: UUID) -> Project | None:
    result = await db.execute(select(Project).where(Project.id == project_id))
    return result.scalars().first()


async def update_project(
    db: AsyncSession, project: Project, project_in: ProjectUpdate
) -> Project:
    update_data = project_in.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(project, field, value)
    await db.commit()
    await db.refresh(project)
    return project


async def delete_project(db: AsyncSession, project: Project) -> None:
    await db.execute(delete(ProcessingJob).where(ProcessingJob.project_id == project.id))
    await db.execute(delete(AudioAsset).where(AudioAsset.project_id == project.id))
    await db.delete(project)
    await db.commit()
