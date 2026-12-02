from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_current_user
from app.core.database import get_db
from app.modules.projects import schemas, services
from app.modules.projects.models import Project
from app.modules.users.models import User

router = APIRouter()


async def _get_owned_project(
    project_id: UUID, current_user: User, db: AsyncSession
) -> Project:
    project = await services.get_project(db=db, project_id=project_id)
    if not project:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found")
    if project.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to access this project",
        )
    return project


@router.post("/", response_model=schemas.ProjectResponse, status_code=status.HTTP_201_CREATED)
async def create_project(
    project_in: schemas.ProjectCreate,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    return await services.create_project(db=db, project_in=project_in, user_id=current_user.id)


@router.get("/", response_model=list[schemas.ProjectResponse])
async def list_projects(
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
    skip: int = 0,
    limit: int = 100,
):
    return await services.get_projects_by_user(db=db, user_id=current_user.id, skip=skip, limit=limit)


@router.get("/{project_id}", response_model=schemas.ProjectResponse)
async def get_project(
    project_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    return await _get_owned_project(project_id, current_user, db)


@router.put("/{project_id}", response_model=schemas.ProjectResponse)
async def update_project(
    project_id: UUID,
    project_in: schemas.ProjectUpdate,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    project = await _get_owned_project(project_id, current_user, db)
    return await services.update_project(db=db, project=project, project_in=project_in)


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_project(
    project_id: UUID,
    current_user: Annotated[User, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_db)],
):
    project = await _get_owned_project(project_id, current_user, db)
    await services.delete_project(db=db, project=project)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
