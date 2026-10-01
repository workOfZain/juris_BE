from __future__ import annotations

from datetime import datetime
import re
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies.auth import get_current_active_user
from app.database.session import get_db
from app.models.activity_log import ActivityLog
from app.models.conversation import Conversation
from app.models.document import Document
from app.models.matter import Matter
from app.models.user import User
from app.models.work_item import WorkItem
from app.rag.qdrant_retriever import QdrantRetriever

router = APIRouter(tags=["Workspace"])
SEARCH_STOP_WORDS = {"about", "from", "what", "where", "which", "with", "under", "into", "pakistan", "pakistani", "legal", "law", "case", "cases", "authority", "authorities"}


class WorkItemCreate(BaseModel):
    matter_id: UUID
    kind: str = Field(pattern="^(task|hearing)$")
    title: str = Field(min_length=1, max_length=255)
    description: str | None = None
    priority: str = Field(default="medium", pattern="^(low|medium|high)$")
    due_at: datetime | None = None


class WorkItemUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = None
    status: str | None = Field(default=None, pattern="^(open|done|cancelled)$")
    priority: str | None = Field(default=None, pattern="^(low|medium|high)$")
    due_at: datetime | None = None


class WorkItemResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    matter_id: UUID
    kind: str
    title: str
    description: str | None
    status: str
    priority: str
    due_at: datetime | None
    created_at: datetime
    matter: dict | None = None

    @classmethod
    def from_item(cls, item: WorkItem):
        return cls.model_validate({
            "id": item.id, "matter_id": item.matter_id, "kind": item.kind,
            "title": item.title, "description": item.description, "status": item.status,
            "priority": item.priority, "due_at": item.due_at, "created_at": item.created_at,
            "matter": {"id": item.matter.id, "title": item.matter.title} if item.matter else None,
        })


@router.get("/search")
async def search_workspace(q: str = Query(min_length=2, max_length=200), current_user: User = Depends(get_current_active_user), db: AsyncSession = Depends(get_db)):
    term = f"%{q.strip()}%"
    matters = (await db.scalars(select(Matter).where(Matter.owner_id == current_user.id, or_(Matter.title.ilike(term), Matter.description.ilike(term))).limit(6))).all()
    conversations = (await db.scalars(select(Conversation).where(Conversation.user_id == current_user.id, Conversation.title.ilike(term)).limit(6))).all()
    documents = (await db.scalars(select(Document).where(Document.owner_id == current_user.id, Document.filename.ilike(term)).limit(6))).all()
    items = ([{"id": str(x.id), "type": "matter", "title": x.title, "href": f"/matter/{x.id}"} for x in matters]
        + [{"id": str(x.id), "type": "conversation", "title": x.title, "href": f"/conversation/{x.id}"} for x in conversations]
        + [{"id": str(x.id), "type": "document", "title": x.filename, "href": f"/matter/{x.matter_id}"} for x in documents])
    try:
        legal = await QdrantRetriever().search(query=q.strip(), user_id=str(current_user.id), limit=5, prefer_legal_corpus=True)
        section_match = re.search(r"\b(?:section|sec\.?|s\.?)\s*(\d+[a-z]?(?:[-–][a-z0-9]+)?)", q.strip(), re.IGNORECASE)
        section_token = re.sub(r"[^a-z0-9]", "", section_match.group(1).lower()) if section_match else None
        tokens = [token.lower() for token in re.findall(r"[a-z0-9]{3,}", q) if token.lower() not in SEARCH_STOP_WORDS]
        seen_authorities: set[str] = set()
        for chunk in legal.chunks:
            searchable = " ".join([chunk.title or "", chunk.law_name or "", chunk.filename or "", chunk.heading or "", " ".join(chunk.sections), chunk.text]).lower()
            normalized = re.sub(r"[^a-z0-9]", "", searchable)
            if section_token and section_token not in normalized:
                continue
            if not section_token and tokens and not any(token in searchable for token in tokens):
                continue
            identity = chunk.document_id or chunk.filename or chunk.id
            if identity in seen_authorities:
                continue
            seen_authorities.add(identity)
            items.append({"id": chunk.document_id or chunk.id, "type": "authority", "title": chunk.title or chunk.law_name or chunk.filename or "Legal authority", "filename": chunk.filename, "citation": ", ".join(chunk.sections[:3]), "href": None})
    except Exception:
        # Keep workspace search useful if corpus embeddings or Qdrant are unavailable.
        pass
    return {"items": items}


@router.get("/notifications")
async def notifications(current_user: User = Depends(get_current_active_user), db: AsyncSession = Depends(get_db), limit: int = Query(default=20, ge=1, le=50)):
    rows = (await db.scalars(select(ActivityLog).where(ActivityLog.user_id == current_user.id).order_by(ActivityLog.created_at.desc()).limit(limit))).all()
    return {"items": [{"id": str(x.id), "title": x.summary, "type": x.action, "created_at": x.created_at, "read": True} for x in rows]}


@router.get("/work-items")
async def list_work_items(kind: str | None = None, current_user: User = Depends(get_current_active_user), db: AsyncSession = Depends(get_db)):
    stmt = select(WorkItem).where(WorkItem.owner_id == current_user.id)
    if kind in {"task", "hearing"}: stmt = stmt.where(WorkItem.kind == kind)
    items = (await db.scalars(stmt.order_by(WorkItem.due_at.asc().nullslast()))).all()
    return {"items": [WorkItemResponse.from_item(item) for item in items]}


@router.post("/work-items", status_code=status.HTTP_201_CREATED)
async def create_work_item(payload: WorkItemCreate, current_user: User = Depends(get_current_active_user), db: AsyncSession = Depends(get_db)):
    matter = await db.scalar(select(Matter).where(Matter.id == payload.matter_id, Matter.owner_id == current_user.id))
    if matter is None: raise HTTPException(status_code=404, detail="Matter not found.")
    item = WorkItem(owner_id=current_user.id, **payload.model_dump())
    db.add(item); await db.commit(); await db.refresh(item)
    return WorkItemResponse.from_item(item)


@router.patch("/work-items/{item_id}")
async def update_work_item(item_id: UUID, payload: WorkItemUpdate, current_user: User = Depends(get_current_active_user), db: AsyncSession = Depends(get_db)):
    item = await db.scalar(select(WorkItem).where(WorkItem.id == item_id, WorkItem.owner_id == current_user.id))
    if item is None: raise HTTPException(status_code=404, detail="Work item not found.")
    for key, value in payload.model_dump(exclude_unset=True).items(): setattr(item, key, value)
    await db.commit(); await db.refresh(item)
    return WorkItemResponse.from_item(item)


@router.delete("/work-items/{item_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_work_item(item_id: UUID, current_user: User = Depends(get_current_active_user), db: AsyncSession = Depends(get_db)):
    item = await db.scalar(select(WorkItem).where(WorkItem.id == item_id, WorkItem.owner_id == current_user.id))
    if item is None:
        raise HTTPException(status_code=404, detail="Work item not found.")
    await db.delete(item)
    await db.commit()


@router.get("/dashboard/summary")
async def dashboard_summary(current_user: User = Depends(get_current_active_user), db: AsyncSession = Depends(get_db)):
    result = await list_work_items(None, current_user, db)
    return {"tasks": [x for x in result["items"] if x.kind == "task" and x.status == "open"], "calendar": [x for x in result["items"] if x.kind == "hearing" and x.due_at]}
