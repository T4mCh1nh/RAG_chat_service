import logging

import httpx
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import select

from database import get_db
from config import get_settings
from models import Chat, ChatMessage
from schemas import (
    ChatCreate,
    ChatResponse,
    ChatListResponse,
    MessageCreate,
    MessageResponse,
    MessageListResponse,
    RAGResponse,
    DocumentAssignRequest,
)

logger = logging.getLogger(__name__)
settings = get_settings()

router = APIRouter(prefix="/chats", tags=["Chats"])


@router.post("", response_model=ChatResponse)
def create_chat(data: ChatCreate, db: Session = Depends(get_db)):
    chat = Chat(title=data.title)
    db.add(chat)
    db.commit()
    db.refresh(chat)
    return ChatResponse(id=chat.id, title=chat.title, created_at=chat.created_at)


@router.get("", response_model=ChatListResponse)
def list_chats(db: Session = Depends(get_db)):
    stmt = select(Chat).order_by(Chat.created_at.desc())
    result = db.execute(stmt)
    chats = result.scalars().all()
    return ChatListResponse(
        chats=[
            ChatResponse(id=c.id, title=c.title, created_at=c.created_at) for c in chats
        ]
    )


@router.get("/{chat_id}", response_model=ChatResponse)
def get_chat(chat_id: int, db: Session = Depends(get_db)):
    chat = db.get(Chat, chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Ko tìm thấy chat")
    return ChatResponse(id=chat.id, title=chat.title, created_at=chat.created_at)


@router.post("/{chat_id}/message", response_model=RAGResponse)
def send_message(chat_id: int, data: MessageCreate, db: Session = Depends(get_db)):
    chat = db.get(Chat, chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Ko tìm thấy chat")

    try:
        response = httpx.post(
            f"{settings.rag_service_url}/rag/query",
            json={"query": data.content, "chat_id": chat_id},
            timeout=120.0,
        )
        response.raise_for_status()
        rag_data = response.json()
    except httpx.HTTPStatusError as e:
        logger.error(f"RAG lỗi : {e.response.text}")
        raise HTTPException(status_code=502, detail="RAG lỗi")
    except httpx.RequestError as e:
        logger.error(f"RAG không thể kết nối: {e}")
        raise HTTPException(status_code=503, detail="RAG cant kết nối")

    db.refresh(chat)

    stmt = (
        select(ChatMessage)
        .where(ChatMessage.chat_id == chat_id)
        .order_by(ChatMessage.created_at.desc())
        .limit(1)
    )
    assistant_message = db.execute(stmt).scalar()

    return RAGResponse(
        answer=MessageResponse(
            id=assistant_message.id,
            chat_id=assistant_message.chat_id,
            role=assistant_message.role,
            content=assistant_message.content,
            created_at=assistant_message.created_at,
        ),
        sources=rag_data.get("sources", []),
    )


@router.get("/{chat_id}/messages", response_model=MessageListResponse)
def get_messages(chat_id: int, db: Session = Depends(get_db)):
    chat = db.get(Chat, chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Ko tìm thấy chat")

    stmt = (
        select(ChatMessage)
        .where(ChatMessage.chat_id == chat_id)
        .order_by(ChatMessage.created_at)
    )
    result = db.execute(stmt)
    messages = result.scalars().all()

    return MessageListResponse(
        messages=[
            MessageResponse(
                id=m.id,
                chat_id=m.chat_id,
                role=m.role,
                content=m.content,
                created_at=m.created_at,
            )
            for m in messages
        ]
    )

@router.post("/{chat_id}/documents")
def assign_documents_to_chat(chat_id: int, data: DocumentAssignRequest, db: Session = Depends(get_db)):
    chat = db.get(Chat, chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Ko tìm thấy chat")

    try:
        response = httpx.post(
            f"{settings.document_service_url}/documents/assign",
            json={"chat_id": chat_id, "document_ids": data.document_ids},
            timeout=30.0,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as e:
        logger.error(f"Assign docs lỗi: {e.response.text}")
        raise HTTPException(status_code=e.response.status_code, detail=e.response.json().get("detail", "Assign lỗi"))
    except httpx.RequestError as e:
        logger.error(f"Document service không kết nối được: {e}")
        raise HTTPException(status_code=503, detail="Document service không kết nối được")


@router.delete("/{chat_id}/documents")
def unassign_documents_from_chat(chat_id: int, data: DocumentAssignRequest, db: Session = Depends(get_db)):
    chat = db.get(Chat, chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Ko tìm thấy chat")

    try:
        response = httpx.request(
            "DELETE",
            f"{settings.document_service_url}/documents/unassign",
            json={"chat_id": chat_id, "document_ids": data.document_ids},
            timeout=30.0,
        )
        response.raise_for_status()
        return response.json()
    except httpx.RequestError as e:
        logger.error(f"Unassign docs lỗi: {e}")
        raise HTTPException(status_code=503, detail="Document service không kết nối được")


@router.get("/{chat_id}/documents")
def get_chat_documents(chat_id: int, db: Session = Depends(get_db)):
    chat = db.get(Chat, chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Ko tìm thấy chat")

    try:
        response = httpx.get(
            f"{settings.document_service_url}/documents/by-chat/{chat_id}",
            timeout=30.0,
        )
        response.raise_for_status()
        return response.json()
    except httpx.RequestError as e:
        logger.error(f"Get chat docs lỗi: {e}")
        raise HTTPException(status_code=503, detail="Document service không kết nối được")


@router.delete("/{chat_id}")
def delete_chat(chat_id: int, db: Session = Depends(get_db)):
    chat = db.get(Chat, chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Ko tìm thấy chat")

    try:
        httpx.delete(
            f"{settings.document_service_url}/internal/by-chat/{chat_id}",
            timeout=30.0,
        )
    except Exception as e:
        logger.warning(f"Không gỡ được document access của chat {chat_id}: {e}")

    db.delete(chat)
    db.commit()
    return {"message": "Xóa chat thành công", "id": chat_id}
