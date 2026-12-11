from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from diagnostic_assist import DiagnosticAssist


DATA_PATH = Path(__file__).with_name("sample_cases.json")
CHAT_PAGE = Path(__file__).with_name("chat.html")
DISPATCHER_PAGE = Path(__file__).with_name("dispatcher.html")
assist = DiagnosticAssist.from_json(DATA_PATH) if DATA_PATH.exists() else DiagnosticAssist([])


class AnalysisRequest(BaseModel):
    description: str
    equipment_family: str
    equipment_type: Optional[str] = None
    answers: list[str] = Field(default_factory=list, max_length=3)


class QuestionsRequest(BaseModel):
    description: str
    equipment_family: str


class CustomerChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    equipment_family: Optional[str] = None


@dataclass
class CustomerConversation:
    conversation_id: str
    equipment_family: str
    description: str
    questions: list[str]
    next_question_index: int = 0
    answers: list[str] = field(default_factory=list)
    analysis: Optional[dict] = None


app = FastAPI(
    title="Diagnostic Assist",
    version="1.0.0",
)
customer_conversations: dict[str, CustomerConversation] = {}
dispatcher_queue: dict[str, dict] = {}


@app.get("/")
def root():
    return FileResponse(CHAT_PAGE)


@app.get("/dispatcher", include_in_schema=False)
def dispatcher_page():
    return FileResponse(DISPATCHER_PAGE)


@app.get("/api")
def api_index():
    return {
        "service": "Diagnostic Assist",
        "docs": "/docs",
        "health": "/health",
        "customer_chat": "POST /chat",
        "questions": "POST /questions",
        "analyze": "POST /analyze",
        "dispatcher_cases": "GET /dispatcher/cases",
    }


@app.get("/equipment-families")
def equipment_families():
    return {"equipment_families": sorted(assist.family_cases)}


@app.post("/chat")
def chat(request: CustomerChatRequest):
    if not request.message.strip():
        raise HTTPException(status_code=422, detail="message is required")

    if request.conversation_id is None:
        if not request.equipment_family or not request.equipment_family.strip():
            raise HTTPException(
                status_code=422,
                detail="equipment_family is required to start a conversation",
            )
        conversation_id = str(uuid4())
        conversation = CustomerConversation(
            conversation_id=conversation_id,
            equipment_family=request.equipment_family.strip(),
            description=request.message.strip(),
            questions=assist.select_questions(request.message.strip()),
            next_question_index=1,
        )
        customer_conversations[conversation_id] = conversation
        if conversation.questions:
            return {
                "conversation_id": conversation_id,
                "status": "awaiting_answer",
                "message": conversation.questions[0],
                "question_number": 1,
                "questions_total": len(conversation.questions),
            }
    else:
        conversation = customer_conversations.get(request.conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="conversation not found")
        if conversation.analysis is not None:
            raise HTTPException(status_code=409, detail="conversation is already complete")
        conversation.answers.append(request.message.strip())
        if conversation.next_question_index < len(conversation.questions):
            question_number = conversation.next_question_index + 1
            question = conversation.questions[conversation.next_question_index]
            conversation.next_question_index += 1
            return {
                "conversation_id": conversation.conversation_id,
                "status": "awaiting_answer",
                "message": question,
                "question_number": question_number,
                "questions_total": len(conversation.questions),
            }

    conversation.analysis = assist.analyze(
        conversation.description,
        conversation.equipment_family,
        answers=conversation.answers,
    )
    dispatcher_queue[conversation.conversation_id] = {
        "conversation_id": conversation.conversation_id,
        **conversation.analysis,
    }
    return {
        "conversation_id": conversation.conversation_id,
        "status": "sent_to_dispatcher",
        "message": "Thank you. Your case has been sent to the dispatcher.",
    }


@app.get("/dispatcher/cases")
def list_dispatcher_cases():
    return {"cases": list(dispatcher_queue.values())}


@app.get("/dispatcher/cases/{conversation_id}")
def get_dispatcher_case(conversation_id: str):
    case = dispatcher_queue.get(conversation_id)
    if case is None:
        raise HTTPException(status_code=404, detail="dispatcher case not found")
    return case


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze(request: AnalysisRequest):
    if not request.description.strip():
        raise HTTPException(status_code=422, detail="description is required")
    if not request.equipment_family.strip():
        raise HTTPException(status_code=422, detail="equipment_family is required")
    return assist.analyze(
        request.description,
        request.equipment_family,
        request.equipment_type,
        request.answers,
    )


@app.post("/questions")
def questions(request: QuestionsRequest):
    if not request.description.strip():
        raise HTTPException(status_code=422, detail="description is required")
    if not request.equipment_family.strip():
        raise HTTPException(status_code=422, detail="equipment_family is required")
    return {"questions": assist.select_questions(request.description)}

