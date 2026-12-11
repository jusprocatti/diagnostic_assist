import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from diagnostic_assist import (
    DiagnosticAssist,
    MAX_CUSTOMER_QUESTIONS,
    localize_question,
    translate_analysis_for_dispatcher,
    translate_for_dispatcher,
)
from gemini_enrichment import GeminiEnricher, GeminiEnrichmentError


DATA_PATH = Path(__file__).with_name("sample_cases.json")
CHAT_PAGE = Path(__file__).with_name("chat.html")
DISPATCHER_PAGE = Path(__file__).with_name("dispatcher.html")
logger = logging.getLogger(__name__)
load_dotenv(Path(__file__).with_name(".env"))
assist = DiagnosticAssist.from_json(DATA_PATH) if DATA_PATH.exists() else DiagnosticAssist([])
gemini_enricher = (
    GeminiEnricher.from_environment()
    if os.getenv("GEMINI_ALLOW_CUSTOMER_DATA", "").lower() == "true"
    else None
)


class AnalysisRequest(BaseModel):
    description: str
    equipment_family: str
    equipment_type: Optional[str] = None
    answers: list[str] = Field(default_factory=list, max_length=3)


class QuestionsRequest(BaseModel):
    description: str
    equipment_family: str
    language: Literal["en", "fr", "de"] = "en"


class CustomerChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    equipment_family: Optional[str] = None
    language: Literal["en", "fr", "de"] = "en"


@dataclass
class CustomerConversation:
    conversation_id: str
    equipment_family: str
    description: str
    language: str
    questions: list[str]
    answers: list[str] = field(default_factory=list)
    analysis: Optional[dict] = None
    status: str = "collecting"


app = FastAPI(
    title="Diagnostic Assist",
    version="1.0.0",
)
customer_conversations: dict[str, CustomerConversation] = {}
dispatcher_queue: dict[str, dict] = {}


def gemini_disabled_status() -> str:
    if (
        os.getenv("GEMINI_API_KEY")
        and os.getenv("GEMINI_ALLOW_CUSTOMER_DATA", "").lower() != "true"
    ):
        return "disabled_data_consent"
    return "not_configured"


def analyze_for_dispatcher(
    description: str,
    equipment_family: str,
    equipment_type: Optional[str] = None,
    answers: Optional[list[str]] = None,
) -> dict:
    analysis = translate_analysis_for_dispatcher(
        assist.analyze(
            description,
            equipment_family,
            equipment_type,
            answers,
        )
    )
    if gemini_enricher is None:
        analysis["gemini_enrichment"] = {"status": gemini_disabled_status()}
        return analysis

    try:
        insights = gemini_enricher.enrich(analysis)
    except GeminiEnrichmentError as error:
        logger.warning(
            "Gemini enrichment unavailable; sending rule-based analysis to dispatcher: %s",
            error,
        )
        analysis["gemini_enrichment"] = {
            "status": "unavailable",
            "message": "Gemini was unavailable; rule-based analysis is shown.",
        }
        return analysis
    except Exception as error:
        logger.error(
            "Gemini enrichment failed (%s); sending rule-based analysis to dispatcher.",
            type(error).__name__,
        )
        analysis["gemini_enrichment"] = {
            "status": "unavailable",
            "message": "Gemini was unavailable; rule-based analysis is shown.",
        }
        return analysis

    analysis["gemini_enrichment"] = {
        "status": "complete",
        "model": gemini_enricher.model,
        **insights.model_dump(),
    }
    return analysis


def process_conversation(conversation_id: str) -> None:
    conversation = customer_conversations.get(conversation_id)
    if conversation is None or conversation.status != "processing":
        return

    try:
        analysis = analyze_for_dispatcher(
            conversation.description,
            conversation.equipment_family,
            answers=conversation.answers,
        )
    except ValueError:
        logger.exception("Dispatcher analysis failed for conversation %s", conversation_id)
        conversation.status = "failed"
        dispatcher_queue[conversation_id] = {
            "conversation_id": conversation_id,
            "equipment_family": conversation.equipment_family,
            "description": translate_for_dispatcher(conversation.description),
            "customer_answers": [
                translate_for_dispatcher(answer)
                for answer in conversation.answers
            ],
            "case_status": "failed",
            "message": "Automatic analysis failed; dispatcher review is required.",
        }
        return

    conversation.analysis = analysis
    conversation.status = "complete"
    dispatcher_queue[conversation_id] = {
        "conversation_id": conversation_id,
        "case_status": "complete",
        **analysis,
    }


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
def chat(request: CustomerChatRequest, background_tasks: BackgroundTasks):
    if not request.message.strip():
        raise HTTPException(status_code=422, detail="message is required")

    if request.conversation_id is None:
        if not request.equipment_family or not request.equipment_family.strip():
            raise HTTPException(
                status_code=422,
                detail="equipment_family is required to start a conversation",
            )
        conversation_id = str(uuid4())
        follow_up_questions = assist.select_questions(
            request.message.strip(),
            limit=1,
        )
        if not follow_up_questions:
            follow_up_questions = ["What is the main symptom you are seeing?"]
        conversation = CustomerConversation(
            conversation_id=conversation_id,
            equipment_family=request.equipment_family.strip(),
            description=request.message.strip(),
            language=request.language,
            questions=[follow_up_questions[0]],
        )
        customer_conversations[conversation_id] = conversation
        if conversation.questions:
            return {
                "conversation_id": conversation_id,
                "status": "awaiting_answer",
                "message": localize_question(
                    conversation.questions[0],
                    conversation.language,
                ),
                "question_number": 1,
                "questions_limit": MAX_CUSTOMER_QUESTIONS,
            }
    else:
        conversation = customer_conversations.get(request.conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="conversation not found")
        if conversation.status == "processing":
            return {
                "conversation_id": conversation.conversation_id,
                "status": "processing",
                "message": "Your answers were sent. We are preparing the dispatcher analysis.",
            }
        if conversation.status == "complete":
            return {
                "conversation_id": conversation.conversation_id,
                "status": "sent_to_dispatcher",
                "message": "Your case has been sent to the dispatcher.",
            }
        if conversation.status == "failed":
            return {
                "conversation_id": conversation.conversation_id,
                "status": "failed",
                "message": "Your case is waiting for manual dispatcher review.",
            }
        if len(conversation.answers) < len(conversation.questions):
            conversation.answers.append(request.message.strip())
        remaining_questions = MAX_CUSTOMER_QUESTIONS - len(conversation.questions)
        if remaining_questions:
            analysis_context = " ".join([
                conversation.description,
                *conversation.answers,
            ])
            follow_up_questions = assist.select_questions(
                analysis_context,
                limit=remaining_questions,
                previously_asked=conversation.questions,
            )
        else:
            follow_up_questions = []
        if follow_up_questions:
            question = follow_up_questions[0]
            conversation.questions.append(question)
            return {
                "conversation_id": conversation.conversation_id,
                "status": "awaiting_answer",
                "message": localize_question(question, conversation.language),
                "question_number": len(conversation.questions),
                "questions_limit": MAX_CUSTOMER_QUESTIONS,
            }

    conversation.status = "processing"
    dispatcher_queue[conversation.conversation_id] = {
        "conversation_id": conversation.conversation_id,
        "equipment_family": conversation.equipment_family,
        "description": translate_for_dispatcher(conversation.description),
        "customer_answers": [
            translate_for_dispatcher(answer)
            for answer in conversation.answers
        ],
        "case_status": "processing",
    }
    background_tasks.add_task(process_conversation, conversation.conversation_id)
    return {
        "conversation_id": conversation.conversation_id,
        "status": "processing",
        "message": "Your answers were sent. We are preparing the dispatcher analysis.",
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
    return analyze_for_dispatcher(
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
    return {
        "questions": assist.select_questions(
            request.description,
            language=request.language,
        )
    }

