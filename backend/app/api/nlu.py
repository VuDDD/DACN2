from typing import Any
from fastapi import APIRouter, Depends

from app.api.deps import get_current_user
from app.models.user import User
from app.schemas.nlu import (
    NLUChatRequest,
    NLUChatResponse,
    NLUDomainSummary,
    NLUParseRequest,
    NLUParseResponse,
    NLUTrainResponse,
)
from ai.nlu.engine import get_nlu_engine

router = APIRouter(prefix="/nlu", tags=["Rasa NLU Medical Assistant"])


@router.post("/parse", response_model=NLUParseResponse)
def parse_nlu_utterance(
    body: NLUParseRequest,
    current_user: User = Depends(get_current_user),
) -> Any:
    """
    Rasa `/model/parse` compatible endpoint:
    Classifies user intent, returns top-k intent ranking, and extracts biomedical/system entities.
    """
    engine = get_nlu_engine()
    return engine.parse(body.text)


@router.post("/webhook", response_model=NLUChatResponse)
def chat_nlu_webhook(
    body: NLUChatRequest,
    current_user: User = Depends(get_current_user),
) -> Any:
    """
    Rasa `/webhooks/rest/webhook` compatible conversational endpoint enriched with NLU X-Ray telemetry.
    """
    engine = get_nlu_engine()
    sender = body.sender_id or f"user_{current_user.id}"
    return engine.handle_message(message=body.message, sender_id=sender)


@router.get("/domain-info", response_model=NLUDomainSummary)
def get_nlu_domain_info(
    current_user: User = Depends(get_current_user),
) -> Any:
    """Returns Rasa domain.yml, config.yml pipeline architecture, and training corpus summary."""
    engine = get_nlu_engine()
    return engine.get_domain_summary()


@router.post("/train", response_model=NLUTrainResponse)
def retrain_nlu_model(
    current_user: User = Depends(get_current_user),
) -> Any:
    """Re-trains the Rasa-compatible NLU classifier live from `ai/nlu/data/nlu.yml`."""
    engine = get_nlu_engine()
    return engine.train()
