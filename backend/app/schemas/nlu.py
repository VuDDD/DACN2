from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class NLUParseRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="Câu hỏi tiếng Việt cần phân tích NLU")


class NLUIntentScore(BaseModel):
    name: str
    confidence: float


class NLUEntityOut(BaseModel):
    entity: str
    value: str
    text: str
    start: int
    end: int
    confidence_entity: float = 1.0
    extractor: str = "EntitySynonymMapper"


class NLUParseResponse(BaseModel):
    text: str
    intent: NLUIntentScore
    entities: List[NLUEntityOut]
    intent_ranking: List[NLUIntentScore]
    processing_time_ms: int


class NLUChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000, description="Nội dung tin nhắn người dùng")
    sender_id: Optional[str] = Field(default="web_doctor", description="Mã phiên hội thoại để lưu Slots")


class NLUChatResponse(BaseModel):
    sender_id: str
    reply: str
    action_executed: str
    quick_replies: List[str]
    slots: Dict[str, Optional[str]]
    nlu: NLUParseResponse


class NLUIntentDetail(BaseModel):
    intent: str
    example_count: int
    sample_example: str
    mapped_action: str


class NLUDomainSummary(BaseModel):
    version: str
    language: str
    pipeline: List[str]
    policies: List[str]
    intents_count: int
    entities: List[str]
    total_training_samples: int
    train_accuracy: float
    fallback_threshold: float
    last_trained_at: Optional[str] = None
    intents_detail: List[NLUIntentDetail]


class NLUTrainResponse(BaseModel):
    status: str
    intents_count: int
    training_samples: int
    train_accuracy: float
    training_time_ms: int
    trained_at: Optional[str] = None
    checkpoint_path: str
