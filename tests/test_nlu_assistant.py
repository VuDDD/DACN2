import os
import sys
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

import app.core.cython_hook
from ai.nlu.engine import RasaNLUEngine, get_nlu_engine
from app.database.session import SessionLocal
from app.main import init_db
from app.models.user import User
from app.schemas.nlu import NLUChatRequest, NLUParseRequest
from app.api.nlu import (
    chat_nlu_webhook,
    get_nlu_domain_info,
    parse_nlu_utterance,
    retrain_nlu_model,
)


@pytest.fixture(scope="module")
def admin_user():
    init_db()
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.username == "admin").first()
        return user
    finally:
        db.close()


def test_rasa_yaml_training_and_domain_summary():
    """Verifies Rasa 3.1 YAML loading, pipeline training accuracy, and domain metadata."""
    engine = get_nlu_engine()
    train_stats = engine.train()
    assert train_stats["status"] == "trained"
    assert train_stats["intents_count"] >= 12
    assert train_stats["training_samples"] >= 100
    assert train_stats["train_accuracy"] >= 0.90

    summary = engine.get_domain_summary()
    assert summary["version"] == "3.1"
    assert summary["language"] == "vi"
    assert "lesion_type" in summary["entities"]


def test_medical_intent_and_entity_extraction():
    """Verifies accurate Vietnamese medical intent classification & entity synonym mapping."""
    engine = get_nlu_engine()

    # 1. Lesion question with synonym ("vi phình mạch" -> MA)
    res_ma = engine.handle_message("Tổn thương vi phình mạch MA trên đáy mắt có ý nghĩa gì?", sender_id="t1")
    assert res_ma["nlu"]["intent"]["name"] == "ask_lesion_info"
    assert res_ma["nlu"]["intent"]["confidence"] >= 0.45
    lesion_values = [e["value"] for e in res_ma["nlu"]["entities"] if e["entity"] == "lesion_type"]
    assert "MA" in lesion_values
    assert res_ma["slots"]["lesion_type"] == "MA"
    assert "Microaneurysms" in res_ma["reply"]

    # 2. ICDR staging question with Severe NPDR entity
    res_icdr = engine.handle_message("Khi nào ca bệnh được xếp vào mức Severe NPDR?", sender_id="t1")
    assert res_icdr["nlu"]["intent"]["name"] == "ask_icdr_staging"
    stage_values = [e["value"] for e in res_icdr["nlu"]["entities"] if e["entity"] == "dr_stage"]
    assert "Severe NPDR" in stage_values
    assert "Severe NPDR" in res_icdr["reply"]

    # 3. Unaccented Vietnamese query support
    res_unaccented = engine.parse("benh vong mac tieu duong la gi")
    assert res_unaccented["intent"]["name"] == "ask_dr_overview"


def test_system_guide_intents_and_api_endpoints(admin_user):
    """Verifies system operation guidance intents and FastAPI NLU endpoints."""
    parsed = parse_nlu_utterance(
        NLUParseRequest(text="Thanh trượt Split Slider trên Canvas Viewer dùng thế nào?"),
        current_user=admin_user,
    )
    assert parsed["intent"]["name"] == "guide_canvas_viewer"
    feat_vals = [e["value"] for e in parsed["entities"] if e["entity"] == "system_feature"]
    assert "Split Slider" in feat_vals or "Canvas Viewer" in feat_vals

    chat = chat_nlu_webhook(
        NLUChatRequest(message="Làm sao để xuất phiếu kết quả chẩn đoán PDF và Excel?", sender_id="api_test"),
        current_user=admin_user,
    )
    assert chat["nlu"]["intent"]["name"] == "guide_export_report"
    assert "ReportLab" in chat["reply"] or "PDF" in chat["reply"]
    assert len(chat["quick_replies"]) > 0

    info = get_nlu_domain_info(current_user=admin_user)
    assert info["intents_count"] >= 12

    retrain = retrain_nlu_model(current_user=admin_user)
    assert retrain["status"] == "trained"
