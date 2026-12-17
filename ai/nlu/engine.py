import os
import re
import json
import time
import pickle
import unicodedata
import logging
from typing import Any, Dict, List, Optional, Tuple

import yaml
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

logger = logging.getLogger("rasa_nlu_engine")

NLU_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(NLU_DIR, "..", ".."))
DEFAULT_CHECKPOINT_PATH = os.path.join(PROJECT_ROOT, "ai", "checkpoints", "rasa_nlu_model.pkl")

# Rasa entity annotation regex: [text](entity) or [text]{"entity": "...", "value": "..."}
RASA_ENTITY_MD_PATTERN = re.compile(
    r"\[([^\]]+)\]\(([^)]+)\)|\[([^\]]+)\](\{[^}]+\})"
)


def strip_accents(text: str) -> str:
    """Normalizes Vietnamese diacritics so unaccented queries also match accurately."""
    if not text:
        return ""
    text = text.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def preprocess_dual_text(text: str) -> str:
    """Combines lowercased accented text + unaccented projection for robust Vietnamese NLU."""
    cleaned = re.sub(r"\s+", " ", text.strip().lower())
    ascii_proj = strip_accents(cleaned)
    if ascii_proj != cleaned:
        return f"{cleaned} {ascii_proj}"
    return cleaned


# Specialized medical knowledge base for entity-driven Custom Actions
LESION_KNOWLEDGE: Dict[str, Dict[str, str]] = {
    "MA": {
        "title": "🔴 Vi phình mạch – Microaneurysms (MA)",
        "color": "Đỏ (#ef4444)",
        "threshold": "0.5063",
        "pathology": (
            "Là tổn thương vi tuần hoàn **xuất hiện sớm nhất** trong bệnh võng mạc đái tháo đường, "
            "hình thành do mất tế bào quanh mạch (pericytes) làm thành mao mạch phình giãn cục bộ."
        ),
        "appearance": "Các chấm đỏ tròn nhỏ li ti, đường kính 10–100 µm, ranh giới rõ trên ảnh đáy mắt (nổi bật nhất trên kênh Green + CLAHE).",
        "clinical": "Nếu chỉ có MA đơn độc → Phân tầng **Mild NPDR (Mức 1)**, hẹn tái khám đáy mắt sau 6–12 tháng và kiểm soát đường huyết.",
    },
    "HE": {
        "title": "🟠 Xuất huyết võng mạc – Haemorrhages (HE)",
        "color": "Cam (#f97316)",
        "threshold": "0.5011",
        "pathology": (
            "Xảy ra khi các vi phình mạch hoặc thành mao mạch suy yếu bị vỡ, làm máu thoát ra các lớp mô võng mạc."
        ),
        "appearance": "Đốm tròn/bầu dục sẫm màu (xuất huyết lớp sâu) hoặc vệt máu hình ngọn lửa (xuất huyết lớp sợi thần kinh nông).",
        "clinical": (
            "Phản ánh mức độ tổn thương mạch tiến triển (**Moderate – Severe NPDR**). "
            "Trong hệ thống, khi `HE ≥ 15 ổ` hoặc chiếm `≥ 0.5% FOV`, ca khám được cảnh báo mức **Severe NPDR (Mức 3)**."
        ),
    },
    "EX": {
        "title": "🟡 Xuất tiết cứng – Hard Exudates (EX)",
        "color": "Vàng (#eab308)",
        "threshold": "0.4879",
        "pathology": (
            "Là sự lắng đọng **lipid và lipoprotein** rò rỉ mạn tính từ các vi mạch bị tăng tính thấm thành mạch."
        ),
        "appearance": "Các mảng hoặc cụm đốm màu vàng trắng sáng bóng như sáp, bờ sắc nét, thường xếp thành vòng quanh vùng vi mạch rò rỉ hoặc vùng hoàng điểm.",
        "clinical": "Cảnh báo nguy cơ **phù hoàng điểm đái tháo đường (DME)** gây giảm thị lực trung tâm; cần kiểm soát chặt đường huyết, huyết áp và lipid máu.",
    },
    "SE": {
        "title": "🟢 Xuất tiết mềm / Đốm bông gòn – Soft Exudates / Cotton-Wool Spots (SE)",
        "color": "Xanh lá (#22c55e)",
        "threshold": "0.4694",
        "pathology": (
            "Không phải dịch rỉ viêm mà là vùng **nhồi máu cục bộ cấp tính lớp sợi thần kinh võng mạc (RNFL)** do tắc tiểu động mạch tiền mao mạch, làm ứ đọng luồng vận chuyển sợi trục."
        ),
        "appearance": "Các đám mờ màu trắng xám bề mặt xốp như bông gòn, ranh giới nhạt nhòa nằm dọc theo cung mạch lớn.",
        "clinical": "Là dấu hiệu **thiếu máu cục bộ võng mạc**. Khi xuất hiện nhiều (`SE ≥ 5 ổ`), hệ thống phân tầng **Severe NPDR** do nguy cơ cao chuyển sang tăng sinh tân mạch (PDR).",
    },
    "OD": {
        "title": "🔵 Đĩa thị giác / Gai thị – Optic Disc (OD)",
        "color": "Xanh dương (#3b82f6)",
        "threshold": "0.5044",
        "pathology": (
            "Là **cấu trúc giải phẫu sinh lý bình thường** (không phải tổn thương bệnh lý), nơi hội tụ các sợi trục tế bào hạch đi vào dây thần kinh thị giác số II và là cửa ngõ của động – tĩnh mạch trung tâm võng mạc."
        ),
        "appearance": "Vùng hình tròn hoặc bầu dục sáng màu vàng hồng ở phía mũi so với hoàng điểm.",
        "clinical": "Đóng vai trò **mốc tham chiếu không gian quan trọng** để tránh nhầm lẫn độ sáng với xuất tiết cứng (EX) và theo dõi tân mạch đĩa thị (NVD).",
    },
    "VESSEL": {
        "title": "🟣 Hệ thống vi mạch máu võng mạc – Retinal Blood Vessels (VESSEL)",
        "color": "Tím (#a855f7)",
        "threshold": "0.4838",
        "pathology": (
            "Mạng lưới động mạch, tĩnh mạch và mao mạch nuôi dưỡng các lớp trong của võng mạc, được huấn luyện chuyên biệt trên bộ dữ liệu chuẩn **DRIVE**."
        ),
        "appearance": "Cấu trúc phân nhánh dạng cây tỏa ra từ đĩa thị giác bao phủ trường thị giác (chiếm mật độ trung bình ~12.54% FOV trên DRIVE).",
        "clinical": "Giúp bác sĩ đánh giá độ ngoằn ngoèo mạch, biến đổi khẩu kính tĩnh mạch (venous beading) và mật độ tưới máu võng mạc.",
    },
}

ICDR_STAGE_DETAILS: Dict[str, str] = {
    "No DR": (
        "🟢 **Mức 0 – No DR (Không mắc bệnh võng mạc đái tháo đường):**\n"
        "• **Tiêu chuẩn nhận diện:** Võng mạc lành lặn, không phát hiện vi phình mạch (`MA = 0`), xuất huyết hay xuất tiết.\n"
        "• **Hướng xử trí ICDR:** Tiếp tục kiểm soát đường huyết (`HbA1c < 7.0%`) và hẹn chụp sàng lọc đáy mắt định kỳ sau **12 tháng**."
    ),
    "Mild NPDR": (
        "🟡 **Mức 1 – Mild NPDR (Bệnh võng mạc ĐTĐ không tăng sinh mức độ Nhẹ):**\n"
        "• **Tiêu chuẩn nhận diện:** Chỉ xuất hiện **vi phình mạch (`MA > 0`)** đơn độc, chưa có xuất huyết (`HE`) hay xuất tiết (`EX`, `SE`).\n"
        "• **Hướng xử trí ICDR:** Tối ưu kiểm soát đường huyết, huyết áp; theo dõi khám đáy mắt mỗi **6 – 12 tháng**."
    ),
    "Moderate NPDR": (
        "🟠 **Mức 2 – Moderate NPDR (Bệnh võng mạc ĐTĐ không tăng sinh mức độ Trung bình):**\n"
        "• **Tiêu chuẩn nhận diện:** Có nhiều hơn vi phình mạch đơn thuần (xuất hiện thêm `HE`, `EX` hoặc `SE` mức độ vừa), nhưng chưa chạm ngưỡng của mức Nặng.\n"
        "• **Hướng xử trí ICDR:** Theo dõi sát tại chuyên khoa mắt mỗi **3 – 6 tháng**, kiểm tra nguy cơ phù hoàng điểm (DME)."
    ),
    "Severe NPDR": (
        "🔴 **Mức 3 – Severe NPDR (Bệnh võng mạc ĐTĐ không tăng sinh mức độ Nặng / Tiền tăng sinh):**\n"
        "• **Tiêu chuẩn định lượng trong hệ thống:** Xuất huyết võng mạc diện rộng (`HE ≥ 15 ổ` hoặc diện tích `HE ≥ 0.5% FOV`) hoặc nhiều ổ nhồi máu sợi thần kinh (`SE ≥ 5 ổ`), tương ứng quy tắc lâm sàng 4-2-1.\n"
        "• **Hướng xử trí ICDR:** **Cần can thiệp chuyên khoa sớm trong vòng 2 – 4 tuần** (chụp mạch ký huỳnh quang FFA, OCT hoàng điểm, cân nhắc quang đông laser toàn võng mạc PRP hoặc tiêm nội nhãn Anti-VEGF để ngăn biến chứng tăng sinh mù lòa)."
    ),
}


class RasaNLUEngine:
    """
    Lightweight Rasa 3.1-compatible NLU & Rule-based Dialogue Engine for Python 3.11-3.13.
    Trains directly from `ai/nlu/data/nlu.yml`, `ai/nlu/domain.yml`, `ai/nlu/data/rules.yml`,
    and `ai/nlu/config.yml` without requiring a separate Python 3.10 Rasa server process.
    """

    def __init__(self, nlu_root: str = NLU_DIR, checkpoint_path: str = DEFAULT_CHECKPOINT_PATH):
        self.nlu_root = nlu_root
        self.checkpoint_path = checkpoint_path

        self.config_path = os.path.join(nlu_root, "config.yml")
        self.domain_path = os.path.join(nlu_root, "domain.yml")
        self.nlu_data_path = os.path.join(nlu_root, "data", "nlu.yml")
        self.rules_path = os.path.join(nlu_root, "data", "rules.yml")

        self.config: Dict[str, Any] = {}
        self.domain: Dict[str, Any] = {}
        self.rules_map: Dict[str, str] = {}
        self.intent_examples: Dict[str, List[str]] = {}
        self.synonym_lookup: Dict[str, str] = {}
        self.entity_lexicon: List[Tuple[str, str, str]] = []  # (phrase_lower, entity_type, canonical_value)
        self.regex_patterns: List[Tuple[str, re.Pattern]] = []

        self.featurizer: Optional[FeatureUnion] = None
        self.linear_clf: Optional[LogisticRegression] = None
        self.diet_mlp_clf: Optional[MLPClassifier] = None
        self.classes_: List[str] = []
        self.fallback_threshold: float = 0.32
        self.train_accuracy: float = 0.0
        self.total_training_samples: int = 0
        self.last_trained_at: Optional[str] = None

        # Multi-turn conversation session tracker: sender_id -> {"slots": {...}, "last_intent": str}
        self.sessions: Dict[str, Dict[str, Any]] = {}

        self._initialize()

    def _load_yaml_files(self) -> Tuple[List[str], List[str]]:
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f) or {}

        with open(self.domain_path, "r", encoding="utf-8") as f:
            self.domain = yaml.safe_load(f) or {}

        with open(self.rules_path, "r", encoding="utf-8") as f:
            rules_doc = yaml.safe_load(f) or {}

        with open(self.nlu_data_path, "r", encoding="utf-8") as f:
            nlu_doc = yaml.safe_load(f) or {}

        # Fallback threshold from config.yml
        for comp in self.config.get("pipeline", []):
            if comp.get("name") == "FallbackClassifier":
                self.fallback_threshold = float(comp.get("threshold", 0.32))

        # Parse rules: intent -> action
        self.rules_map = {}
        for rule in rules_doc.get("rules", []):
            steps = rule.get("steps", [])
            r_intent, r_action = None, None
            for st in steps:
                if "intent" in st:
                    r_intent = st["intent"]
                if "action" in st:
                    r_action = st["action"]
            if r_intent and r_action:
                self.rules_map[r_intent] = r_action

        # Parse synonyms, regexes, and training sentences from nlu.yml
        self.synonym_lookup = {}
        self.regex_patterns = []
        self.intent_examples = {}
        raw_entity_mentions: List[Tuple[str, str, Optional[str]]] = []

        for block in nlu_doc.get("nlu", []):
            if "synonym" in block:
                canonical = str(block["synonym"]).strip()
                self.synonym_lookup[canonical.lower()] = canonical
                self.synonym_lookup[strip_accents(canonical.lower())] = canonical
                for line in str(block.get("examples", "")).splitlines():
                    item = re.sub(r"^\s*-\s*", "", line).strip()
                    if item:
                        self.synonym_lookup[item.lower()] = canonical
                        self.synonym_lookup[strip_accents(item.lower())] = canonical

            elif "regex" in block:
                ent_name = str(block["regex"]).strip()
                for line in str(block.get("examples", "")).splitlines():
                    pat_str = re.sub(r"^\s*-\s*", "", line).strip()
                    if pat_str:
                        self.regex_patterns.append((ent_name, re.compile(pat_str, re.IGNORECASE)))

        # Default entity category for known canonical synonyms so even unannotated mentions get extracted
        synonym_entity_types = {
            "MA": "lesion_type",
            "HE": "lesion_type",
            "EX": "lesion_type",
            "SE": "lesion_type",
            "OD": "lesion_type",
            "VESSEL": "lesion_type",
            "Attention U-Net": "model_name",
            "Baseline U-Net": "model_name",
            "Severe NPDR": "dr_stage",
            "Moderate NPDR": "dr_stage",
            "Mild NPDR": "dr_stage",
            "No DR": "dr_stage",
        }

        texts: List[str] = []
        labels: List[str] = []

        for block in nlu_doc.get("nlu", []):
            if "intent" not in block:
                continue
            intent_name = str(block["intent"]).strip()
            self.intent_examples.setdefault(intent_name, [])

            for line in str(block.get("examples", "")).splitlines():
                raw_line = re.sub(r"^\s*-\s*", "", line).strip()
                if not raw_line:
                    continue

                # Extract entity annotations from Rasa markdown
                def _replace_annotation(match: re.Match) -> str:
                    if match.group(1) is not None:
                        surface = match.group(1).strip()
                        ent_type = match.group(2).strip()
                        raw_entity_mentions.append((surface, ent_type, None))
                        return surface
                    else:
                        surface = match.group(3).strip()
                        try:
                            meta = json.loads(match.group(4))
                            ent_type = meta.get("entity", "keyword")
                            ent_val = meta.get("value")
                        except Exception:
                            ent_type = "keyword"
                            ent_val = None
                        raw_entity_mentions.append((surface, ent_type, ent_val))
                        return surface

                clean_text = RASA_ENTITY_MD_PATTERN.sub(_replace_annotation, raw_line).strip()
                if clean_text:
                    self.intent_examples[intent_name].append(clean_text)
                    texts.append(clean_text)
                    labels.append(intent_name)

        # Build sorted entity lexicon (longest phrase first to avoid partial shadowing)
        lexicon_map: Dict[Tuple[str, str], str] = {}
        for surface, ent_type, explicit_val in raw_entity_mentions:
            s_low = surface.lower()
            canon = explicit_val or self.synonym_lookup.get(s_low) or surface
            lexicon_map[(s_low, ent_type)] = canon
            s_ascii = strip_accents(s_low)
            if len(s_ascii) >= 3:
                lexicon_map[(s_ascii, ent_type)] = canon

        for syn_phrase, canon_val in self.synonym_lookup.items():
            ent_t = synonym_entity_types.get(canon_val)
            if ent_t and len(syn_phrase) >= 2:
                lexicon_map[(syn_phrase, ent_t)] = canon_val

        # Also add common datasets & system features
        extra_entities = [
            ("idrid", "dataset_name", "IDRiD"),
            ("drive", "dataset_name", "DRIVE"),
            ("icdr", "dr_stage", "ICDR"),
            ("canvas viewer", "system_feature", "Canvas Viewer"),
            ("canvas", "system_feature", "Canvas Viewer"),
            ("split slider", "system_feature", "Split Slider"),
            ("opacity", "system_feature", "Opacity"),
            ("analysis studio", "system_feature", "Analysis Studio"),
            ("phong phan tich", "system_feature", "Analysis Studio"),
            ("phòng phân tích", "system_feature", "Analysis Studio"),
            ("pdf", "system_feature", "PDF Report"),
            ("excel", "system_feature", "Excel (.xlsx)"),
            ("xlsx", "system_feature", "Excel (.xlsx)"),
            ("dashboard", "system_feature", "Dashboard"),
        ]
        for phrase, ent_t, canon_val in extra_entities:
            lexicon_map[(phrase, ent_t)] = canon_val

        self.entity_lexicon = sorted(
            [(phrase, ent_t, canon) for (phrase, ent_t), canon in lexicon_map.items()],
            key=lambda x: len(x[0]),
            reverse=True,
        )

        return texts, labels

    def _source_mtime_signature(self) -> float:
        mtimes = []
        for p in (self.config_path, self.domain_path, self.nlu_data_path, self.rules_path):
            if os.path.exists(p):
                mtimes.append(os.path.getmtime(p))
        return max(mtimes) if mtimes else 0.0

    def _initialize(self) -> None:
        texts, labels = self._load_yaml_files()
        sig = self._source_mtime_signature()

        if os.path.exists(self.checkpoint_path):
            try:
                with open(self.checkpoint_path, "rb") as f:
                    saved = pickle.load(f)
                if saved.get("source_sig") == sig:
                    self.featurizer = saved["featurizer"]
                    self.linear_clf = saved["linear_clf"]
                    self.diet_mlp_clf = saved["diet_mlp_clf"]
                    self.classes_ = saved["classes_"]
                    self.train_accuracy = saved.get("train_accuracy", 1.0)
                    self.total_training_samples = len(texts)
                    self.last_trained_at = saved.get("trained_at")
                    logger.info(
                        f"Loaded cached Rasa NLU model ({len(self.classes_)} intents, "
                        f"{self.total_training_samples} examples)."
                    )
                    return
            except Exception as e:
                logger.warning(f"Rebuilding NLU checkpoint due to load warning: {e}")

        self.train()

    def train(self) -> Dict[str, Any]:
        """Trains the Rasa-style dual-featurizer + DIET-lightweight ensemble from nlu.yml."""
        t0 = time.perf_counter()
        texts, labels = self._load_yaml_files()
        processed = [preprocess_dual_text(t) for t in texts]

        self.featurizer = FeatureUnion(
            transformer_list=[
                (
                    "word_ngrams",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        min_df=1,
                    ),
                ),
                (
                    "char_wb_ngrams",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        max_features=3500,
                        sublinear_tf=True,
                        min_df=1,
                    ),
                ),
            ]
        )

        X = self.featurizer.fit_transform(processed)

        # Combine regularized Linear Softmax + Neural MLP (DIET-style lightweight feed-forward head)
        self.linear_clf = LogisticRegression(C=6.0, max_iter=1000, random_state=42)
        self.linear_clf.fit(X, labels)

        self.diet_mlp_clf = MLPClassifier(
            hidden_layer_sizes=(64,),
            activation="relu",
            alpha=1e-3,
            max_iter=180,
            early_stopping=False,
            random_state=42,
        )
        self.diet_mlp_clf.fit(X, labels)

        self.classes_ = list(self.linear_clf.classes_)
        probs = self._predict_proba_matrix(X)
        preds = [self.classes_[int(i)] for i in np.argmax(probs, axis=1)]
        correct = sum(1 for p, y in zip(preds, labels) if p == y)
        self.train_accuracy = round(correct / max(len(labels), 1), 4)
        self.total_training_samples = len(texts)
        self.last_trained_at = time.strftime("%Y-%m-%d %H:%M:%S")
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        os.makedirs(os.path.dirname(self.checkpoint_path), exist_ok=True)
        try:
            with open(self.checkpoint_path, "wb") as f:
                pickle.dump(
                    {
                        "source_sig": self._source_mtime_signature(),
                        "featurizer": self.featurizer,
                        "linear_clf": self.linear_clf,
                        "diet_mlp_clf": self.diet_mlp_clf,
                        "classes_": self.classes_,
                        "train_accuracy": self.train_accuracy,
                        "trained_at": self.last_trained_at,
                    },
                    f,
                )
        except Exception as e:
            logger.warning(f"Could not persist NLU checkpoint: {e}")

        logger.info(
            f"Trained Rasa NLU model on {self.total_training_samples} samples "
            f"({len(self.classes_)} intents) in {elapsed_ms}ms | Train Acc: {self.train_accuracy:.2%}"
        )
        return {
            "status": "trained",
            "intents_count": len(self.classes_),
            "training_samples": self.total_training_samples,
            "train_accuracy": self.train_accuracy,
            "training_time_ms": elapsed_ms,
            "trained_at": self.last_trained_at,
            "checkpoint_path": self.checkpoint_path,
        }

    def _predict_proba_matrix(self, X) -> np.ndarray:
        p_lin = self.linear_clf.predict_proba(X)
        p_mlp = self.diet_mlp_clf.predict_proba(X)
        return 0.45 * p_lin + 0.55 * p_mlp

    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """Extracts entities using Rasa regex patterns + lexicon lookup + EntitySynonymMapper."""
        entities: List[Dict[str, Any]] = []
        occupied_spans: List[Tuple[int, int]] = []

        def _overlaps(start: int, end: int) -> bool:
            return any(not (end <= s or start >= e) for s, e in occupied_spans)

        # 1. Explicit regex patterns (case-sensitive for short uppercase acronyms like MA, HE, EX, SE, OD)
        for ent_type, pattern in self.regex_patterns:
            for m in re.finditer(r"\b(MA|HE|EX|SE|OD|VESSEL)\b", text, flags=re.IGNORECASE):
                start, end = m.span()
                raw_token = m.group(0)
                # Avoid matching common Vietnamese word "ma", "he", "se" in lowercase unless uppercase or preceded by lesion context
                if raw_token.islower() and raw_token in {"ma", "he", "se", "od", "ex"}:
                    ctx_before = strip_accents(text[:start].lower())
                    if not re.search(r"(ton thuong|lop|nhan|loai|o|chi so|ung voi)\s*$", ctx_before):
                        continue
                if not _overlaps(start, end):
                    canon = raw_token.upper()
                    entities.append(
                        {
                            "entity": ent_type,
                            "value": canon,
                            "text": raw_token,
                            "start": start,
                            "end": end,
                            "confidence_entity": 0.99,
                            "extractor": "RegexEntityExtractor",
                        }
                    )
                    occupied_spans.append((start, end))

        # 2. Lexicon + Synonym lookup on both accented and unaccented text
        lower_text = text.lower()
        ascii_text = strip_accents(lower_text)
        short_ambiguous = {"ma", "he", "se", "od", "ex"}

        for phrase, ent_type, canon_val in self.entity_lexicon:
            if phrase in short_ambiguous:
                continue
            target_haystack = lower_text if phrase in lower_text else (ascii_text if len(ascii_text) == len(lower_text) else lower_text)
            pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", flags=re.IGNORECASE)
            for m in pattern.finditer(target_haystack):
                start, end = m.span()
                if not _overlaps(start, end):
                    entities.append(
                        {
                            "entity": ent_type,
                            "value": canon_val,
                            "text": text[start:end],
                            "start": start,
                            "end": end,
                            "confidence_entity": 0.96,
                            "extractor": "EntitySynonymMapper",
                        }
                    )
                    occupied_spans.append((start, end))

        entities.sort(key=lambda item: item["start"])
        return entities

    def parse(self, text: str) -> Dict[str, Any]:
        """Rasa `/model/parse` compatible NLU output."""
        t0 = time.perf_counter()
        cleaned = (text or "").strip()
        if not cleaned:
            return {
                "text": "",
                "intent": {"name": "nlu_fallback", "confidence": 0.0},
                "entities": [],
                "intent_ranking": [],
                "processing_time_ms": 0,
            }

        X = self.featurizer.transform([preprocess_dual_text(cleaned)])
        probs = self._predict_proba_matrix(X)[0]
        entities = self.extract_entities(cleaned)

        # Boost intent slightly when domain-specific entities strongly align with an intent
        entity_types = {e["entity"] for e in entities}
        boosted = probs.copy()
        for idx, cls_name in enumerate(self.classes_):
            if cls_name == "ask_lesion_info" and "lesion_type" in entity_types and "system_feature" not in entity_types:
                boosted[idx] += 0.12
            elif cls_name == "ask_icdr_staging" and "dr_stage" in entity_types:
                boosted[idx] += 0.12
            elif cls_name == "ask_ai_models" and ("model_name" in entity_types or "dataset_name" in entity_types) and "system_feature" not in entity_types:
                boosted[idx] += 0.10

        boosted = boosted / np.sum(boosted)
        ranked_indices = np.argsort(boosted)[::-1]

        intent_ranking = [
            {
                "name": self.classes_[int(i)],
                "confidence": round(float(boosted[int(i)]), 4),
            }
            for i in ranked_indices[:6]
        ]

        top_intent = intent_ranking[0]["name"]
        top_conf = intent_ranking[0]["confidence"]

        if top_conf < self.fallback_threshold:
            chosen_intent = {"name": "nlu_fallback", "confidence": top_conf}
        else:
            chosen_intent = {"name": top_intent, "confidence": top_conf}

        elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))
        return {
            "text": cleaned,
            "intent": chosen_intent,
            "entities": entities,
            "intent_ranking": intent_ranking,
            "processing_time_ms": elapsed_ms,
        }

    def _run_action(
        self, action_name: str, entities: List[Dict[str, Any]], slots: Dict[str, Any]
    ) -> Tuple[str, List[str]]:
        """Executes domain utter_* templates or entity-aware Custom Actions."""
        responses = self.domain.get("responses", {})

        if action_name == "action_explain_lesion":
            # Prefer newly extracted lesion entities; fall back to slot if none mentioned
            lesion_vals = []
            for e in entities:
                if e["entity"] == "lesion_type" and e["value"] in LESION_KNOWLEDGE:
                    if e["value"] not in lesion_vals:
                        lesion_vals.append(e["value"])

            if lesion_vals:
                sections = []
                for code in lesion_vals:
                    info = LESION_KNOWLEDGE[code]
                    sections.append(
                        f"**{info['title']}**\n"
                        f"• **Mã màu trên Canvas:** `{info['color']}` | **Ngưỡng tối ưu AI:** `{info['threshold']}`\n"
                        f"• **Bản chất bệnh học:** {info['pathology']}\n"
                        f"• **Đặc điểm nhận diện:** {info['appearance']}\n"
                        f"• **Ý nghĩa lâm sàng:** {info['clinical']}"
                    )
                reply = "\n\n---\n\n".join(sections)
                suggestions = [
                    "Thang phân độ ICDR gồm mấy mức?",
                    "Công thức quy đổi diện tích mm² và % FOV",
                    "Cách bật tắt từng lớp màu trên Canvas Viewer",
                ]
                return reply, suggestions

            tpl = responses.get("utter_lesion_general", [{}])[0].get("text", "")
            return tpl, [
                "Vi phình mạch MA là gì?",
                "Xuất huyết võng mạc HE nguy hiểm không?",
                "Xuất tiết mềm SE khác gì xuất tiết cứng EX?",
            ]

        if action_name == "action_explain_icdr_stage":
            stages = [
                e["value"]
                for e in entities
                if e["entity"] == "dr_stage" and e["value"] in ICDR_STAGE_DETAILS
            ]
            if stages:
                body = "\n\n".join(ICDR_STAGE_DETAILS[s] for s in dict.fromkeys(stages))
                return (
                    f"{body}\n\n*(Bạn có thể hỏi *"
                    f"\"Thang phân độ ICDR gồm mấy mức?\"* để xem bảng tổng hợp cả 4 giai đoạn)*.",
                    [
                        "Thang phân độ ICDR gồm mấy mức?",
                        "Cách phòng ngừa bệnh võng mạc tiểu đường tiến triển",
                        "Hướng dẫn xuất phiếu kết quả PDF",
                    ],
                )
            tpl = responses.get("utter_icdr_staging", [{}])[0].get("text", "")
            return tpl, [
                "Khi nào được xếp vào mức Severe NPDR?",
                "Bệnh nhân tiểu đường cần giữ chỉ số HbA1c bao nhiêu?",
                "Công thức tính diện tích mm² trong hệ thống",
            ]

        if action_name == "action_explain_ai_model":
            datasets = [e["value"] for e in entities if e["entity"] == "dataset_name"]
            base_tpl = responses.get("utter_ai_models", [{}])[0].get("text", "")
            extra_notes = []
            if "IDRiD" in datasets:
                extra_notes.append(
                    "📌 **Chi tiết tập dữ liệu IDRiD (ISBI 2018):** Gồm `81 ảnh` đáy mắt độ phân giải cao `4288×2848` (góc chụp 50°), chia chuẩn không rò rỉ dữ liệu (54 Train/Val – 27 Test) với mặt nạ Ground Truth chuyên gia cho 5 lớp: `MA, HE, EX, SE, OD`."
                )
            if "DRIVE" in datasets:
                extra_notes.append(
                    "📌 **Chi tiết tập dữ liệu DRIVE:** Gồm `40 ảnh` đáy mắt `565×584` (góc chụp 45°) kèm mặt nạ cây mao mạch `1st_manual` và trường nhìn `FOV mask` (mật độ mạch trung bình `12.54% ± 1.87%`)."
                )
            full_text = "\n\n".join([base_tpl] + extra_notes)
            return full_text, [
                "Tiền xử lý ảnh bằng CLAHE kênh Green có tác dụng gì?",
                "Hướng dẫn chạy chẩn đoán ở Analysis Studio",
                "Các loại tổn thương đáy mắt gồm những gì?",
            ]

        # Standard domain utter_* template
        utter_list = responses.get(action_name) or responses.get("utter_fallback", [{"text": "Tôi chưa rõ câu hỏi."}])
        reply_text = utter_list[0].get("text", "")

        default_quick_replies = {
            "utter_greet": [
                "Bệnh võng mạc đái tháo đường là gì?",
                "Giải thích 6 lớp tổn thương MA, HE, EX, SE, OD",
                "Hướng dẫn chạy phân tích ảnh ở Analysis Studio",
                "Cách dùng Split Slider trên Canvas Viewer",
            ],
            "utter_dr_overview": [
                "Vi phình mạch MA là gì?",
                "Thang phân độ ICDR gồm mấy mức?",
                "Cách phòng ngừa bệnh võng mạc tiểu đường",
            ],
            "utter_quantification_formula": [
                "So sánh mô hình U-Net và Attention U-Net",
                "Khi nào được xếp vào mức Severe NPDR?",
                "Hướng dẫn xuất phiếu chẩn đoán PDF",
            ],
            "utter_guide_patients": [
                "Hướng dẫn tải ảnh đáy mắt để phân tích AI",
                "Cách sử dụng bộ xem ảnh Canvas Viewer",
                "Làm sao để xuất phiếu kết quả PDF?",
            ],
            "utter_guide_analysis": [
                "Cách sử dụng thanh trượt Split Slider trên Canvas",
                "Làm sao để xuất phiếu kết quả chẩn đoán PDF?",
                "So sánh U-Net và Attention U-Net",
            ],
            "utter_guide_canvas": [
                "Làm sao để xuất phiếu chẩn đoán PDF & Excel?",
                "Giải thích 6 lớp nhãn màu trên ảnh võng mạc",
                "Công thức quy đổi diện tích mm² là gì?",
            ],
            "utter_guide_report": [
                "Thang phân độ ICDR gồm mấy mức?",
                "Cách thêm hồ sơ bệnh nhân mới",
                "Cách sử dụng bộ xem ảnh Canvas Viewer",
            ],
        }
        suggestions = default_quick_replies.get(
            action_name,
            [
                "Bệnh võng mạc đái tháo đường là gì?",
                "Thang phân độ ICDR gồm mấy mức?",
                "Hướng dẫn chạy phân tích ảnh đáy mắt",
            ],
        )
        return reply_text, suggestions

    def handle_message(self, message: str, sender_id: str = "default") -> Dict[str, Any]:
        """Rasa `/webhooks/rest/webhook` style dialogue turn with full NLU X-Ray telemetry."""
        parsed = self.parse(message)
        intent_name = parsed["intent"]["name"]
        entities = parsed["entities"]

        session = self.sessions.setdefault(
            sender_id,
            {
                "slots": {
                    "lesion_type": None,
                    "dr_stage": None,
                    "model_name": None,
                    "dataset_name": None,
                    "system_feature": None,
                },
                "turn_count": 0,
            },
        )

        # Slot filling from extracted entities (Rasa `from_entity` mapping)
        for ent in entities:
            slot_key = ent["entity"]
            if slot_key in session["slots"]:
                session["slots"][slot_key] = ent["value"]

        session["turn_count"] += 1
        session["last_intent"] = intent_name

        if intent_name == "nlu_fallback":
            action_name = "utter_fallback"
        else:
            action_name = self.rules_map.get(intent_name, "utter_fallback")

        reply_text, quick_replies = self._run_action(action_name, entities, session["slots"])

        return {
            "sender_id": sender_id,
            "reply": reply_text,
            "action_executed": action_name,
            "quick_replies": quick_replies,
            "slots": dict(session["slots"]),
            "nlu": parsed,
        }

    def get_domain_summary(self) -> Dict[str, Any]:
        """Returns metadata about intents, entities, pipeline and sample counts for UI inspection."""
        intents_detail = [
            {
                "intent": intent_name,
                "example_count": len(examples),
                "sample_example": examples[0] if examples else "",
                "mapped_action": self.rules_map.get(intent_name, "utter_fallback"),
            }
            for intent_name, examples in self.intent_examples.items()
        ]
        return {
            "version": self.config.get("version", "3.1"),
            "language": self.config.get("language", "vi"),
            "pipeline": [comp.get("name") for comp in self.config.get("pipeline", [])],
            "policies": [pol.get("name") for pol in self.config.get("policies", [])],
            "intents_count": len(self.classes_),
            "entities": self.domain.get("entities", []),
            "total_training_samples": self.total_training_samples,
            "train_accuracy": self.train_accuracy,
            "fallback_threshold": self.fallback_threshold,
            "last_trained_at": self.last_trained_at,
            "intents_detail": intents_detail,
        }


_SINGLETON_ENGINE: Optional[RasaNLUEngine] = None


def get_nlu_engine() -> RasaNLUEngine:
    global _SINGLETON_ENGINE
    if _SINGLETON_ENGINE is None:
        _SINGLETON_ENGINE = RasaNLUEngine()
    return _SINGLETON_ENGINE


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train or test Retina Rasa-style NLU Engine")
    parser.add_argument("--train", action="store_true", help="Force re-train NLU model from ai/nlu/data/nlu.yml")
    parser.add_argument("--parse", type=str, default=None, help="Parse a sample sentence and print JSON output")
    args = parser.parse_args()

    engine = RasaNLUEngine()
    if args.train:
        stats = engine.train()
        print(json.dumps(stats, ensure_ascii=False, indent=2))
    if args.parse:
        res = engine.handle_message(args.parse)
        print(json.dumps(res, ensure_ascii=False, indent=2))
