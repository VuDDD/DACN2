import React, { useState, useEffect, useRef } from 'react';
import {
  Bot,
  Send,
  Cpu,
  Tag,
  RefreshCw,
  CheckCircle2,
  Layers,
  BookOpen,
  Compass,
  Activity,
  Sparkles,
  Database,
} from 'lucide-react';
import {
  ChatMessageItem,
  NLUDomainSummary,
  NLUParseResult,
  nluApi,
  renderFormattedText,
} from '../services/nluService';

const SAMPLE_GROUPS = [
  {
    title: 'Kiến thức Bệnh lý DR',
    icon: BookOpen,
    prompts: [
      'Bệnh võng mạc đái tháo đường là gì?',
      'Vi phình mạch MA là gì?',
      'Xuất tiết mềm SE khác gì xuất tiết cứng EX?',
      'Xuất huyết võng mạc HE nguy hiểm không?',
    ],
  },
  {
    title: 'Phân độ ICDR & Mô hình AI',
    icon: Activity,
    prompts: [
      'Thang phân độ ICDR gồm mấy mức?',
      'Khi nào được xếp vào mức Severe NPDR?',
      'Công thức quy đổi diện tích mm2 và % FOV',
      'So sánh mô hình U-Net và Attention U-Net trên IDRiD',
    ],
  },
  {
    title: 'Hướng dẫn Sử dụng Hệ thống',
    icon: Compass,
    prompts: [
      'Làm sao để thêm hồ sơ bệnh nhân mới?',
      'Hướng dẫn chạy chẩn đoán ở Analysis Studio',
      'Thanh trượt Split Slider trên Canvas Viewer dùng thế nào?',
      'Làm sao để xuất phiếu kết quả chẩn đoán PDF và Excel?',
    ],
  },
];

export const NluAssistant: React.FC = () => {
  const [domainInfo, setDomainInfo] = useState<NLUDomainSummary | null>(null);
  const [messages, setMessages] = useState<ChatMessageItem[]>([
    {
      id: 'studio-welcome',
      role: 'bot',
      text:
        'Chào mừng bạn đến với **Phòng Trợ lý Y khoa & Kiểm định Rasa NLU**!\n\nHãy chọn một câu hỏi mẫu hoặc nhập câu hỏi bất kỳ bằng tiếng Việt (có dấu hoặc không dấu). Toàn bộ quá trình phân loại **Intent**, phân phối xác suất **Intent Ranking**, bóc tách thực thể **Entities** và **Dialogue Slots** sẽ hiển thị trực tiếp ở bảng bên phải.',
      timestamp: new Date().toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit' }),
      quickReplies: [
        'Vi phình mạch MA là gì?',
        'Khi nào được xếp vào mức Severe NPDR?',
        'So sánh U-Net và Attention U-Net',
        'Hướng dẫn dùng Split Slider trên Canvas',
      ],
    },
  ]);
  const [activeNlu, setActiveNlu] = useState<NLUParseResult | null>(null);
  const [activeAction, setActiveAction] = useState<string>('utter_greet');
  const [activeSlots, setActiveSlots] = useState<Record<string, string | null>>({});
  const [input, setInput] = useState('');
  const [isSending, setIsSending] = useState(false);
  const [isTraining, setIsTraining] = useState(false);
  const [trainBanner, setTrainBanner] = useState<string | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    nluApi
      .getDomainInfo()
      .then(setDomainInfo)
      .catch(() => {});
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  const handleSend = async (customQuery?: string) => {
    const query = (customQuery ?? input).trim();
    if (!query || isSending) return;

    const now = new Date().toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit' });
    setMessages((prev) => [
      ...prev,
      { id: `u-${Date.now()}`, role: 'user', text: query, timestamp: now },
    ]);
    if (!customQuery) setInput('');
    setIsSending(true);

    try {
      const res = await nluApi.sendMessage(query, 'nlu_studio_session');
      setActiveNlu(res.nlu);
      setActiveAction(res.action_executed);
      setActiveSlots(res.slots);

      setMessages((prev) => [
        ...prev,
        {
          id: `b-${Date.now()}`,
          role: 'bot',
          text: res.reply,
          timestamp: new Date().toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit' }),
          nlu: res.nlu,
          actionExecuted: res.action_executed,
          quickReplies: res.quick_replies,
        },
      ]);
    } catch {
      setMessages((prev) => [
        ...prev,
        {
          id: `err-${Date.now()}`,
          role: 'bot',
          text: 'Lỗi kết nối API `/api/nlu/webhook`. Hãy chắc chắn Backend FastAPI đang chạy ở cổng 8000.',
          timestamp: now,
        },
      ]);
    } finally {
      setIsSending(false);
    }
  };

  const handleRetrain = async () => {
    setIsTraining(true);
    setTrainBanner(null);
    try {
      const res = await nluApi.retrainModel();
      const updated = await nluApi.getDomainInfo();
      setDomainInfo(updated);
      setTrainBanner(
        `Huấn luyện hoàn tất ${res.training_samples} mẫu (${res.intents_count} Intents) trong ${res.training_time_ms} ms • Độ chính xác tập huấn luyện: ${(res.train_accuracy * 100).toFixed(1)}%`
      );
    } catch {
      setTrainBanner('Không thể huấn luyện lại mô hình. Vui lòng kiểm tra kết nối máy chủ.');
    } finally {
      setIsTraining(false);
    }
  };

  return (
    <div className="p-6 max-w-[1440px] mx-auto space-y-5">
      {/* Page Header & NLU Model Telemetry Bar */}
      <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
        <div className="flex items-start space-x-3.5">
          <div className="w-12 h-12 rounded-2xl bg-gradient-to-br from-sky-600 to-teal-600 text-white flex items-center justify-center shadow-md shadow-sky-600/20 shrink-0">
            <Bot className="w-6 h-6" />
          </div>
          <div>
            <div className="flex items-center space-x-2">
              <h1 className="text-xl font-bold text-slate-900">
                Trợ lý Y khoa & Kiểm định Rasa NLU
              </h1>
              <span className="px-2.5 py-0.5 text-xs font-semibold rounded-full bg-sky-50 text-sky-700 border border-sky-200">
                Rasa {domainInfo?.version || '3.1'} Schema • VI
              </span>
            </div>
            <p className="text-xs text-slate-500 mt-1">
              Hỏi đáp chuyên sâu Bệnh võng mạc đái tháo đường (DR), phân tầng ICDR và hướng dẫn vận hành hệ thống kèm giải phẫu Intent & Entity thời gian thực.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {domainInfo && (
            <div className="flex items-center space-x-4 px-4 py-2 rounded-xl bg-slate-50 border border-slate-200 text-xs">
              <div>
                <span className="text-slate-400 block text-[10px] uppercase font-semibold">Intents</span>
                <span className="font-bold text-slate-800">{domainInfo.intents_count} lớp</span>
              </div>
              <div className="h-6 w-px bg-slate-200" />
              <div>
                <span className="text-slate-400 block text-[10px] uppercase font-semibold">Mẫu nlu.yml</span>
                <span className="font-bold text-slate-800">{domainInfo.total_training_samples} câu</span>
              </div>
              <div className="h-6 w-px bg-slate-200" />
              <div>
                <span className="text-slate-400 block text-[10px] uppercase font-semibold">Train Acc</span>
                <span className="font-bold text-emerald-600">
                  {(domainInfo.train_accuracy * 100).toFixed(1)}%
                </span>
              </div>
            </div>
          )}

          <button
            type="button"
            onClick={handleRetrain}
            disabled={isTraining}
            className="inline-flex items-center space-x-2 px-4 py-2.5 rounded-xl bg-slate-900 text-white text-xs font-semibold hover:bg-slate-800 disabled:opacity-50 transition shadow-sm"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${isTraining ? 'animate-spin' : ''}`} />
            <span>{isTraining ? 'Đang huấn luyện...' : 'Huấn luyện lại nlu.yml'}</span>
          </button>
        </div>
      </div>

      {trainBanner && (
        <div className="rounded-xl bg-emerald-50 border border-emerald-200 px-4 py-2.5 text-xs text-emerald-800 flex items-center space-x-2">
          <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
          <span>{trainBanner}</span>
        </div>
      )}

      {/* Categorized Quick Demo Prompts */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3.5">
        {SAMPLE_GROUPS.map((grp) => {
          const Icon = grp.icon;
          return (
            <div
              key={grp.title}
              className="bg-white rounded-xl border border-slate-200 p-3.5 shadow-sm space-y-2"
            >
              <div className="flex items-center space-x-2 text-xs font-bold text-slate-800">
                <Icon className="w-4 h-4 text-sky-600" />
                <span>{grp.title}</span>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {grp.prompts.map((p) => (
                  <button
                    key={p}
                    type="button"
                    disabled={isSending}
                    onClick={() => handleSend(p)}
                    className="text-left text-[11px] px-2.5 py-1 rounded-lg bg-slate-50 hover:bg-sky-50 text-slate-700 hover:text-sky-700 border border-slate-200/80 hover:border-sky-200 transition"
                  >
                    {p}
                  </button>
                ))}
              </div>
            </div>
          );
        })}
      </div>

      {/* Main 2-Column Workspace: Chat Console (Left) + Rasa NLU X-Ray Inspector (Right) */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        {/* Left: Chat Conversation */}
        <div className="lg:col-span-7 bg-white rounded-2xl border border-slate-200 shadow-sm flex flex-col h-[580px] overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-200 bg-slate-50/80 flex items-center justify-between">
            <span className="text-xs font-bold text-slate-700 uppercase tracking-wider">
              Khung Hội thoại Trợ lý Y khoa
            </span>
            <span className="text-[11px] text-slate-400">
              Bấm vào một tin nhắn Bot bất kỳ để soi chi tiết NLU bên phải
            </span>
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-3.5 bg-slate-50/40">
            {messages.map((m) => (
              <div
                key={m.id}
                onClick={() => {
                  if (m.nlu) {
                    setActiveNlu(m.nlu);
                    if (m.actionExecuted) setActiveAction(m.actionExecuted);
                  }
                }}
                className={`flex flex-col ${
                  m.role === 'user' ? 'items-end' : 'items-start'
                } ${m.nlu ? 'cursor-pointer' : ''}`}
              >
                <div
                  className={`max-w-[88%] rounded-2xl px-4 py-3 text-[13px] leading-relaxed shadow-sm ${
                    m.role === 'user'
                      ? 'bg-sky-600 text-white rounded-br-sm'
                      : 'bg-white text-slate-700 border border-slate-200 rounded-bl-sm hover:border-sky-300 transition'
                  }`}
                >
                  {m.role === 'user' ? m.text : renderFormattedText(m.text)}
                </div>

                {/* Inline Intent + Entity Badges inside Chat */}
                {m.role === 'bot' && m.nlu && (
                  <div className="mt-1.5 flex flex-wrap items-center gap-1.5 px-1">
                    <span className="inline-flex items-center space-x-1 px-2 py-0.5 rounded-md bg-slate-900 text-sky-300 text-[11px] font-mono">
                      <Cpu className="w-3 h-3" />
                      <span>Intent: {m.nlu.intent.name}</span>
                    </span>
                    <span className="px-2 py-0.5 rounded-md bg-emerald-50 text-emerald-700 border border-emerald-200 text-[11px] font-semibold">
                      {(m.nlu.intent.confidence * 100).toFixed(1)}%
                    </span>
                    {m.nlu.entities.map((ent, idx) => (
                      <span
                        key={`${ent.entity}-${idx}`}
                        className="inline-flex items-center space-x-1 px-2 py-0.5 rounded-md bg-purple-50 text-purple-700 border border-purple-200 text-[11px] font-mono"
                      >
                        <Tag className="w-3 h-3" />
                        <span>
                          {ent.entity}={ent.value}
                        </span>
                      </span>
                    ))}
                  </div>
                )}

                <span className="text-[10px] text-slate-400 mt-0.5 px-1">{m.timestamp}</span>
              </div>
            ))}

            {isSending && (
              <div className="flex items-center space-x-2 text-xs text-slate-500">
                <Sparkles className="w-4 h-4 text-sky-500 animate-spin" />
                <span>Pipeline Rasa NLU đang phân tích câu hỏi...</span>
              </div>
            )}
            <div ref={chatEndRef} />
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleSend();
            }}
            className="p-3 bg-white border-t border-slate-200 flex items-center space-x-2.5"
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ví dụ: Xuất tiết mềm SE cảnh báo điều gì? hoặc Cách xuất phiếu PDF..."
              className="flex-1 text-sm px-3.5 py-2.5 rounded-xl border border-slate-200 focus:outline-none focus:ring-2 focus:ring-sky-500"
            />
            <button
              type="submit"
              disabled={!input.trim() || isSending}
              className="inline-flex items-center space-x-1.5 px-4 py-2.5 rounded-xl bg-sky-600 text-white text-xs font-bold hover:bg-sky-700 disabled:opacity-40 transition shadow-sm"
            >
              <Send className="w-4 h-4" />
              <span>Gửi</span>
            </button>
          </form>
        </div>

        {/* Right: Rasa NLU X-Ray Inspector */}
        <div className="lg:col-span-5 bg-slate-900 text-slate-200 rounded-2xl border border-slate-800 shadow-sm p-5 flex flex-col justify-between h-[580px] overflow-y-auto space-y-4">
          <div className="space-y-4">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <div className="flex items-center space-x-2">
                <Layers className="w-4 h-4 text-sky-400" />
                <h2 className="text-sm font-bold text-white">
                  Rasa NLU Inspector (/api/nlu/parse)
                </h2>
              </div>
              {activeNlu && (
                <span className="text-[11px] px-2 py-0.5 rounded bg-slate-800 text-sky-300 font-mono">
                  {activeNlu.processing_time_ms} ms
                </span>
              )}
            </div>

            {!activeNlu ? (
              <div className="py-12 text-center space-y-2 text-slate-400 text-xs">
                <Cpu className="w-8 h-8 mx-auto text-slate-600" />
                <p>Chưa có lượt phân tích nào.</p>
                <p className="text-[11px] text-slate-500">
                  Hãy bấm vào một câu hỏi mẫu ở trên hoặc nhập câu chat để xem kết quả phân rã Intent Ranking, Entities và Slots.
                </p>
              </div>
            ) : (
              <>
                {/* Utterance & Top Intent */}
                <div className="rounded-xl bg-slate-800/80 border border-slate-700/70 p-3.5 space-y-2">
                  <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
                    Câu đầu vào (Utterance)
                  </div>
                  <p className="text-xs text-white font-medium italic">"{activeNlu.text}"</p>
                  <div className="pt-2 border-t border-slate-700/70 flex flex-wrap items-center justify-between gap-2 text-xs">
                    <div>
                      <span className="text-slate-400">Intent: </span>
                      <span className="font-mono font-bold text-sky-300">
                        {activeNlu.intent.name}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-400">Confidence: </span>
                      <span className="font-bold text-emerald-400">
                        {(activeNlu.intent.confidence * 100).toFixed(2)}%
                      </span>
                    </div>
                    <div className="w-full text-[11px] text-slate-400">
                      Rule Action: <code className="text-amber-300">{activeAction}</code>
                    </div>
                  </div>
                </div>

                {/* Extracted Entities */}
                <div className="space-y-2">
                  <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold flex items-center justify-between">
                    <span>Thực thể bóc tách (Entities)</span>
                    <span className="text-[10px] text-purple-300">
                      {activeNlu.entities.length} thực thể
                    </span>
                  </div>
                  {activeNlu.entities.length === 0 ? (
                    <div className="rounded-xl bg-slate-800/40 border border-slate-800 px-3 py-2 text-[11px] text-slate-500">
                      Không có thực thể chuyên biệt trong câu này.
                    </div>
                  ) : (
                    <div className="space-y-1.5">
                      {activeNlu.entities.map((ent, idx) => (
                        <div
                          key={idx}
                          className="rounded-xl bg-purple-950/40 border border-purple-500/30 px-3 py-2 text-xs flex items-center justify-between"
                        >
                          <div>
                            <span className="font-mono text-purple-300 font-semibold">
                              {ent.entity}
                            </span>
                            <span className="text-slate-400 mx-1.5">→</span>
                            <span className="font-bold text-white">{ent.value}</span>
                            <span className="text-[11px] text-slate-400 ml-1.5">
                              ("{ent.text}" [{ent.start}:{ent.end}])
                            </span>
                          </div>
                          <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 font-mono">
                            {ent.extractor}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                {/* Top-5 Intent Ranking */}
                <div className="space-y-2">
                  <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold">
                    Phân phối xác suất Top Intents (intent_ranking)
                  </div>
                  <div className="space-y-1.5">
                    {activeNlu.intent_ranking.slice(0, 5).map((rk, i) => {
                      const pct = Math.min(100, Math.max(1, rk.confidence * 100));
                      return (
                        <div key={rk.name} className="space-y-0.5">
                          <div className="flex justify-between text-[11px] font-mono">
                            <span className={i === 0 ? 'text-sky-300 font-bold' : 'text-slate-400'}>
                              #{i + 1} {rk.name}
                            </span>
                            <span className={i === 0 ? 'text-emerald-300 font-bold' : 'text-slate-400'}>
                              {(rk.confidence * 100).toFixed(1)}%
                            </span>
                          </div>
                          <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
                            <div
                              className={`h-full rounded-full ${
                                i === 0 ? 'bg-sky-400' : 'bg-slate-600'
                              }`}
                              style={{ width: `${pct}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Dialogue Slots */}
                <div className="space-y-1.5">
                  <div className="text-[11px] uppercase tracking-wider text-slate-400 font-semibold flex items-center space-x-1.5">
                    <Database className="w-3.5 h-3.5 text-teal-400" />
                    <span>Bộ nhớ Ngữ cảnh (Dialogue Slots)</span>
                  </div>
                  <div className="grid grid-cols-2 gap-1.5 text-[11px] font-mono">
                    {Object.entries(activeSlots).map(([k, v]) => (
                      <div
                        key={k}
                        className="px-2.5 py-1.5 rounded-lg bg-slate-800/70 border border-slate-700/60 flex justify-between"
                      >
                        <span className="text-slate-400">{k}:</span>
                        <span className={v ? 'text-teal-300 font-semibold' : 'text-slate-600'}>
                          {v || 'null'}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </>
            )}
          </div>

          {/* Pipeline Footer */}
          {domainInfo && (
            <div className="pt-3 border-t border-slate-800 text-[10px] text-slate-400 space-y-1">
              <div className="font-semibold text-slate-300">
                Pipeline (ai/nlu/config.yml):
              </div>
              <div className="flex flex-wrap gap-1">
                {domainInfo.pipeline.map((step, i) => (
                  <span
                    key={`${step}-${i}`}
                    className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 border border-slate-700 font-mono"
                  >
                    {step}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
