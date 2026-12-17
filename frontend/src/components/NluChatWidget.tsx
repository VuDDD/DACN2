import React, { useState, useRef, useEffect } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import {
  Bot,
  X,
  Send,
  Sparkles,
  Cpu,
  Tag,
  Maximize2,
  Eye,
  EyeOff,
} from 'lucide-react';
import {
  ChatMessageItem,
  nluApi,
  renderFormattedText,
} from '../services/nluService';

const INITIAL_WELCOME: ChatMessageItem = {
  id: 'welcome-0',
  role: 'bot',
  text:
    'Xin chào Bác sĩ! Tôi là **Trợ lý Y khoa Rasa NLU**.\n\nBạn có thể hỏi tôi về **kiến thức Bệnh võng mạc đái tháo đường** (`MA, HE, EX, SE, ICDR`) hoặc **hướng dẫn sử dụng hệ thống** (`Canvas Viewer, Analysis Studio, xuất PDF/Excel`).',
  timestamp: new Date().toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit' }),
  quickReplies: [
    'Bệnh võng mạc đái tháo đường là gì?',
    'Vi phình mạch MA là gì?',
    'Thang phân độ ICDR gồm mấy mức?',
    'Hướng dẫn dùng Split Slider trên Canvas',
  ],
};

export const NluChatWidget: React.FC = () => {
  const location = useLocation();
  const navigate = useNavigate();

  const [isOpen, setIsOpen] = useState(false);
  const [showNluTags, setShowNluTags] = useState(true);
  const [input, setInput] = useState('');
  const [isSending, setIsSending] = useState(false);
  const [messages, setMessages] = useState<ChatMessageItem[]>([INITIAL_WELCOME]);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (isOpen) {
      messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages, isOpen]);

  // Hide floating widget when already viewing the full-screen NLU Studio page
  if (location.pathname === '/nlu') {
    return null;
  }

  const handleSend = async (customText?: string) => {
    const textToSend = (customText ?? input).trim();
    if (!textToSend || isSending) return;

    const now = new Date().toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit' });
    const userMsg: ChatMessageItem = {
      id: `u-${Date.now()}`,
      role: 'user',
      text: textToSend,
      timestamp: now,
    };

    setMessages((prev) => [...prev, userMsg]);
    if (!customText) setInput('');
    setIsSending(true);

    try {
      const data = await nluApi.sendMessage(textToSend, 'floating_widget_session');
      const botMsg: ChatMessageItem = {
        id: `b-${Date.now()}`,
        role: 'bot',
        text: data.reply,
        timestamp: new Date().toLocaleTimeString('vi-VN', { hour: '2-digit', minute: '2-digit' }),
        nlu: data.nlu,
        actionExecuted: data.action_executed,
        quickReplies: data.quick_replies,
      };
      setMessages((prev) => [...prev, botMsg]);
    } catch {
      setMessages((prev) => [
        ...prev,
        {
          id: `err-${Date.now()}`,
          role: 'bot',
          text: 'Không thể kết nối tới dịch vụ Rasa NLU trên Backend (:8000). Vui lòng kiểm tra máy chủ FastAPI.',
          timestamp: now,
        },
      ]);
    } finally {
      setIsSending(false);
    }
  };

  const latestQuickReplies =
    [...messages].reverse().find((m) => m.role === 'bot' && m.quickReplies?.length)?.quickReplies || [];

  return (
    <div className="fixed bottom-5 right-5 z-50 flex flex-col items-end">
      {isOpen && (
        <div className="mb-3 w-[390px] sm:w-[430px] h-[560px] bg-white rounded-2xl shadow-2xl border border-slate-200 flex flex-col overflow-hidden">
          {/* Header */}
          <div className="bg-gradient-to-r from-slate-900 via-slate-800 to-sky-900 text-white px-4 py-3 flex items-center justify-between shrink-0">
            <div className="flex items-center space-x-2.5">
              <div className="w-9 h-9 rounded-xl bg-sky-500/20 border border-sky-400/40 flex items-center justify-center">
                <Bot className="w-5 h-5 text-sky-300" />
              </div>
              <div>
                <div className="flex items-center space-x-1.5">
                  <h3 className="text-sm font-bold tracking-tight">Trợ lý Y khoa NLU</h3>
                  <span className="px-1.5 py-0.5 text-[10px] font-semibold rounded bg-emerald-500/20 text-emerald-300 border border-emerald-400/30">
                    Rasa 3.1
                  </span>
                </div>
                <p className="text-[11px] text-slate-300">
                  Hỏi đáp Bệnh võng mạc DR & Hướng dẫn hệ thống
                </p>
              </div>
            </div>

            <div className="flex items-center space-x-1">
              <button
                type="button"
                onClick={() => setShowNluTags((v) => !v)}
                title={showNluTags ? 'Ẩn thẻ Intent & Entity' : 'Hiện thẻ Intent & Entity'}
                className={`p-1.5 rounded-lg text-xs transition ${
                  showNluTags
                    ? 'bg-sky-500/30 text-sky-200 border border-sky-400/40'
                    : 'text-slate-400 hover:bg-slate-700/60 hover:text-white'
                }`}
              >
                {showNluTags ? <Eye className="w-4 h-4" /> : <EyeOff className="w-4 h-4" />}
              </button>
              <button
                type="button"
                onClick={() => {
                  setIsOpen(false);
                  navigate('/nlu');
                }}
                title="Mở trang Studio NLU đầy đủ"
                className="p-1.5 rounded-lg text-slate-300 hover:bg-slate-700/60 hover:text-white transition"
              >
                <Maximize2 className="w-4 h-4" />
              </button>
              <button
                type="button"
                onClick={() => setIsOpen(false)}
                title="Thu gọn"
                className="p-1.5 rounded-lg text-slate-300 hover:bg-slate-700/60 hover:text-white transition"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          </div>

          {/* Messages */}
          <div className="flex-1 overflow-y-auto p-3.5 space-y-3 bg-slate-50">
            {messages.map((msg) => (
              <div
                key={msg.id}
                className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}
              >
                <div
                  className={`max-w-[88%] rounded-2xl px-3.5 py-2.5 text-xs leading-relaxed shadow-sm ${
                    msg.role === 'user'
                      ? 'bg-sky-600 text-white rounded-br-sm'
                      : 'bg-white text-slate-700 border border-slate-200/90 rounded-bl-sm'
                  }`}
                >
                  {msg.role === 'user' ? msg.text : renderFormattedText(msg.text)}
                </div>

                {/* Inline NLU Intent + Confidence + Entities Card */}
                {msg.role === 'bot' && showNluTags && msg.nlu && (
                  <div className="mt-1.5 max-w-[88%] rounded-xl bg-slate-900 text-slate-200 px-3 py-2 text-[11px] border border-slate-700 shadow-sm space-y-1.5">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="inline-flex items-center space-x-1 px-1.5 py-0.5 rounded bg-sky-500/20 text-sky-300 border border-sky-500/30 font-mono">
                        <Cpu className="w-3 h-3" />
                        <span>{msg.nlu.intent.name}</span>
                      </span>
                      <span
                        className={`px-1.5 py-0.5 rounded font-semibold ${
                          msg.nlu.intent.confidence >= 0.65
                            ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                            : 'bg-amber-500/20 text-amber-300 border border-amber-500/30'
                        }`}
                      >
                        {(msg.nlu.intent.confidence * 100).toFixed(1)}%
                      </span>
                      <span className="text-[10px] text-slate-400 ml-auto">
                        {msg.nlu.processing_time_ms} ms
                      </span>
                    </div>

                    {msg.nlu.entities.length > 0 && (
                      <div className="flex flex-wrap items-center gap-1 pt-0.5 border-t border-slate-800">
                        <Tag className="w-3 h-3 text-purple-400 shrink-0" />
                        {msg.nlu.entities.map((ent, idx) => (
                          <span
                            key={`${ent.entity}-${idx}`}
                            className="px-1.5 py-0.5 rounded bg-purple-500/20 text-purple-200 border border-purple-400/30 font-mono text-[10px]"
                          >
                            {ent.entity}=<b>{ent.value}</b>
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                )}

                <span className="text-[10px] text-slate-400 mt-0.5 px-1">{msg.timestamp}</span>
              </div>
            ))}

            {isSending && (
              <div className="flex items-center space-x-2 text-xs text-slate-500 px-2">
                <Sparkles className="w-3.5 h-3.5 text-sky-500 animate-spin" />
                <span>Đang phân tích Intent & Entities...</span>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>

          {/* Quick Replies */}
          {latestQuickReplies.length > 0 && (
            <div className="px-3 py-2 bg-white border-t border-slate-100 flex gap-1.5 overflow-x-auto shrink-0">
              {latestQuickReplies.map((qr, i) => (
                <button
                  key={i}
                  type="button"
                  disabled={isSending}
                  onClick={() => handleSend(qr)}
                  className="shrink-0 px-2.5 py-1 rounded-full text-[11px] font-medium bg-sky-50 text-sky-700 hover:bg-sky-100 border border-sky-200/80 transition"
                >
                  {qr}
                </button>
              ))}
            </div>
          )}

          {/* Input Form */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              handleSend();
            }}
            className="p-2.5 bg-white border-t border-slate-200 flex items-center space-x-2 shrink-0"
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Nhập câu hỏi y khoa DR hoặc thao tác..."
              className="flex-1 text-xs px-3 py-2 rounded-xl border border-slate-200 focus:outline-none focus:ring-2 focus:ring-sky-500 focus:border-transparent"
            />
            <button
              type="submit"
              disabled={!input.trim() || isSending}
              className="p-2 rounded-xl bg-sky-600 text-white hover:bg-sky-700 disabled:opacity-40 transition shadow-sm"
            >
              <Send className="w-4 h-4" />
            </button>
          </form>
        </div>
      )}

      {/* Floating Launcher Button */}
      <button
        type="button"
        onClick={() => setIsOpen((prev) => !prev)}
        className="group flex items-center space-x-2.5 px-4 py-3 rounded-full bg-gradient-to-r from-sky-600 to-teal-600 text-white shadow-lg shadow-sky-600/30 hover:shadow-xl hover:scale-[1.02] transition-all"
      >
        <Bot className="w-5 h-5" />
        <span className="text-xs font-bold tracking-wide">
          {isOpen ? 'Đóng Trợ lý NLU' : 'Trợ lý Y khoa NLU'}
        </span>
      </button>
    </div>
  );
};
