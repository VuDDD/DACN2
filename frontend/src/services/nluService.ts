import React from 'react';
import api from './api';

export interface NLUIntentScore {
  name: string;
  confidence: number;
}

export interface NLUEntity {
  entity: string;
  value: string;
  text: string;
  start: number;
  end: number;
  confidence_entity: number;
  extractor: string;
}

export interface NLUParseResult {
  text: string;
  intent: NLUIntentScore;
  entities: NLUEntity[];
  intent_ranking: NLUIntentScore[];
  processing_time_ms: number;
}

export interface NLUChatTurnResponse {
  sender_id: string;
  reply: string;
  action_executed: string;
  quick_replies: string[];
  slots: Record<string, string | null>;
  nlu: NLUParseResult;
}

export interface NLUDomainSummary {
  version: string;
  language: string;
  pipeline: string[];
  policies: string[];
  intents_count: number;
  entities: string[];
  total_training_samples: number;
  train_accuracy: number;
  fallback_threshold: number;
  last_trained_at?: string | null;
  intents_detail: {
    intent: string;
    example_count: number;
    sample_example: string;
    mapped_action: string;
  }[];
}

export interface NLUTrainResponse {
  status: string;
  intents_count: number;
  training_samples: number;
  train_accuracy: number;
  training_time_ms: number;
  trained_at?: string | null;
  checkpoint_path: string;
}

export interface ChatMessageItem {
  id: string;
  role: 'user' | 'bot';
  text: string;
  timestamp: string;
  nlu?: NLUParseResult;
  actionExecuted?: string;
  quickReplies?: string[];
}

export const nluApi = {
  sendMessage: async (message: string, senderId = 'retina_web_session'): Promise<NLUChatTurnResponse> => {
    const res = await api.post<NLUChatTurnResponse>('/nlu/webhook', {
      message,
      sender_id: senderId,
    });
    return res.data;
  },

  parseOnly: async (text: string): Promise<NLUParseResult> => {
    const res = await api.post<NLUParseResult>('/nlu/parse', { text });
    return res.data;
  },

  getDomainInfo: async (): Promise<NLUDomainSummary> => {
    const res = await api.get<NLUDomainSummary>('/nlu/domain-info');
    return res.data;
  },

  retrainModel: async (): Promise<NLUTrainResponse> => {
    const res = await api.post<NLUTrainResponse>('/nlu/train');
    return res.data;
  },
};

/**
 * Lightweight inline formatter for **bold** and `code` tokens inside NLU responses.
 */
export const renderFormattedText = (content: string): React.ReactNode => {
  const lines = content.split('\n');
  return lines.map((line, lineIdx) => {
    if (line.trim() === '---') {
      return React.createElement('hr', {
        key: lineIdx,
        className: 'my-2 border-slate-200',
      });
    }
    const tokens = line.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
    const children: React.ReactNode[] = tokens.map((tok, tokIdx) => {
      if (tok.startsWith('**') && tok.endsWith('**')) {
        return React.createElement(
          'strong',
          { key: tokIdx, className: 'font-semibold text-slate-900' },
          tok.slice(2, -2)
        );
      }
      if (tok.startsWith('`') && tok.endsWith('`')) {
        return React.createElement(
          'code',
          {
            key: tokIdx,
            className:
              'px-1.5 py-0.5 mx-0.5 rounded bg-sky-50 text-sky-700 border border-sky-200/70 font-mono text-[11px]',
          },
          tok.slice(1, -1)
        );
      }
      return React.createElement(React.Fragment, { key: tokIdx }, tok);
    });

    if (lineIdx < lines.length - 1) {
      children.push(React.createElement('br', { key: `br-${lineIdx}` }));
    }

    return React.createElement(React.Fragment, { key: lineIdx }, ...children);
  });
};
