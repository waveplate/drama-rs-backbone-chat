import { CHAT_COMPLETIONS_PATH, type Info } from "./api";

export type SpeechPart = "final" | "quotes" | "tagged" | "reasoning" | "all" | "none";
export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  reasoning_content?: string;
  reasoning_complete?: boolean;
  reasoning_unseparated?: boolean;
  raw_content?: string;
  finish_reason?: string;
  thinking_requested?: boolean;
}
export interface ChatSettings {
  initialMessage: string;
  useSystemRole: boolean;
  temperature: number;
  maxTokens: string;
  autoSpeak: boolean;
  thinking: boolean;
  keepReasoning: boolean;
  keepLastMessages: string;
  contextTokens: string;
  overflow: "trim" | "error";
  topK: number;
  topP: number;
  seed: string;
  speechPart: SpeechPart;
  speechTag: string;
}
export interface ChatResult {
  message: ChatMessage;
  speechText: string;
  finishReason: string;
  usage?: { prompt_tokens: number; completion_tokens: number; dropped_messages?: number; context_tokens?: number };
}
const STORE = "drama.chat.v2";
export function loadChatSettings(): ChatSettings {
  let saved: Partial<ChatSettings> & { system?: string } = {};
  try {
    saved = JSON.parse(localStorage.getItem(STORE) ?? localStorage.getItem("drama.chat.v1") ?? "{}") ?? {};
  } catch {}
  return {
    initialMessage: typeof saved.initialMessage === "string" ? saved.initialMessage : typeof saved.system === "string" ? saved.system : "",
    useSystemRole: saved.useSystemRole === true,
    temperature: saved.temperature ?? 0.7,
    maxTokens: saved.maxTokens ?? "512",
    autoSpeak: saved.autoSpeak !== false,
    thinking: saved.thinking === true,
    keepReasoning: saved.keepReasoning === true,
    keepLastMessages: saved.keepLastMessages ?? "",
    contextTokens: saved.contextTokens ?? "",
    overflow: saved.overflow ?? "trim",
    topK: saved.topK ?? 40,
    topP: saved.topP ?? 0.9,
    seed: saved.seed ?? "0",
    speechPart: saved.speechPart ?? "final",
    speechTag: saved.speechTag ?? "say",
  };
}
export function saveChatSettings(settings: ChatSettings) {
  try { localStorage.setItem(STORE, JSON.stringify(settings)); } catch {}
}
function integer(value: string, label: string, minimum: number): number | undefined {
  if (!value.trim()) return undefined;
  const n = Number(value);
  if (!Number.isSafeInteger(n) || n < minimum) throw new Error(`${label} must be a whole number of at least ${minimum}, or blank.`);
  return n;
}
function stripBlocks(text: string, open: string, close: string): string {
  let result = "", rest = text;
  while (rest.includes(open)) {
    const start = rest.indexOf(open);
    result += rest.slice(0, start);
    const after = rest.slice(start + open.length), end = after.indexOf(close);
    if (end < 0) return result;
    rest = after.slice(end + close.length);
  }
  return result + rest;
}
/** Speech is selected independently from what remains visible or in context. */
export function speechText(message: ChatMessage, settings: ChatSettings): string {
  const reasoning = message.reasoning_content ?? "";
  if (settings.speechPart === "none") return "";
  let text = settings.speechPart === "reasoning" ? reasoning : settings.speechPart === "all"
    ? [reasoning, message.content].filter(Boolean).join("\n\n") : message.content;
  text = stripBlocks(stripBlocks(stripBlocks(text, "```", "```"), "~~~", "~~~"), "<silent>", "</silent>");
  if (settings.speechPart === "tagged") {
    const chunks: string[] = [], open = `<${settings.speechTag}>`, close = `</${settings.speechTag}>`;
    while (text.includes(open)) {
      const after = text.slice(text.indexOf(open) + open.length), end = after.indexOf(close);
      if (end < 0) break;
      chunks.push(after.slice(0, end).trim()); text = after.slice(end + close.length);
    }
    text = chunks.join("\n");
  } else if (settings.speechPart === "quotes") {
    const chunks: string[] = []; let end = "", current = "", escaped = false;
    for (const c of text) {
      if (escaped) { if (end) current += c; escaped = false; continue; }
      if (c === "\\") { escaped = true; continue; }
      if (c === end) { chunks.push(current.trim()); current = ""; end = ""; }
      else if (end) current += c;
      else if (c === '"' || c === "“") end = c === "“" ? "”" : '"';
    }
    text = chunks.join("\n");
  } else {
    text = text.split(`<${settings.speechTag}>`).join("").split(`</${settings.speechTag}>`).join("");
  }
  return text.trim();
}
export async function completeChat(settings: ChatSettings, history: ChatMessage[], signal: AbortSignal, localChat?: Info["chat"]): Promise<ChatResult> {
  const maxTokens = integer(settings.maxTokens, "Max response tokens", 1);
  const keep = integer(settings.keepLastMessages, "Prior messages", 0);
  const context = integer(settings.contextTokens, "Context budget", 3);
  const seed = integer(settings.seed, "Seed", 0);
  if (!/^[a-zA-Z0-9_-]{1,32}$/.test(settings.speechTag)) throw new Error("Speech tag must be 1–32 letters, digits, underscores or hyphens.");
  const messages: Record<string, unknown>[] = history.map((m) => {
    const message: Record<string, unknown> = { role: m.role, content: m.content };
    if (m.role === "assistant" && m.reasoning_content !== undefined) {
      const keep = settings.keepReasoning && m.reasoning_complete !== false;
      message.reasoning_content = keep ? m.reasoning_content : "";
      message.reasoning_complete = m.reasoning_complete !== false;
    }
    return message;
  });
  const initialMessage = settings.initialMessage.trim();
  // Servers discovered through OpenAPI may only accept prompts in messages.
  const usePromptMessage = localChat?.enabled === "unknown";
  if (usePromptMessage && initialMessage) {
    messages.unshift({ role: settings.useSystemRole ? "system" : "user", content: initialMessage });
  }
  const body = { messages, temperature: settings.temperature, max_tokens: maxTokens,
      initial_message: usePromptMessage ? undefined : initialMessage,
      use_system_role: usePromptMessage ? undefined : settings.useSystemRole,
      thinking: settings.thinking, keep_reasoning: settings.keepReasoning,
      keep_last_messages: keep, context_tokens: context, overflow: settings.overflow,
      top_k: settings.topK, top_p: settings.topP, seed, speech_part: settings.speechPart, speech_tag: settings.speechTag };
  const response = await fetch(CHAT_COMPLETIONS_PATH, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body), signal });
  if (!response.ok) throw new Error((await response.text()).trim() || `Chat returned HTTP ${response.status}.`);
  const data = await response.json();
  const result = data?.choices?.[0];
  const raw = result?.message;
  const text = typeof raw?.content === "string" ? raw.content : "";
  // Explicit response channels are authoritative; do not parse already-separated
  // final text again (it may itself mention thinking markers).
  const message: ChatMessage = { role: "assistant", content: text,
    reasoning_content: typeof raw?.reasoning_content === "string" ? raw.reasoning_content : "",
    reasoning_complete: raw?.reasoning_complete ?? true,
    raw_content: typeof raw?.raw_content === "string" ? raw.raw_content : undefined,
    finish_reason: typeof result?.finish_reason === "string" ? result.finish_reason : undefined,
    thinking_requested: settings.thinking };
  message.reasoning_unseparated = typeof raw?.reasoning_unseparated === "boolean" ? raw.reasoning_unseparated
    : message.reasoning_complete === false && !message.content.trim() && !!message.reasoning_content?.trim();
  if (!message.content && !message.reasoning_content) throw new Error(data?.error?.message || "The model returned no assistant text. Check the token limit.");
  return { message, speechText: typeof raw?.speech_text === "string" ? raw.speech_text : speechText(message, settings),
    finishReason: result?.finish_reason ?? "", usage: data?.usage };
}
