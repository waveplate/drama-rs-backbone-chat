import { CHAT_COMPLETIONS_PATH, type Info } from "./api";
import { apiFetch } from "./connection";
import { DEFAULT_SYSTEM_PROMPT, GENERIC_SYSTEM_PROMPT, formatSystemPrompt, upgradeDefaultPrompt } from "./promptStore";

export type SpeechPart = "final" | "quotes" | "tagged" | "reasoning" | "all" | "none";
export interface SpeechRegexRule {
  pattern: string;
  replacement: string;
  flags: string;
  enabled: boolean;
}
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
  genericInstructions: string;
  generationPrefix: string;
  initialMessage: string;
  useSystemRole: boolean;
  roleGuard: boolean;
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
  speechPrefix: string;
  speechRegex: SpeechRegexRule[];
}
export interface ChatResult {
  message: ChatMessage;
  speechText: string;
  finishReason: string;
  usage?: { prompt_tokens: number; completion_tokens: number; dropped_messages?: number; context_tokens?: number };
}
const STORE = "drama.chat.v5";
export function loadChatSettings(): ChatSettings {
  let saved: Partial<ChatSettings> & { system?: string } = {};
  let roleGuard = false;
  let initialMessage = DEFAULT_SYSTEM_PROMPT;
  try {
    const current = localStorage.getItem(STORE);
    const previous = localStorage.getItem("drama.chat.v4") ?? localStorage.getItem("drama.chat.v3");
    saved = JSON.parse(current ?? previous ?? localStorage.getItem("drama.chat.v2") ?? localStorage.getItem("drama.chat.v1") ?? "{}") ?? {};
    // Enable labels when migrating older versions; preserve later preferences.
    roleGuard = current === null ? true : saved.roleGuard !== false;
    const existing = typeof saved.initialMessage === "string" ? saved.initialMessage : saved.system;
    if (typeof existing === "string" && (current !== null || localStorage.getItem("drama.chat.v4") !== null || existing.trim())) initialMessage = upgradeDefaultPrompt(existing);
  } catch {}
  return {
    genericInstructions: saved.genericInstructions ?? GENERIC_SYSTEM_PROMPT,
    generationPrefix: saved.generationPrefix ?? "[",
    initialMessage,
    useSystemRole: false,
    roleGuard,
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
    speechPrefix: typeof saved.speechPrefix === "string" ? saved.speechPrefix : "",
    speechRegex: Array.isArray(saved.speechRegex) ? saved.speechRegex.filter((r) => r &&
      typeof r.pattern === "string" && typeof r.replacement === "string" &&
      typeof r.flags === "string" && typeof r.enabled === "boolean") : [],
  };
}
export function saveChatSettings(settings: ChatSettings) {
  try { localStorage.setItem(STORE, JSON.stringify(settings)); } catch {}
}

export function editedMessage(message: ChatMessage, content: string): ChatMessage {
  return { ...message, content, reasoning_content: "", reasoning_complete: true,
    reasoning_unseparated: false, raw_content: undefined, finish_reason: undefined };
}

/** Re-answer a user turn without sending its old answer or any later turns. */
export function historyForResend(history: ChatMessage[], message: ChatMessage, content = message.content): ChatMessage[] {
  const index = history.indexOf(message);
  if (index < 0 || message.role !== "user" || !content.trim()) throw new Error("Choose a non-empty user message to re-send.");
  return [...history.slice(0, index), content === message.content ? message : editedMessage(message, content)];
}

function compileSpeechRegex(rule: SpeechRegexRule): RegExp {
  const literal = rule.pattern.match(/^\/([\s\S]*)\/([a-z]*)$/i);
  return literal ? new RegExp(literal[1], literal[2]) : new RegExp(rule.pattern, rule.flags);
}

export function speechRegexError(rule: SpeechRegexRule): string {
  if (!rule.enabled || !rule.pattern) return "";
  try { compileSpeechRegex(rule); return ""; }
  catch (e: any) { return e.message ?? String(e); }
}

export function validateSpeechSettings(settings: ChatSettings) {
  settings.speechRegex.forEach((rule, index) => {
    const error = speechRegexError(rule);
    if (error) throw new Error(`Speech regex ${index + 1}: ${error}`);
  });
}

/** Transform only speech; the displayed response and model context stay intact. */
export function prepareSpeech(text: string, settings: ChatSettings): string {
  if (!text.trim()) return "";
  validateSpeechSettings(settings);
  for (const rule of settings.speechRegex) {
    if (rule.enabled && rule.pattern) text = text.replace(compileSpeechRegex(rule), rule.replacement);
  }
  text = text.trim();
  if (!text) return "";
  return [settings.speechPrefix.trim(), text].filter(Boolean).join("\n").replace(/\.{3,}|…/g, ".");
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
  const initialMessage = formatSystemPrompt([settings.genericInstructions, settings.initialMessage.replace(/^System prompt:\s*/i, "")].filter(Boolean).join("\n\n"));
  // Servers discovered through OpenAPI may only accept prompts in messages.
  const usePromptMessage = localChat?.enabled === "unknown";
  if (usePromptMessage && initialMessage) {
    messages.unshift({ role: settings.useSystemRole ? "system" : "user", content: initialMessage });
  }
  const body = { messages, temperature: settings.temperature, max_tokens: maxTokens,
      initial_message: usePromptMessage ? undefined : initialMessage,
      use_system_role: usePromptMessage ? undefined : settings.useSystemRole,
      role_guard: settings.roleGuard,
      generation_prefix: settings.thinking ? "" : settings.generationPrefix,
      thinking: settings.thinking, keep_reasoning: settings.keepReasoning,
      keep_last_messages: keep, context_tokens: context, overflow: settings.overflow,
      top_k: settings.topK, top_p: settings.topP, seed, speech_part: settings.speechPart, speech_tag: settings.speechTag };
  const response = await apiFetch(CHAT_COMPLETIONS_PATH, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body), signal });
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
