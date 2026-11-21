export type SpeechPart = "final" | "quotes" | "tagged" | "reasoning" | "all" | "none";
export interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  reasoning_content?: string;
  reasoning_complete?: boolean;
}
export interface ChatSettings {
  provider: "local" | "external";
  endpoint: string;
  model: string;
  system: string;
  temperature: number;
  maxTokens: string;
  autoSpeak: boolean;
  extra: string;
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
  let saved: Partial<ChatSettings> = {};
  try {
    const value = localStorage.getItem(STORE);
    saved = value ? JSON.parse(value) : { ...JSON.parse(localStorage.getItem("drama.chat.v1") ?? "{}"), provider: localStorage.getItem("drama.chat.v1") ? "external" : "local" };
  } catch {}
  return { provider: "local", endpoint: "http://127.0.0.1:8081/v1", model: "", system: "",
    temperature: 0.7, maxTokens: "512", autoSpeak: true, extra: "{}", thinking: false,
    keepReasoning: false, keepLastMessages: "", contextTokens: "", overflow: "trim", topK: 40,
    topP: 0.9, seed: "0", speechPart: "final", speechTag: "say", ...saved };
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
function endpointOf(value: string): string {
  let url: URL;
  try { url = new URL(value.trim()); } catch { throw new Error("Enter a complete chat API URL."); }
  if (!["http:", "https:"].includes(url.protocol) || url.username || url.password) throw new Error("Use an HTTP or HTTPS URL. Enter credentials in the API key field.");
  const path = url.pathname.replace(/\/+$/, "");
  url.pathname = path.endsWith("/chat/completions") ? path : `${path || "/v1"}/chat/completions`;
  url.hash = "";
  return url.toString();
}
function splitThinking(raw: string) {
  let thinking = !raw.includes("<think>") && raw.includes("</think>");
  let content = "", reasoning = "", offset = 0;
  for (const match of raw.matchAll(/<think>|<\/think>/g)) {
    const piece = raw.slice(offset, match.index);
    if (thinking) reasoning += piece; else content += piece;
    thinking = match[0] === "<think>";
    offset = match.index! + match[0].length;
  }
  if (thinking) reasoning += raw.slice(offset); else content += raw.slice(offset);
  return { content: content.trim(), reasoning: reasoning.trim(), complete: !thinking };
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
  const parts = splitThinking(message.content);
  const reasoning = message.reasoning_content ?? parts.reasoning;
  if (settings.speechPart === "none") return "";
  let text = settings.speechPart === "reasoning" ? reasoning : settings.speechPart === "all"
    ? [reasoning, parts.content].filter(Boolean).join("\n\n") : parts.content;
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
export async function completeChat(settings: ChatSettings, apiKey: string, history: ChatMessage[], signal: AbortSignal): Promise<ChatResult> {
  const maxTokens = integer(settings.maxTokens, "Max response tokens", 1);
  const keep = integer(settings.keepLastMessages, "Prior messages", 0);
  const context = integer(settings.contextTokens, "Context budget", 3);
  const seed = integer(settings.seed, "Seed", 0);
  if (!/^[a-zA-Z0-9_-]{1,32}$/.test(settings.speechTag)) throw new Error("Speech tag must be 1–32 letters, digits, underscores or hyphens.");
  let kept = [...history];
  if (settings.provider === "external" && keep !== undefined) {
    while (kept.length - 1 > keep) {
      let end = 1;
      while (end < kept.length - 1 && kept[end].role !== "user") end++;
      kept = kept.slice(end);
    }
  }
  const messages: Record<string, unknown>[] = kept.map((m) => ({ role: m.role, content: m.content,
    ...(settings.keepReasoning && m.reasoning_complete !== false && m.reasoning_content
      ? { reasoning_content: m.reasoning_content, reasoning_complete: true } : {}) }));
  if (settings.system.trim()) messages.unshift({ role: "system", content: settings.system.trim() });
  let body: Record<string, unknown> = { messages, temperature: settings.temperature, max_tokens: maxTokens };
  if (settings.provider === "local") {
    body = { ...body, thinking: settings.thinking, keep_reasoning: settings.keepReasoning,
      keep_last_messages: keep, context_tokens: context, overflow: settings.overflow,
      top_k: settings.topK, top_p: settings.topP, seed, speech_part: settings.speechPart, speech_tag: settings.speechTag };
  } else {
    let extra: Record<string, unknown>;
    try { extra = JSON.parse(settings.extra.trim() || "{}"); } catch { throw new Error("Additional API options must be valid JSON."); }
    if (!extra || typeof extra !== "object" || Array.isArray(extra)) throw new Error("Additional API options must be a JSON object.");
    const reserved = Object.keys(extra).filter((key) => ["messages", "model", "stream", "temperature", "max_tokens"].includes(key));
    if (reserved.length) throw new Error(`Use the main chat controls for: ${reserved.join(", ")}.`);
    body = { ...body, endpoint: endpointOf(settings.endpoint), api_key: apiKey.trim() || undefined, model: settings.model.trim() || undefined, extra };
  }
  const response = await fetch("/v1/chat/completions", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body), signal });
  if (!response.ok) throw new Error((await response.text()).trim() || `Chat returned HTTP ${response.status}.`);
  const data = await response.json();
  const result = data?.choices?.[0];
  const raw = result?.message;
  const text = typeof raw?.content === "string" ? raw.content : Array.isArray(raw?.content)
    ? raw.content.filter((p: any) => p?.type === "text" && typeof p.text === "string").map((p: any) => p.text).join("\n") : "";
  const parsed = splitThinking(text);
  const message: ChatMessage = { role: "assistant", content: parsed.content,
    reasoning_content: typeof raw?.reasoning_content === "string" ? raw.reasoning_content : parsed.reasoning,
    reasoning_complete: raw?.reasoning_complete ?? parsed.complete };
  if (!message.content && !message.reasoning_content) throw new Error(data?.error?.message || "The model returned no assistant text. Check the token limit.");
  return { message, speechText: settings.provider === "local" && typeof raw?.speech_text === "string" ? raw.speech_text : speechText(message, settings),
    finishReason: result?.finish_reason ?? "", usage: data?.usage };
}
