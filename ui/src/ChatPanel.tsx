import { For, Show, createEffect, createSignal, onSettled } from "solid-js";
import { completeChat, loadChatSettings, saveChatSettings, type ChatMessage, type ChatSettings, type SpeechPart } from "./chat";
import { ChatReply } from "./ChatReply";
import { btnGhost, btnLg, btnPrimary, btnSm, btnStop, dot, errorBox, input, kbd, panel, panelHead, panelTitle, sectionLabel, textarea } from "./styles";
import { Icon, Toggle } from "./ui";

export function ChatPanel(props: {
  active: boolean;
  speechBusy: boolean;
  online: boolean;
  localChat?: { enabled: boolean; context_tokens: number };
  voice: string;
  onSpeak: (text: string) => Promise<void>;
  onStop: () => void;
  onPrepareAudio: () => void;
  onBusyChange: (busy: boolean) => void;
}) {
  const [settings, setSettings] = createSignal(loadChatSettings());
  const [apiKey, setApiKey] = createSignal("");
  const [settingsOpen, setSettingsOpen] = createSignal(true);
  const [messages, setMessages] = createSignal<ChatMessage[]>([]);
  const [draft, setDraft] = createSignal("");
  const [phase, setPhase] = createSignal<"" | "thinking" | "speaking">("");
  const [error, setError] = createSignal("");
  const [retry, setRetry] = createSignal(false);
  const [usage, setUsage] = createSignal("");
  let controller: AbortController | null = null;
  let history!: HTMLDivElement;
  let composer!: HTMLTextAreaElement;

  const locked = () => !!phase() || props.speechBusy;
  const unavailable = () => settings().provider === "local" && (!props.online || !props.localChat?.enabled);
  const update = <K extends keyof ChatSettings>(key: K, value: ChatSettings[K]) => setSettings((s) => ({ ...s, [key]: value }));

  createEffect(() => settings(), saveChatSettings);
  createEffect(() => !!phase(), (busy) => {
    // Signal setters return their new value. Effects may only return a cleanup function or undefined.
    props.onBusyChange(busy);
  });
  createEffect(
    () => ({ count: messages().length, phase: phase() }),
    () => queueMicrotask(() => {
      if (history) history.scrollTop = history.scrollHeight;
    }),
  );

  function stop() {
    if (phase() === "thinking") setRetry(true);
    controller?.abort();
    if (phase() === "speaking") props.onStop();
  }

  async function readAloud(text: string) {
    if (!text.trim()) return;
    setPhase("speaking");
    await props.onSpeak(text);
  }

  async function send(again = false) {
    if (locked() || unavailable()) return;
    const content = draft().trim();
    if (!again && !content) return;
    const conversation: ChatMessage[] = again ? [...messages()] : [...messages(), { role: "user", content }];
    if (conversation.at(-1)?.role !== "user") return;
    const config = { ...settings() };
    const key = apiKey();
    const abort = new AbortController();
    if (config.autoSpeak) props.onPrepareAudio();
    controller = abort;
    setError("");
    setRetry(false);
    setPhase("thinking");
    setSettingsOpen(false);
    if (!again) {
      setMessages(conversation);
      setDraft("");
    }
    let received = false;
    try {
      const reply = await completeChat(config, key, conversation, abort.signal);
      if (abort.signal.aborted) return;
      received = true;
      setMessages([...conversation, reply.message]);
      const u = reply.usage;
      setUsage(u ? `${u.prompt_tokens} prompt + ${u.completion_tokens} response tokens${u.dropped_messages ? `; ${u.dropped_messages} old messages omitted from context` : ""}; finish=${reply.finishReason}` : `finish=${reply.finishReason}`);
      if (config.autoSpeak) await readAloud(reply.speechText);
    } catch (e: any) {
      if (e.name !== "AbortError") setError(`${received ? "Speech synthesis failed" : "Chat request failed"}: ${e.message ?? e}`);
      setRetry(!received);
    } finally {
      controller = null;
      setPhase("");
      if (props.active) composer?.focus();
    }
  }

  async function speakAgain(content: string) {
    if (locked()) return;
    props.onPrepareAudio();
    setError("");
    try {
      await readAloud(content);
    } catch (e: any) {
      if (e.name !== "AbortError") setError(`Speech synthesis failed: ${e.message ?? e}`);
    } finally {
      setPhase("");
    }
  }

  onSettled(() => {
    const key = (e: KeyboardEvent) => {
      // A chat request can still be running after switching back to the Script tab.
      if (e.key === "Escape" && phase()) {
        stop();
        return;
      }
      if (!props.active || e.defaultPrevented) return;
      // Voice dialogs own their keyboard shortcuts while open.
      if (document.querySelector('[role="dialog"]')) return;
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        send();
      }
    };
    window.addEventListener("keydown", key);
    return () => {
      window.removeEventListener("keydown", key);
      controller?.abort();
    };
  });

  return (
    <section class={`${panel} min-h-[420px] flex-[1.5]`} style={{ display: props.active ? undefined : "none" }} aria-label="Chat">
      <div class={panelHead}>
        <span class={panelTitle}>Chat</span>
        <span class="truncate text-xs text-ink-400">{props.voice || "Default voice"}</span>
        <div class="flex-1" />
        <button class={`${btnGhost} ${btnSm}`} aria-expanded={settingsOpen()} onClick={() => setSettingsOpen((s) => !s)}>Chat settings</button>
        <button class={`${btnGhost} ${btnSm}`} disabled={locked() || !messages().length} onClick={() => {
          props.onStop();
          setMessages([]);
          setError("");
          setRetry(false);
          setUsage("");
          composer?.focus();
        }}>New chat</button>
      </div>

      <Show when={settingsOpen()}>
        <div class="max-h-[360px] flex-none overflow-y-auto border-b border-ink-750 bg-ink-850/50 p-3.5">
          <fieldset class="grid gap-3 sm:grid-cols-2" disabled={locked()}>
            <label class="sm:col-span-2">
              <span class={sectionLabel}>Reply model</span>
              <select class={input} value={settings().provider} onChange={(e) => update("provider", e.currentTarget.value as ChatSettings["provider"])}>
                <option value="local">DRAMA (generate replies and speech)</option>
                <option value="external">External OpenAI-compatible API</option>
              </select>
            </label>
            <Show when={settings().provider === "external"}>
            <label class="sm:col-span-2">
              <span class={sectionLabel}>Chat API URL</span>
              <input class={input} type="url" value={settings().endpoint} onInput={(e) => update("endpoint", e.currentTarget.value)} placeholder="http://127.0.0.1:8081/v1" spellcheck={false} />
              <span class="mt-1 block text-xs text-ink-500">OpenAI-compatible API, including llama-server. Use a URL reachable from the Drama server.</span>
            </label>
            <label>
              <span class={sectionLabel}>Model (optional)</span>
              <input class={input} value={settings().model} onInput={(e) => update("model", e.currentTarget.value)} placeholder="API default / loaded model" spellcheck={false} />
            </label>
            <label>
              <span class={sectionLabel}>API key (optional)</span>
              <input class={input} type="password" value={apiKey()} onInput={(e) => setApiKey(e.currentTarget.value)} placeholder="Not saved; enter again after reload" autocomplete="off" />
            </label>
            </Show>
            <label class="sm:col-span-2">
              <span class={sectionLabel}>System prompt</span>
              <textarea class={textarea} rows={2} value={settings().system} onInput={(e) => update("system", e.currentTarget.value)} placeholder="Optional; leave empty to omit the system message" />
              <span class="mt-1 block text-xs text-ink-500">Start with this empty for DRAMA; some system prompts disrupt its text replies.</span>
            </label>
            <label>
              <span class={sectionLabel}>Chat temperature</span>
              <input class={input} type="number" min="0" max="2" step="0.1" value={settings().temperature} onInput={(e) => {
                const n = Number(e.currentTarget.value);
                if (Number.isFinite(n)) update("temperature", Math.max(0, Math.min(2, n)));
              }} />
            </label>
            <label>
              <span class={sectionLabel}>Max response tokens</span>
              <input class={input} type="number" min="1" step="1" value={settings().maxTokens} onInput={(e) => update("maxTokens", e.currentTarget.value)} placeholder={settings().provider === "local" ? "512" : "API default"} />
            </label>
            <Show when={settings().provider === "local"}>
              <div><Toggle label="Thinking" checked={settings().thinking} onChange={(v) => update("thinking", v)} hint="Allow reasoning before the final answer." /></div>
              <label><span class={sectionLabel}>Text context budget</span><input class={input} type="number" min="3" value={settings().contextTokens} onInput={(e) => update("contextTokens", e.currentTarget.value)} placeholder={`Server capacity: ${props.localChat?.context_tokens ?? "unknown"}`} /></label>
              <label><span class={sectionLabel}>When context is full</span><select class={input} value={settings().overflow} onChange={(e) => update("overflow", e.currentTarget.value as "trim" | "error")}><option value="trim">Remove oldest turns</option><option value="error">Return an error</option></select></label>
              <label><span class={sectionLabel}>Top K (0 = all)</span><input class={input} type="number" min="0" step="1" value={settings().topK} onInput={(e) => update("topK", Number(e.currentTarget.value))} /></label>
              <label><span class={sectionLabel}>Top P</span><input class={input} type="number" min="0.01" max="1" step="0.01" value={settings().topP} onInput={(e) => update("topP", Number(e.currentTarget.value))} /></label>
              <label><span class={sectionLabel}>Text seed</span><input class={input} type="number" min="0" step="1" value={settings().seed} onInput={(e) => update("seed", e.currentTarget.value)} /></label>
            </Show>
            <label><span class={sectionLabel}>Keep last X prior messages</span><input class={input} type="number" min="0" step="1" value={settings().keepLastMessages} onInput={(e) => update("keepLastMessages", e.currentTarget.value)} placeholder="All that fit; 0 = current question only" /></label>
            <div><Toggle label="Keep reasoning in context" checked={settings().keepReasoning} onChange={(v) => update("keepReasoning", v)} hint="Completed reasoning only; independent of speech selection." /></div>
            <p class="text-xs text-ink-500 sm:col-span-2">Old messages are removed in whole turns. The current message and optional system message stay. Local chat reserves space for the maximum response. Trimming context keeps the visible transcript.</p>
            <label><span class={sectionLabel}>What to speak</span><select class={input} value={settings().speechPart} onChange={(e) => update("speechPart", e.currentTarget.value as SpeechPart)}>
              <option value="final">Final answer</option><option value="quotes">Double-quoted dialogue only</option><option value="tagged">Tagged spans only</option><option value="reasoning">Reasoning only</option><option value="all">Reasoning and final answer</option><option value="none">Nothing automatically</option>
            </select></label>
            <Show when={settings().speechPart === "tagged"}><label><span class={sectionLabel}>Speech tag</span><input class={input} value={settings().speechTag} onInput={(e) => update("speechTag", e.currentTarget.value)} placeholder="say" /><span class="text-xs text-ink-500">Speaks complete &lt;say&gt;…&lt;/say&gt; spans. Request that format in your message.</span></label></Show>
            <Show when={settings().provider === "external"}><details class="sm:col-span-2">
              <summary class="cursor-pointer text-xs font-medium text-ink-300">Additional API options</summary>
              <label class="mt-2 block">
                <span class={sectionLabel}>Provider options (JSON)</span>
                <textarea class={`${textarea} font-mono text-xs`} rows={5} value={settings().extra} onInput={(e) => update("extra", e.currentTarget.value)} placeholder={'{\n  "top_p": 0.95,\n  "top_k": 20,\n  "min_p": 0.05,\n  "repeat_penalty": 1.1\n}'} spellcheck={false} />
              </label>
              <p class="mt-1 text-xs leading-snug text-ink-500">Forwarded to your chat API. Use options it supports, such as top_p, top_k, min_p, seed, stop, frequency_penalty, or repeat_penalty. Omitted options keep API defaults. Model, messages, streaming, temperature and max_tokens use the main controls.</p>
            </details></Show>
          </fieldset>
        </div>
      </Show>

      <div ref={history} class="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-3.5" role="log" aria-label="Conversation" aria-live="polite" aria-relevant="additions">
        <Show when={!messages().length}>
          <div class="m-auto max-w-md py-5 text-center text-ink-400">
            <p class="mb-1 text-sm font-medium text-ink-100">Talk with your model. Hear its replies.</p>
            <p>Choose a voice and send a message. Local chat generates text and speech with one DRAMA backbone. Spoken replies are saved in Takes.</p>
          </div>
        </Show>
        <For each={messages()}>
          {(message) => (
            <article class={`max-w-[94%] flex-none rounded-xl border px-3.5 py-3 ${message.role === "user" ? "ml-auto border-accent/25 bg-accent/10" : "mr-auto border-ink-700 bg-ink-850"}`}>
              <div class="mb-1.5 flex items-center gap-4">
                <span class="text-[11px] font-semibold uppercase tracking-wider text-ink-400">{message.role === "user" ? "You" : "Assistant"}</span>
              </div>
              <Show when={message.role === "assistant"} fallback={<p class="whitespace-pre-wrap break-words leading-relaxed text-ink-100">{message.content}</p>}>
                <ChatReply message={message} settings={settings()} disabled={locked() || !props.online} onSpeak={speakAgain} />
              </Show>
            </article>
          )}
        </For>
        <Show when={phase()}>
          <p class="flex flex-none items-center gap-2 text-xs text-ink-400" role="status">
            <span class={`${dot} animate-pulse bg-accent`} /> {phase() === "thinking" ? "Generating reply…" : "Generating speech…"}
          </p>
        </Show>
      </div>

      <Show when={unavailable()}><p class="mx-3.5 mb-2 text-xs text-ink-400">Start drama serve with --chat to enable replies using the loaded DRAMA model (CUDA). Select an external API to use another model.</p></Show>
      <Show when={usage()}><p class="mx-3.5 mb-2 text-[11px] text-ink-500">{usage()}</p></Show>

      <Show when={error()}>
        <div class={`${errorBox} mx-3.5 mb-2`} role="alert">
          <span class="min-w-0 flex-1 whitespace-pre-wrap break-words">{error()}</span>
          <button class="cursor-pointer self-start text-ink-400 hover:text-ink-100" onClick={() => setError("")} aria-label="Dismiss chat error"><Icon name="x" size={13} /></button>
        </div>
      </Show>

      <div class="flex-none border-t border-ink-750 p-3.5">
        <textarea ref={composer} class={`${textarea} max-h-40 min-h-20`} rows={2} value={draft()} onInput={(e) => setDraft(e.currentTarget.value)} placeholder="Write a message… (Ctrl+Enter to send)" aria-label="Chat message" />
        <div class="mt-2 flex flex-wrap items-center gap-2">
          <div class="mr-auto">
            <Toggle label="Speak replies" checked={settings().autoSpeak} onChange={(v) => update("autoSpeak", v)} />
          </div>
          <span class="hidden text-xs text-ink-500 xl:inline"><span class={kbd}>Ctrl</span> <span class={kbd}>↵</span> send</span>
          <Show when={retry()}>
            <button class={`${btnGhost} ${btnSm}`} onClick={() => send(true)} disabled={locked() || unavailable()}>Retry reply</button>
          </Show>
          <Show when={phase()} fallback={
            <button class={`${btnPrimary} ${btnLg}`} onClick={() => send()} disabled={locked() || unavailable() || !draft().trim() || (settings().autoSpeak && !props.online)}>Send</button>
          }>
            <button class={`${btnStop} ${btnLg}`} onClick={stop}><Icon name="stop" size={13} /> Stop</button>
          </Show>
        </div>
        <p class="mt-1 text-[11px] text-ink-500">Speech uses the selected voice and Inspector settings. Chat history lasts until you reload or start a new chat.</p>
      </div>
    </section>
  );
}
