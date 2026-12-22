import { For, Show, createEffect, createSignal, onSettled } from "solid-js";
import type { Info } from "./api";
import { completeChat, editedMessage, historyForResend, loadChatSettings, prepareSpeech, saveChatSettings, speechText, validateSpeechSettings, type ChatMessage, type ChatSettings, type SpeechPart } from "./chat";
import { ChatMessageView } from "./ChatMessageView";
import { AdvancedChatSpeech } from "./AdvancedChatSpeech";
import { PromptLibrary } from "./PromptLibrary";
import { formatSystemPrompt } from "./promptStore";
import { btnGhost, btnLg, btnPrimary, btnSm, btnStop, dot, errorBox, input, kbd, panel, panelHead, panelTitle, sectionLabel, textarea } from "./styles";
import { Icon, Toggle } from "./ui";

export function ChatPanel(props: {
  active: boolean;
  speechBusy: boolean;
  online: boolean;
  localChat?: Info["chat"];
  voice: string;
  onSpeak: (text: string) => Promise<void>;
  onStop: () => void;
  onPrepareAudio: () => void;
  onBusyChange: (busy: boolean) => void;
}) {
  const [settings, setSettings] = createSignal(loadChatSettings());
  const [messages, setMessages] = createSignal<ChatMessage[]>([]);
  const [draft, setDraft] = createSignal("");
  const [phase, setPhase] = createSignal<"" | "thinking" | "speaking">("");
  const [error, setError] = createSignal("");
  const [retry, setRetry] = createSignal(false);
  const [usage, setUsage] = createSignal("");
  const [deleted, setDeleted] = createSignal<{ message: ChatMessage; index: number } | null>(null);
  let controller: AbortController | null = null;
  let history!: HTMLDivElement;
  let composer!: HTMLTextAreaElement;
  let settingsDialog!: HTMLDialogElement;
  let previousLast: ChatMessage | undefined;

  const locked = () => !!phase() || props.speechBusy;
  const unavailableReason = () => !props.online ? "Cannot reach the Drama server. Check Connection settings."
    : !props.localChat ? "Checking chat availability…" : props.localChat.enabled === false
    ? "Chat is disabled on this server. Restart drama serve with --chat to enable replies." : "";
  const unavailable = () => !!unavailableReason();
  const latestSpeech = () => {
    const message = messages().filter((m) => m.role === "assistant").at(-1);
    const config = settings().speechPart === "none" ? { ...settings(), speechPart: "final" as const } : settings();
    return message ? speechText(message, config) : "";
  };
  const update = <K extends keyof ChatSettings>(key: K, value: ChatSettings[K]) => setSettings((s) => ({ ...s, [key]: value }));

  createEffect(() => settings(), saveChatSettings);
  createEffect(() => !!phase(), (busy) => {
    // Signal setters return their new value. Effects may only return a cleanup function or undefined.
    props.onBusyChange(busy);
  });
  createEffect(
    () => ({ last: messages().at(-1), phase: phase() }),
    ({ last, phase }) => {
      const follow = !!phase || (!!last && last !== previousLast);
      previousLast = last;
      if (follow) queueMicrotask(() => {
        if (history) history.scrollTop = history.scrollHeight;
      });
    },
  );

  function stop() {
    if (phase() === "thinking") setRetry(true);
    controller?.abort();
    if (phase() === "speaking") props.onStop();
  }

  function editHistory(next: ChatMessage[]) {
    props.onStop();
    setMessages(next);
    setError("");
    setUsage("");
    setRetry(next.at(-1)?.role === "user");
  }

  function deleteMessage(message: ChatMessage) {
    if (locked()) return;
    const current = messages();
    const index = current.indexOf(message);
    if (index < 0) return;
    setDeleted({ message, index });
    editHistory(current.filter((m) => m !== message));
  }

  function undoDelete() {
    const last = deleted();
    if (locked() || !last) return;
    const next = [...messages()];
    next.splice(Math.min(last.index, next.length), 0, last.message);
    editHistory(next);
    setDeleted(null);
  }

  function updateMessage(message: ChatMessage, content: string, resend: boolean) {
    if (locked() || !content.trim()) return;
    if (resend && message.role === "user") return resendMessage(message, content);
    const updated = editedMessage(message, content);
    editHistory(messages().map((m) => m === message ? updated : m));
    if (resend) {
      try { void speakAgain(prepareSpeech(speechText(updated, settings()), settings())); }
      catch (e: any) { setError(e.message ?? String(e)); }
    }
  }

  function resendMessage(message: ChatMessage, content = message.content) {
    if (locked() || unavailable()) return;
    void generateReply(historyForResend(messages(), message, content));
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
    await generateReply(conversation, !again);
  }

  async function generateReply(conversation: ChatMessage[], clearDraft = false) {
    if (conversation.at(-1)?.role !== "user") return;
    const config = { ...settings() };
    if (config.autoSpeak && config.speechPart !== "none") {
      try { validateSpeechSettings(config); }
      catch (e: any) { setError(e.message ?? String(e)); return; }
    }
    const abort = new AbortController();
    if (config.autoSpeak) props.onPrepareAudio();
    controller = abort;
    setError("");
    setRetry(false);
    setUsage("");
    setDeleted(null);
    setPhase("thinking");
    setMessages(conversation);
    if (clearDraft) setDraft("");
    let received = false;
    try {
      const reply = await completeChat(config, conversation, abort.signal, props.localChat);
      if (abort.signal.aborted) return;
      received = true;
      setMessages([...conversation, reply.message]);
      const u = reply.usage;
      setUsage(u ? `${u.prompt_tokens} prompt + ${u.completion_tokens} response tokens${u.dropped_messages ? `; ${u.dropped_messages} old messages omitted from context` : ""}; finish=${reply.finishReason}` : `finish=${reply.finishReason}`);
      if (config.autoSpeak) await readAloud(prepareSpeech(reply.speechText, config));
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
      if (settingsDialog.open || document.querySelector('[role="dialog"]')) return;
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
        <Show when={deleted()}><button class={`${btnGhost} ${btnSm}`} disabled={locked()} onClick={undoDelete}>Undo delete</button></Show>
        <button class={`${btnGhost} ${btnSm}`} aria-haspopup="dialog" onClick={() => settingsDialog.showModal()}>Chat settings</button>
        <button class={`${btnGhost} ${btnSm}`} disabled={locked() || !messages().length} onClick={() => {
          props.onStop();
          setMessages([]);
          setDeleted(null);
          setError("");
          setRetry(false);
          setUsage("");
          composer?.focus();
        }}>New chat</button>
      </div>

      <dialog ref={settingsDialog} aria-labelledby="chat-settings-title"
        class="fixed inset-0 m-auto max-h-[90dvh] w-[calc(100%-1.5rem)] max-w-4xl overflow-y-auto rounded-xl border border-ink-700 bg-ink-850 p-0 text-ink-100 shadow-xl backdrop:bg-black/60"
        onClick={(e) => { if (e.target === e.currentTarget) settingsDialog.close(); }}
        onKeyDown={(e) => { if (e.key === "Escape") e.stopPropagation(); }}>
        <div class={`${panelHead} sticky top-0 z-10 bg-ink-850`}>
          <h2 id="chat-settings-title" class={panelTitle}>Chat settings</h2>
          <div class="flex-1" />
          <button autofocus class={`${btnGhost} ${btnSm}`} onClick={() => settingsDialog.close()}>Done</button>
        </div>
        <div class="p-5 sm:p-7">
          <fieldset class="grid gap-3 sm:grid-cols-2" disabled={locked()}>
            <div class="sm:col-span-2">
              <label class="mb-5 block"><span class={sectionLabel}>Instructions for all voices</span><textarea class={textarea} rows={8} aria-label="Instructions for all voices" value={settings().genericInstructions} onInput={(e) => update("genericInstructions", e.currentTarget.value)} /></label>
              <PromptLibrary value={settings().initialMessage} disabled={locked()} onLoad={(text) => update("initialMessage", text)} />
              <label class="block">
                <span class={sectionLabel}>Voice / character instructions</span>
                <textarea class={textarea} rows={5} aria-label="Voice instructions" value={settings().initialMessage} onInput={(e) => update("initialMessage", e.currentTarget.value)} placeholder="Personality, accent, and style for this voice" />
              </label>
              <p class="mt-1 text-xs text-ink-500">Both parts are combined under one System prompt: heading.</p>
              <Toggle label="Add role labels" checked={settings().roleGuard} onChange={(v) => update("roleGuard", v)} hint="Labels user and assistant turns. Enabled by default." />
              <label class="mt-4 block"><span class={sectionLabel}>Generation prefix</span><input class={input} aria-label="Generation prefix" value={settings().generationPrefix} onInput={(e) => update("generationPrefix", e.currentTarget.value)} /><span class="text-xs text-ink-500">Starts the model's answer in context. Use [ for vocal descriptions, or leave blank. Paused while Thinking is enabled.</span></label>
            </div>
            <label>
              <span class={sectionLabel}>Chat temperature</span>
              <input class={input} type="number" min="0" max="2" step="0.1" value={settings().temperature} onInput={(e) => {
                const n = Number(e.currentTarget.value);
                if (Number.isFinite(n)) update("temperature", Math.max(0, Math.min(2, n)));
              }} />
            </label>
            <label>
              <span class={sectionLabel}>Max response tokens</span>
              <input class={input} type="number" min="1" step="1" value={settings().maxTokens} onInput={(e) => update("maxTokens", e.currentTarget.value)} placeholder="512" />
            </label>
              <div><Toggle label="Thinking" checked={settings().thinking} onChange={(v) => update("thinking", v)} hint="Allow reasoning before the final answer." /></div>
              <label><span class={sectionLabel}>Text context budget</span><input class={input} type="number" min="3" value={settings().contextTokens} onInput={(e) => update("contextTokens", e.currentTarget.value)} placeholder={`Server capacity: ${props.localChat?.context_tokens ?? "unknown"}`} /></label>
              <label><span class={sectionLabel}>When context is full</span><select class={input} value={settings().overflow} onChange={(e) => update("overflow", e.currentTarget.value as "trim" | "error")}><option value="trim">Remove oldest turns</option><option value="error">Return an error</option></select></label>
              <label><span class={sectionLabel}>Top K (0 = all)</span><input class={input} type="number" min="0" step="1" value={settings().topK} onInput={(e) => update("topK", Number(e.currentTarget.value))} /></label>
              <label><span class={sectionLabel}>Top P</span><input class={input} type="number" min="0.01" max="1" step="0.01" value={settings().topP} onInput={(e) => update("topP", Number(e.currentTarget.value))} /></label>
              <label><span class={sectionLabel}>Text seed</span><input class={input} type="number" min="0" step="1" value={settings().seed} onInput={(e) => update("seed", e.currentTarget.value)} /></label>
            <label><span class={sectionLabel}>Keep last X prior messages</span><input class={input} type="number" min="0" step="1" value={settings().keepLastMessages} onInput={(e) => update("keepLastMessages", e.currentTarget.value)} placeholder="All that fit; 0 = current question only" /></label>
            <div><Toggle label="Keep reasoning in context" checked={settings().keepReasoning} onChange={(v) => update("keepReasoning", v)} hint="Completed reasoning only; independent of speech selection." /></div>
            <p class="text-xs text-ink-500 sm:col-span-2">Old messages are removed in whole turns. The current and initial messages stay. Chat reserves space for the maximum response. Trimming context keeps the visible transcript.</p>
            <label><span class={sectionLabel}>What to speak</span><select class={input} value={settings().speechPart} onChange={(e) => update("speechPart", e.currentTarget.value as SpeechPart)}>
              <option value="final">Final answer</option><option value="quotes">Double-quoted dialogue only</option><option value="tagged">Tagged spans only</option><option value="reasoning">Reasoning only</option><option value="all">Reasoning and final answer</option><option value="none">Nothing automatically</option>
            </select></label>
            <Show when={settings().speechPart === "tagged"}><label><span class={sectionLabel}>Speech tag</span><input class={input} value={settings().speechTag} onInput={(e) => update("speechTag", e.currentTarget.value)} placeholder="say" /><span class="text-xs text-ink-500">Speaks complete &lt;say&gt;…&lt;/say&gt; spans. Request that format in your message.</span></label></Show>
            <AdvancedChatSpeech settings={settings()} disabled={locked()} previewText={latestSpeech()} onChange={setSettings} />
          </fieldset>
        </div>
      </dialog>

      <div ref={history} class="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto p-3.5" role="log" aria-label="Conversation" aria-live="polite" aria-relevant="additions">
        <Show when={!messages().length && !settings().initialMessage.trim()}>
          <div class="m-auto max-w-md py-5 text-center text-ink-400">
            <p class="mb-1 text-sm font-medium text-ink-100">Talk with your model. Hear its replies.</p>
            <p>Choose a voice and send a message. Local chat generates text and speech with one DRAMA backbone. Spoken replies are saved in Takes.</p>
          </div>
        </Show>
        <Show when={settings().initialMessage.trim()}>
          <details class="mr-auto max-w-[94%] flex-none rounded-xl border border-ink-700 bg-ink-850 px-3.5 py-3" aria-label="Pinned system prompt">
            <summary class="cursor-pointer text-xs text-ink-400">System prompt · pinned</summary>
            <p class="mt-3 whitespace-pre-wrap break-words leading-relaxed text-ink-100">{formatSystemPrompt([settings().genericInstructions, settings().initialMessage.replace(/^System prompt:\s*/i, "")].filter(Boolean).join("\n\n"))}</p>
          </details>
        </Show>
        <For each={messages()}>
          {(message) => (
            <article class={`max-w-[94%] flex-none rounded-xl border px-3.5 py-3 ${message.role === "user" ? "ml-auto border-accent/25 bg-accent/10" : "mr-auto border-ink-700 bg-ink-850"}`}>
              <div class="mb-1.5 flex items-center gap-4">
                <span class="text-[11px] font-semibold uppercase tracking-wider text-ink-400">{message.role === "user" ? "You" : "Assistant"}</span>
              </div>
              <ChatMessageView message={message} settings={settings()} disabled={locked()} speechDisabled={!props.online}
                resendDisabled={unavailable()} onResend={() => resendMessage(message)}
                onSpeak={speakAgain} onEdit={(text, resend) => updateMessage(message, text, resend)} onDelete={() => deleteMessage(message)} />
            </article>
          )}
        </For>
        <Show when={phase()}>
          <p class="flex flex-none items-center gap-2 text-xs text-ink-400" role="status">
            <span class={`${dot} animate-pulse bg-accent`} /> {phase() === "thinking" ? "Generating reply…" : "Generating speech…"}
          </p>
        </Show>
      </div>

      <Show when={unavailable()}><p class="mx-3.5 mb-2 rounded-lg border border-warn/30 bg-warn/10 p-2 text-xs text-warn" role="status">{unavailableReason()}</p></Show>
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
        <p class="mt-1 text-[11px] text-ink-500">Delete removes a message from the conversation and future context. Speech uses the selected voice and Inspector settings. Chat history lasts until you reload or start a new chat.</p>
      </div>
    </section>
  );
}
