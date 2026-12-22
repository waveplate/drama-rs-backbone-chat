import { Show, createSignal } from "solid-js";
import { prepareSpeech, speechText, type ChatMessage, type ChatSettings } from "./chat";
import { btnGhost, btnSm, textarea } from "./styles";

export function ChatMessageView(props: {
  message: ChatMessage;
  settings: ChatSettings;
  disabled: boolean;
  speechDisabled: boolean;
  resendDisabled: boolean;
  onSpeak: (text: string) => void;
  onEdit: (text: string, resend: boolean) => void;
  onResend: () => void;
  onDelete: () => void;
}) {
  const [editing, setEditing] = createSignal(false);
  const [draft, setDraft] = createSignal("");
  const [speechOverride, setSpeechOverride] = createSignal<string | null>(null);
  const assistant = () => props.message.role === "assistant";
  const unseparated = () => props.message.reasoning_unseparated === true;
  const displayed = () => props.message.content || (unseparated() ? props.message.reasoning_content ?? "" : "");
  const prepared = (text: string) => {
    try { return prepareSpeech(text, props.settings); } catch { return ""; }
  };
  const selected = () => {
    const override = speechOverride();
    if (override !== null) return override;
    if (!assistant()) return prepared(props.message.content);
    // Manual speech is explicit even when automatic speech is set to "none".
    const settings: ChatSettings = props.settings.speechPart === "none" ? { ...props.settings, speechPart: "final" } : props.settings;
    const message = unseparated() ? { ...props.message, content: displayed(), reasoning_content: "" } : props.message;
    return prepared(speechText(message, settings));
  };
  let answer!: HTMLParagraphElement;

  function startEdit() {
    setDraft(displayed());
    setEditing(true);
  }
  function saveEdit(resend = false) {
    if (props.disabled || (resend && (assistant() ? props.speechDisabled : props.resendDisabled)) || !draft().trim()) return;
    const text = draft().trim();
    setEditing(false);
    setSpeechOverride(null);
    props.onEdit(text, resend);
  }
  function editKey(e: KeyboardEvent) {
    if (e.key === "Escape") {
      e.preventDefault(); e.stopPropagation(); setEditing(false);
    } else if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault(); e.stopPropagation(); saveEdit(e.ctrlKey || e.metaKey);
    }
  }
  function speakSelection() {
    const selection = window.getSelection();
    if (selection && answer?.contains(selection.anchorNode) && answer.contains(selection.focusNode) && selection.toString().trim()) props.onSpeak(prepared(selection.toString().trim()));
  }

  return <>
    <Show when={assistant() && props.message.reasoning_content && !unseparated()}>
      <details class="mb-2 text-xs text-ink-400">
        <summary class="cursor-pointer">Reasoning{props.message.reasoning_complete === false ? " (no closing marker)" : ""}</summary>
        <p class="mt-2 whitespace-pre-wrap break-words">{props.message.reasoning_content}</p>
      </details>
    </Show>
    <Show when={unseparated()}>
      <p class="mb-2 text-xs text-warn">No &lt;/think&gt; marker was generated, so reasoning and the final answer could not be separated. The response is shown below; automatic final-answer speech is skipped. Edit and save to use it as answer text.</p>
    </Show>
    <Show when={assistant() && props.message.finish_reason === "length"}>
      <p class="mb-2 text-xs text-ink-400">The maximum response-token limit was reached. This limit includes both reasoning and the answer.</p>
    </Show>
    <Show when={editing()} fallback={<p ref={answer} class="whitespace-pre-wrap break-words leading-relaxed text-ink-100">{displayed()}</p>}>
      <label class="block">
        <span class="mb-1 block text-xs text-ink-400">Edit message</span>
        <textarea ref={(element) => queueMicrotask(() => element.focus())} class={textarea} rows={5} value={draft()} onInput={(e) => setDraft(e.currentTarget.value)} onKeyDown={editKey} aria-label="Edit message" />
      </label>
      <p class="mt-1 text-xs text-ink-500">Enter saves. Shift+Enter adds a line.{!assistant() ? " Ctrl+Enter saves and generates a new reply, replacing later messages." : " Ctrl+Enter saves and generates speech."}</p>
    </Show>
    <Show when={assistant() && !editing()}>
      <details class="mt-2 text-xs text-ink-400">
        <summary class="cursor-pointer">Speech preview / edit</summary>
        <p class="mt-2">Text sent to TTS after replacements and the speech prefix. Editing this field creates a manual override.</p>
        <textarea class={`${textarea} mt-2`} rows={3} aria-label="Text to speak" value={selected()} onInput={(e) => setSpeechOverride(e.currentTarget.value)} />
        <Show when={speechOverride() !== null}>
          <div class="mt-1 flex flex-wrap items-center justify-between gap-2">
            <span>Manual override active. Reset to apply the current rules.</span>
            <button class={`${btnGhost} ${btnSm}`} disabled={props.disabled} onClick={() => setSpeechOverride(null)}>Reset to rules</button>
          </div>
        </Show>
      </details>
    </Show>
    <Show when={assistant() && props.message.raw_content !== undefined}>
      <details class="mt-2 text-xs text-ink-400">
        <summary class="cursor-pointer">Raw response{props.message.finish_reason ? ` · finish=${props.message.finish_reason}` : ""}</summary>
        <Show when={props.message.thinking_requested}><p class="mt-1">The prompt already opened &lt;think&gt;. Only generated text is shown here.</p></Show>
        <pre class="mt-2 whitespace-pre-wrap break-words font-mono">{props.message.raw_content}</pre>
      </details>
    </Show>
    <div class="mt-3 flex flex-wrap items-center justify-end gap-1">
      <Show when={editing()} fallback={<>
        <button class={`${btnGhost} ${btnSm}`} disabled={props.disabled} onClick={startEdit}>Edit</button>
        <Show when={!assistant()}><button class={`${btnGhost} ${btnSm}`} disabled={props.disabled || props.resendDisabled} onClick={props.onResend} title="Send this message again using history up to here; replaces all later messages">Re-send</button></Show>
        <button class={`${btnGhost} ${btnSm}`} disabled={props.disabled || props.speechDisabled || !selected().trim()} onClick={() => props.onSpeak(selected())}>Speak</button>
        <button class={`${btnGhost} ${btnSm}`} disabled={props.disabled || props.speechDisabled} onMouseDown={(e) => e.preventDefault()} onClick={speakSelection} title="Select text in this message, then click">Speak selected</button>
        <button class={`${btnGhost} ${btnSm}`} disabled={props.disabled} onClick={props.onDelete} aria-label={`Delete ${props.message.role} message`} title={props.disabled ? "Stop generation before editing history" : "Remove this message from the conversation and future model context"}>Delete</button>
      </>}>
        <button class={`${btnGhost} ${btnSm}`} onClick={() => setEditing(false)}>Cancel</button>
        <button class={`${btnGhost} ${btnSm}`} disabled={props.disabled || !draft().trim()} onClick={() => saveEdit()}>Save</button>
        <Show when={!assistant()}><button class={`${btnGhost} ${btnSm}`} disabled={props.disabled || props.resendDisabled || !draft().trim()} onClick={() => saveEdit(true)}>Save &amp; re-send</button></Show>
      </Show>
    </div>
  </>;
}
