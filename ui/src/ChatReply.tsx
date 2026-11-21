import { Show, createSignal } from "solid-js";
import { speechText, type ChatMessage, type ChatSettings } from "./chat";
import { btnGhost, btnSm, textarea } from "./styles";

export function ChatReply(props: { message: ChatMessage; settings: ChatSettings; disabled: boolean; onSpeak: (text: string) => void }) {
  const [edited, setEdited] = createSignal<string | null>(null);
  const selected = () => edited() ?? speechText(props.message, props.settings);
  let answer!: HTMLParagraphElement;
  function speakSelection() {
    const selection = window.getSelection();
    if (selection && answer?.contains(selection.anchorNode) && answer.contains(selection.focusNode) && selection.toString().trim()) props.onSpeak(selection.toString().trim());
  }
  return <>
    <Show when={props.message.reasoning_content}>
      <details class="mb-2 text-xs text-ink-400">
        <summary class="cursor-pointer">Reasoning{props.message.reasoning_complete === false ? " (unfinished)" : ""}</summary>
        <p class="mt-2 whitespace-pre-wrap break-words">{props.message.reasoning_content}</p>
      </details>
    </Show>
    <p ref={answer} class="whitespace-pre-wrap break-words leading-relaxed text-ink-100">{props.message.content}</p>
    <Show when={props.message.reasoning_complete === false}>
      <p class="mt-2 text-xs text-ink-400">Thinking ended before a final answer. Increase the response token limit.</p>
    </Show>
    <details class="mt-2 text-xs text-ink-400">
      <summary class="cursor-pointer">Speech preview / edit</summary>
      <textarea class={`${textarea} mt-2`} rows={3} aria-label="Text to speak" value={selected()} onInput={(e) => setEdited(e.currentTarget.value)} />
      <button class={`${btnGhost} ${btnSm} mt-1`} onClick={() => setEdited(null)}>Reset to speech selection</button>
    </details>
    <div class="mt-2 flex flex-wrap gap-2">
      <button class={`${btnGhost} ${btnSm}`} disabled={props.disabled || !selected().trim()} onClick={() => props.onSpeak(selected())}>Speak reply</button>
      <button class={`${btnGhost} ${btnSm}`} disabled={props.disabled} onMouseDown={(e) => e.preventDefault()} onClick={speakSelection} title="Select text in this answer, then click">Speak selected text</button>
    </div>
  </>;
}
