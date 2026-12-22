import { For, Show, createMemo, createSignal } from "solid-js";
import { prepareSpeech, speechRegexError, type ChatSettings, type SpeechRegexRule } from "./chat";
import { btnGhost, btnSm, input, sectionLabel, textarea } from "./styles";
import { Toggle } from "./ui";

export function AdvancedChatSpeech(props: { settings: ChatSettings; disabled: boolean; previewText: string; onChange: (settings: ChatSettings) => void }) {
  const [testText, setTestText] = createSignal<string | null>(null);
  const before = () => testText() ?? props.previewText;
  const preview = createMemo(() => {
    try { return { text: prepareSpeech(before(), props.settings), error: "" }; }
    catch (e: any) { return { text: "", error: e.message ?? String(e) }; }
  });
  const update = (rule: SpeechRegexRule, patch: Partial<SpeechRegexRule>) => props.onChange({ ...props.settings,
    speechRegex: props.settings.speechRegex.map((r) => r === rule ? { ...r, ...patch } : r) });
  function move(rule: SpeechRegexRule, offset: number) {
    const rules = [...props.settings.speechRegex], index = rules.indexOf(rule), next = index + offset;
    if (index < 0 || next < 0 || next >= rules.length) return;
    [rules[index], rules[next]] = [rules[next], rules[index]];
    props.onChange({ ...props.settings, speechRegex: rules });
  }
  return <section class="border-t border-ink-750 pt-3 sm:col-span-2" aria-label="Speech processing">
    <h3 class={sectionLabel}>Speech processing</h3>
    <div class="mt-3 grid gap-3">
      <label>
        <span class={sectionLabel}>Speech prefix</span>
        <textarea class={textarea} rows={2} aria-label="Speech prefix" value={props.settings.speechPrefix} onInput={(e) => props.onChange({ ...props.settings, speechPrefix: e.currentTarget.value })} placeholder="For example: [whispers]" />
        <span class="text-xs text-ink-500">Added to each spoken chat message after regex replacements. Kept out of the conversation context.</span>
      </label>
      <div>
        <span class={sectionLabel}>Speech regex rules</span>
        <p class="mb-2 text-xs text-ink-500">Applied in order to speech text before TTS. Use a bare pattern with Flags, or /pattern/flags with its own flags. g replaces every match. Leave replacement blank to remove matches. The conversation keeps the original reply.</p>
        <div class="grid gap-2">
          <For each={props.settings.speechRegex} keyed={false}>{(rule) => <div class="rounded-lg border border-ink-700 p-2">
            <div class="mb-2 flex flex-wrap items-center gap-1">
              <div class="mr-auto"><Toggle label="Enabled" checked={rule().enabled} onChange={(enabled) => update(rule(), { enabled })} /></div>
              <button type="button" class={`${btnGhost} ${btnSm}`} disabled={props.disabled || props.settings.speechRegex.indexOf(rule()) === 0} onClick={() => move(rule(), -1)} aria-label="Move regex rule up">Up</button>
              <button type="button" class={`${btnGhost} ${btnSm}`} disabled={props.disabled || props.settings.speechRegex.at(-1) === rule()} onClick={() => move(rule(), 1)} aria-label="Move regex rule down">Down</button>
              <button type="button" class={`${btnGhost} ${btnSm}`} onClick={() => props.onChange({ ...props.settings, speechRegex: props.settings.speechRegex.filter((r) => r !== rule()) })}>Remove</button>
            </div>
            <div class="grid gap-2 sm:grid-cols-[minmax(0,1fr)_5rem]">
              <label><span class="mb-1 block text-xs text-ink-400">Pattern</span><input class={`${input} font-mono`} value={rule().pattern} onInput={(e) => update(rule(), { pattern: e.currentTarget.value })} placeholder={"\\*[^*]+\\*"} /></label>
              <label><span class="mb-1 block text-xs text-ink-400">Flags</span><input class={`${input} font-mono`} value={rule().flags} onInput={(e) => update(rule(), { flags: e.currentTarget.value })} placeholder="g" /></label>
              <label class="sm:col-span-2"><span class="mb-1 block text-xs text-ink-400">Replacement</span><input class={input} value={rule().replacement} onInput={(e) => update(rule(), { replacement: e.currentTarget.value })} placeholder="Empty = remove matches; $1 = capture group" /></label>
            </div>
            <Show when={speechRegexError(rule())}><p class="mt-2 break-words text-xs text-warn" role="alert">{speechRegexError(rule())}</p></Show>
          </div>}</For>
        </div>
        <button type="button" class={`${btnGhost} ${btnSm} mt-2`} onClick={() => props.onChange({ ...props.settings, speechRegex: [...props.settings.speechRegex, { pattern: "", replacement: "", flags: "g", enabled: true }] })}>Add regex rule</button>
      </div>
      <div class="grid gap-2 rounded-lg border border-ink-700 p-2">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <span class={sectionLabel}>Test speech rules</span>
          <button type="button" class={`${btnGhost} ${btnSm}`} disabled={props.disabled || !props.previewText.trim()} onClick={() => setTestText(null)}>Use latest reply</button>
        </div>
        <label><span class="mb-1 block text-xs text-ink-400">Before replacements</span><textarea class={textarea} rows={3} aria-label="Before replacements" value={before()} onInput={(e) => setTestText(e.currentTarget.value)} placeholder="Paste a response here to test your rules" /></label>
        <label><span class="mb-1 block text-xs text-ink-400">Text sent to speech</span><textarea class={textarea} rows={3} aria-label="Text sent to speech" readonly value={preview().text} placeholder="Replacement result appears here" /></label>
        <Show when={preview().error}><p class="text-xs text-warn" role="alert">{preview().error}</p></Show>
        <Show when={before().trim() && !preview().error && !preview().text}><p class="text-xs text-ink-400">The rules removed all speech text; nothing will be spoken.</p></Show>
        <p class="text-xs text-ink-500">Updates as you type. Applies regex rules first, then adds the speech prefix. This test does not send a message or generate audio.</p>
      </div>
    </div>
  </section>;
}
