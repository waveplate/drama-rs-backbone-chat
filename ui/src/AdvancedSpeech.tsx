import { input, sectionLabel } from "./styles";
import { Toggle } from "./ui";

export interface AdvancedSpeechSettings {
  maxFrames: string;
  firstChunk: string;
  streamChunk: string;
  bufferSeconds: string;
  keepStalled: boolean;
  shortenSilences: boolean;
}

export const DEFAULT_ADVANCED: AdvancedSpeechSettings = { maxFrames: "", firstChunk: "", streamChunk: "", bufferSeconds: "", keepStalled: true, shortenSilences: true };

export function AdvancedSpeech(props: { value: AdvancedSpeechSettings; onChange: (value: AdvancedSpeechSettings) => void }) {
  const update = <K extends keyof AdvancedSpeechSettings>(key: K, value: AdvancedSpeechSettings[K]) => props.onChange({ ...props.value, [key]: value });
  return (
    <section class="border-t border-ink-750 pt-3" aria-label="Advanced speech">
      <h3 class={sectionLabel}>Advanced speech</h3>
      <p class="mb-3 text-xs leading-snug text-ink-500">Blank numeric fields use server defaults. Applies to Script and Chat.</p>
      <label class="mb-3 block">
        <span class="mb-1 block text-ink-300">Maximum audio frames</span>
        <input class={input} type="number" min="1" step="1" value={props.value.maxFrames} placeholder="Server default (usually 2048)" onInput={(e) => update("maxFrames", e.currentTarget.value)} />
        <span class="mt-1 block text-xs text-ink-500">About 21.5 frames per second. Per sentence when splitting is enabled; otherwise for the whole text.</span>
      </label>
      <label class="mb-3 block">
        <span class="mb-1 block text-ink-300">First audio chunk (frames)</span>
        <input class={input} type="number" min="1" step="1" value={props.value.firstChunk} placeholder="Server default (usually 4)" onInput={(e) => update("firstChunk", e.currentTarget.value)} />
        <span class="mt-1 block text-xs text-ink-500">Smaller chunks produce the first audio sooner.</span>
      </label>
      <label class="mb-3 block">
        <span class="mb-1 block text-ink-300">Later audio chunks (frames)</span>
        <input class={input} type="number" min="1" step="1" value={props.value.streamChunk} placeholder="Server default (usually 16)" onInput={(e) => update("streamChunk", e.currentTarget.value)} />
      </label>
      <label class="mb-2 block">
        <span class="mb-1 block text-ink-300">Playback buffer (seconds)</span>
        <input class={input} type="number" min="0" step="0.1" value={props.value.bufferSeconds} placeholder="Automatic" onInput={(e) => update("bufferSeconds", e.currentTarget.value)} />
        <span class="mt-1 block text-xs text-ink-500">Blank adapts to generation speed. Zero starts immediately; a larger buffer helps avoid gaps.</span>
      </label>
      <Toggle label="Keep stalled attempts" hint="Play chunks immediately, including any attempt that needs a retry. Disable to hold each sentence until it finishes cleanly." checked={props.value.keepStalled} onChange={(v) => update("keepStalled", v)} />
    </section>
  );
}
