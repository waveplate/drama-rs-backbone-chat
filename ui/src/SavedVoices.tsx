import { For, Show, createSignal } from "solid-js";
import { addVoice } from "./api";
import { forgetVoice, type SavedVoice } from "./voiceStore";
import { btnGhost, btnPrimary, btnSm, btnSmIcon, errorBox, sectionLabel } from "./styles";
import { Icon } from "./ui";

export function SavedVoices(props: {
  voices: SavedVoice[];
  registered: string[];
  disabled: boolean;
  onEdit: (voice: SavedVoice) => void;
  onChanged: () => Promise<unknown>;
  onRestored: () => Promise<unknown>;
}) {
  const [working, setWorking] = createSignal("");
  const [error, setError] = createSignal("");
  const missing = () => props.voices.filter((v) => !props.registered.includes(v.name));
  const disabled = () => props.disabled || !!working();

  async function restore(voices: SavedVoice[]) {
    if (disabled()) return;
    setError("");
    const errors: string[] = [];
    try {
      for (const voice of voices) {
        setWorking(voice.name);
        try {
          await addVoice(voice.name, voice.wav, voice.transcript);
        } catch (e: any) {
          errors.push(`${voice.name}: ${e.message ?? e}`);
        }
      }
      await props.onRestored();
    } catch (e: any) {
      errors.push(e.message ?? String(e));
    } finally {
      setWorking("");
      setError(errors.join("\n"));
    }
  }

  async function forget(name: string) {
    if (disabled()) return;
    setWorking(name);
    setError("");
    try {
      await forgetVoice(name);
      await props.onChanged();
    } catch (e: any) {
      setError(e.message ?? String(e));
    } finally {
      setWorking("");
    }
  }

  return (
    <div class="mt-3 border-t border-ink-750 px-1 pt-3">
      <div class={sectionLabel}>
        <span>Saved in this browser · {props.voices.length}</span>
      </div>
      <p class="mb-2 text-xs leading-snug text-ink-500">Clips and transcripts stay here after a server restart. Use the same browser and UI address to access them.</p>
      <Show when={missing().length}>
        <button class={`${btnPrimary} ${btnSm} mb-2 w-full`} disabled={disabled()} onClick={() => restore(missing())}>
          <Icon name="refresh" size={12} /> Restore missing ({missing().length})
        </button>
      </Show>
      <For each={props.voices}>
        {(voice) => (
          <div class="mb-2 rounded-lg border border-ink-750 bg-ink-850 px-2.5 py-2">
            <div class="flex items-center gap-2">
              <span class="min-w-0 flex-1 truncate font-medium text-ink-100">{voice.name}</span>
              <span class="text-[10px] text-ink-500">{props.registered.includes(voice.name) ? "Loaded" : "Not loaded"}</span>
            </div>
            <p class="my-1 line-clamp-2 break-words text-xs text-ink-400">{voice.transcript}</p>
            <div class="flex items-center gap-1">
              <button class={`${btnGhost} ${btnSm}`} disabled={disabled()} onClick={() => restore([voice])}>{working() === voice.name ? "Working…" : "Restore"}</button>
              <button class={`${btnGhost} ${btnSm}`} disabled={disabled()} onClick={() => props.onEdit(voice)}>Edit</button>
              <div class="flex-1" />
              <button class={`${btnGhost} ${btnSmIcon}`} disabled={disabled()} title="Forget the browser copy; an already loaded voice stays on the server" aria-label={`Forget saved voice ${voice.name}`} onClick={() => forget(voice.name)}><Icon name="trash" size={12} /></button>
            </div>
          </div>
        )}
      </For>
      <Show when={!props.voices.length}>
        <p class="text-xs text-ink-500">New voices are saved here when you press Save &amp; load voice.</p>
      </Show>
      <Show when={error()}><div class={`${errorBox} mt-2 whitespace-pre-wrap break-words text-xs`} role="alert">{error()}</div></Show>
    </div>
  );
}
