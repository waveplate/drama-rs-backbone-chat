import { Show, createEffect, createSignal, onSettled } from "solid-js";
import { normalizeApiBaseUrl } from "./connection";
import { btnGhost, btnSm, input, sectionLabel } from "./styles";

export function ApiConnection(props: { value: string; online: boolean; disabled: boolean; error: string; onConnect: (value: string) => Promise<void>; inputRef: (input: HTMLInputElement) => void }) {
  const [draft, setDraft] = createSignal(props.value);
  const [working, setWorking] = createSignal(false);
  const [error, setError] = createSignal("");
  let focused = false, disposed = false, revision = 0;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const matchesActive = () => {
    try { return normalizeApiBaseUrl(draft()) === props.value; } catch { return false; }
  };
  const visibleError = () => error() || (matchesActive() ? props.error : "");
  createEffect(() => props.value, (value) => { if (!focused) setDraft(value); });
  async function connect(value = draft(), retry = false) {
    clearTimeout(timer);
    if (props.disabled || disposed) return;
    let next: string;
    try { next = normalizeApiBaseUrl(value); }
    catch (e: any) { revision++; setError(e.message ?? String(e)); setWorking(false); return; }
    if (!focused) setDraft(next);
    if (!retry && next === props.value && !props.error) { setError(""); return; }
    const current = ++revision;
    setWorking(true); setError("");
    try { await props.onConnect(next); }
    catch (e: any) { if (!disposed && current === revision) setError(props.error ? "" : e.message ?? String(e)); }
    finally { if (!disposed && current === revision) setWorking(false); }
  }
  function schedule(value: string) {
    revision++; clearTimeout(timer); setWorking(false); setError("");
    timer = setTimeout(() => { void connect(value); }, 750);
  }
  createEffect(() => props.disabled, (disabled) => { if (!disabled && !matchesActive()) schedule(draft()); });
  onSettled(() => () => { disposed = true; revision++; clearTimeout(timer); });
  return <section aria-label="Server connection">
    <div class={sectionLabel}>Server connection</div>
    <form onSubmit={(e) => { e.preventDefault(); void connect(draft(), true); }}>
      <fieldset disabled={props.disabled} class="grid gap-2">
        <label><span class="mb-1 block text-ink-300">Drama API base URL</span><input ref={props.inputRef} class={input} type="url" aria-label="Drama API base URL" value={draft()} onFocus={() => { focused = true; }} onBlur={() => { focused = false; void connect(); }} onInput={(e) => { setDraft(e.currentTarget.value); schedule(e.currentTarget.value); }} placeholder="http://127.0.0.1:8080" /></label>
        <p class="text-xs text-ink-500">Connects automatically. URL changes are saved and applied after editing; leave blank to use this page’s server.</p>
        <div class="flex flex-wrap gap-1">
          <button type="button" class={`${btnGhost} ${btnSm}`} onClick={() => { setDraft(""); void connect(""); }}>Use this server</button>
        </div>
      </fieldset>
    </form>
    <Show when={visibleError()}><p class="mt-2 break-words text-xs text-warn" role="alert">{visibleError()}</p></Show>
    <Show when={working()}><p class="mt-2 text-xs text-ink-400" role="status">Connecting…</p></Show>
    <Show when={props.online && matchesActive() && !working() && !visibleError()}><p class="mt-2 text-xs text-ok" role="status">Connected.</p></Show>
  </section>;
}
