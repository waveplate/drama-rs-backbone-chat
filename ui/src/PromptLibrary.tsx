import { For, Show, createSignal } from "solid-js";
import { DEFAULT_PROMPTS, formatSystemPrompt, loadSavedPrompts, savePrompts, type SavedPrompt } from "./promptStore";
import { btnGhost, btnSm, input, sectionLabel } from "./styles";

export function PromptLibrary(props: { value: string; disabled: boolean; onLoad: (text: string) => void }) {
  const [custom, setCustom] = createSignal(loadSavedPrompts());
  const initial = [...custom(), ...DEFAULT_PROMPTS].find((p) => p.text === props.value);
  const [selected, setSelected] = createSignal(initial?.id ?? "");
  const [error, setError] = createSignal("");
  const chosen = () => [...DEFAULT_PROMPTS, ...custom()].find((p) => p.id === selected());
  const editable = () => custom().some((p) => p.id === selected());
  function commit(next: SavedPrompt[]) {
    savePrompts(next);
    setCustom(next);
  }
  function save(update: boolean) {
    if (props.disabled || !props.value.trim()) return;
    setError("");
    try {
      const suggested = chosen()?.name ?? "";
      const name = update ? suggested : window.prompt("Name this system prompt:", editable() ? `${suggested} copy` : suggested);
      if (name === null) return;
      const title = name.trim(), text = formatSystemPrompt(props.value);
      if (!title || !text) throw new Error("Enter a name and a system prompt to save.");
      if (custom().some((p) => p.name.toLowerCase() === title.toLowerCase() && (!update || p.id !== selected()))) throw new Error("That name is already saved. Select it and use Update saved, or choose a different name.");
      const id = update ? selected() : `prompt-${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
      const saved = { id, name: title, text };
      commit(update ? custom().map((p) => p.id === id ? saved : p) : [...custom(), saved]);
      setSelected(id); props.onLoad(text);
    } catch (e: any) { setError(e.message ?? String(e)); }
  }
  return <div class="mb-3 grid gap-2 rounded-lg border border-ink-700 p-2" aria-label="Saved system prompts">
    <span class={sectionLabel}>Saved system prompts</span>
    <div class="flex gap-2">
      <select class={input} aria-label="Saved system prompt" onChange={(e) => {
        setSelected(e.currentTarget.value); setError("");
      }}>
        <option value="" selected={selected() === ""}>Choose a prompt…</option>
        <optgroup label="Character demos"><For each={DEFAULT_PROMPTS}>{(p) => <option value={p.id} selected={selected() === p.id}>{p.name}</option>}</For></optgroup>
        <optgroup label="My prompts"><For each={custom()}>{(p) => <option value={p.id} selected={selected() === p.id}>{p.name}</option>}</For></optgroup>
      </select>
      <button type="button" class={`${btnGhost} ${btnSm}`} disabled={props.disabled || !chosen()} onClick={() => { const p = chosen(); if (p) { props.onLoad(p.text); setError(""); } }}>Load</button>
    </div>
    <div class="flex flex-wrap gap-1">
      <button type="button" class={`${btnGhost} ${btnSm}`} disabled={props.disabled || !props.value.trim()} onClick={() => save(false)}>Save as new</button>
      <button type="button" class={`${btnGhost} ${btnSm}`} disabled={props.disabled || !editable() || !props.value.trim()} onClick={() => save(true)}>Update saved</button>
      <button type="button" class={`${btnGhost} ${btnSm}`} disabled={props.disabled || !editable()} onClick={() => {
        try { commit(custom().filter((p) => p.id !== selected())); setSelected(""); setError(""); }
        catch (e: any) { setError(e.message ?? String(e)); }
      }}>Delete saved</button>
    </div>
    <p class="text-xs text-ink-500">Load a character demo, or edit the prompt below and save your own. Prompts are stored in this browser.</p>
    <Show when={error()}><p class="text-xs text-warn" role="alert">{error()}</p></Show>
  </div>;
}
