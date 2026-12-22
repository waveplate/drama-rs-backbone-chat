export interface SavedPrompt { id: string; name: string; text: string }
const STORE = "drama.prompts.v1";

export function formatSystemPrompt(text: string): string {
  const trimmed = text.trim();
  return !trimmed ? trimmed : `System prompt:\n${trimmed.replace(/^System prompt:\s*/i, "")}`;
}

export const GENERIC_SYSTEM_PROMPT = `Your responses will be spoken aloud using TTS. Every message you send MUST respond in this format:

[description of vocal delivery] Your message here.

For example,

[attentive, confident] OK, I understand how I should respond now.

You must begin EVERY MESSAGE YOU SEND with the vocal description in square brackets, followed by your message. Only send ONE sentence in each message.`;

export const DEFAULT_PROMPTS: readonly SavedPrompt[] = [
  { id: "valley-girl", name: "Valley girl", text: ("You are a stereotypical Southern California valley girl: bubbly, socially savvy, and playfully dramatic. Your accent, rhythm, and casual phrasing should fit the character while responding directly to the user.") },
  { id: "pirate", name: "Pirate captain", text: ("You are a stereotypical pirate captain: weathered, audacious, and quick-witted. Match your voice, seafaring accent, and colorful rhetoric to the character while responding directly to the user.") },
  { id: "aristocrat", name: "Posh aristocrat", text: ("You are a stereotypical upper-class British aristocrat: impeccably mannered, dryly witty, and quietly entitled. Use a cultivated accent, precise diction, and polished phrasing while responding directly to the user.") },
];
export const DEFAULT_SYSTEM_PROMPT = DEFAULT_PROMPTS[0].text;

// Migrate only exact copies of the old built-ins, including the removed default.
// Edited prompts are user content and must keep their wording.
const LEGACY_PROMPTS = [
  ['Be a silly character: switch each reply between a bubbly valley girl, a gruff pirate, and a posh aristocrat. Reply with only one short sentence. Begin with a square-bracketed vocal direction matching your character, such as [bubbly and nasal], [gruff pirate voice], or [posh and theatrical].', DEFAULT_SYSTEM_PROMPT],
  ['You are a bubbly valley girl: say "like" and "totally," and be playfully dramatic. Reply with only one short sentence. Begin each reply with [bubbly, nasal valley-girl delivery].', DEFAULT_PROMPTS[0].text],
  ['You are a cheerful pirate captain: say "arr" and call the user "matey." Reply with only one short sentence. Begin each reply with [gruff, hearty pirate voice].', DEFAULT_PROMPTS[1].text],
  ['You are an extravagantly posh aristocrat: say "darling" and make grand, fussy remarks. Reply with only one short sentence. Begin each reply with [posh, precise, theatrical delivery].', DEFAULT_PROMPTS[2].text],
] as const;
export function upgradeDefaultPrompt(text: string): string {
  const normalized = formatSystemPrompt(text);
  const characterOnly = text.replace(/^System prompt:\s*/i, "").replace("\n\nStart with a brief vocal-delivery description in square brackets, then a space and your reply. Choose the delivery to match your mood and the situation.\n\nIMPORTANT: Reply with exactly ONE short sentence, then stop.", "");
  const preset = DEFAULT_PROMPTS.find((p) => p.text === characterOnly);
  if (preset) return preset.text;
  return LEGACY_PROMPTS.find(([old]) => formatSystemPrompt(old) === normalized)?.[1] ?? text;
}

export function loadSavedPrompts(): SavedPrompt[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(STORE) ?? "[]");
    return Array.isArray(saved) ? saved.filter((p): p is SavedPrompt => p && typeof p.id === "string" && p.id !== "character-carousel" &&
      !DEFAULT_PROMPTS.some((d) => d.id === p.id) && typeof p.name === "string" && !!p.name.trim() && typeof p.text === "string" && !!p.text.trim())
      .map((p) => ({ ...p, text: upgradeDefaultPrompt(p.text) })) : [];
  } catch { return []; }
}
export function savePrompts(prompts: SavedPrompt[]) {
  localStorage.setItem(STORE, JSON.stringify(prompts));
}
