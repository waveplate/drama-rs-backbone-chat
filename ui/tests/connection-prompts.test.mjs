import assert from "node:assert/strict";
import { after, before, beforeEach, test } from "node:test";
import { createServer } from "vite";

let server, connection, api, chat, prompts, stored;
const originalStorage = globalThis.localStorage, originalFetch = globalThis.fetch;
before(async () => {
  server = await createServer({ configFile: false, server: { middlewareMode: true, hmr: false, ws: false }, appType: "custom" });
  connection = await server.ssrLoadModule("/src/connection.ts");
  api = await server.ssrLoadModule("/src/api.ts");
  chat = await server.ssrLoadModule("/src/chat.ts");
  prompts = await server.ssrLoadModule("/src/promptStore.ts");
});
beforeEach(() => {
  stored = new Map();
  globalThis.localStorage = { getItem: (key) => stored.get(key) ?? null, setItem: (key, value) => stored.set(key, value) };
  globalThis.fetch = originalFetch;
  connection.setApiBaseUrl("");
});
after(async () => { await server?.close(); globalThis.localStorage = originalStorage; globalThis.fetch = originalFetch; });

test("API base supports same-origin, separate ports, proxy prefixes and optional /v1", () => {
  assert.equal(connection.apiUrl("/health"), "/health");
  assert.equal(connection.setApiBaseUrl(" http://localhost:9000/v1/ "), "http://localhost:9000");
  assert.equal(connection.apiUrl("/v1/speak"), "http://localhost:9000/v1/speak");
  assert.equal(connection.setApiBaseUrl("https://example.test/drama/"), "https://example.test/drama");
  assert.equal(connection.apiUrl("/health"), "https://example.test/drama/health");
  for (const invalid of ["localhost:9000", "javascript:alert(1)", "https://a:b@example.test", "https://example.test?key=1", "https://example.test/#fragment"]) {
    assert.throws(() => connection.setApiBaseUrl(invalid));
  }
  assert.equal(connection.getApiBaseUrl(), "https://example.test/drama");
  assert.equal(stored.get("drama.api-base.v1"), "https://example.test/drama");
  connection.setApiBaseUrl("");
  assert.equal(connection.apiUrl("/docs"), "/docs");
});

test("all API operations use the configured server, preserving bodies and abort signals", async () => {
  connection.setApiBaseUrl("http://localhost:9000/proxy");
  const calls = [], signal = new AbortController().signal, wav = new Blob(["wav"]);
  globalThis.fetch = async (url, init) => {
    calls.push({ url, init });
    if (url.endsWith("/info")) return Response.json({ chat: { enabled: true } });
    if (url.endsWith("/voices") && !init?.method) return Response.json(["alice"]);
    if (url.endsWith("/transcribe")) return Response.json({ text: "Hello" });
    if (url.endsWith("/completions")) return Response.json({ choices: [{ message: { content: "Hello" } }] });
    return new Response("ok");
  };
  await api.info(signal); await api.listVoices(signal);
  await api.addVoice("a & b", wav, "Hello there.");
  assert.equal(await api.transcribe(wav, signal), "Hello");
  await api.speak({ text: "Hello", stream: true }, signal);
  await chat.completeChat(chat.loadChatSettings(), [{ role: "user", content: "Hi" }], signal);
  assert.deepEqual(calls.map((c) => new URL(c.url).pathname), ["/proxy/v1/info", "/proxy/v1/voices", "/proxy/v1/voices", "/proxy/v1/transcribe", "/proxy/v1/speak", "/proxy/v1/chat/completions"]);
  assert.equal(new URL(calls[2].url).searchParams.get("name"), "a & b");
  assert.equal(calls[2].init.body, wav);
  assert.equal(calls[4].init.signal, signal);
  assert.equal(JSON.parse(calls[4].init.body).stream, true);
  assert.equal(JSON.parse(calls[5].init.body).initial_message.startsWith("System prompt:"), true);
});

test("capability discovery respects an explicitly disabled chat backend", async () => {
  let calls = 0;
  globalThis.fetch = async () => { calls++; return Response.json({ chat: { enabled: false } }); };
  assert.equal((await api.info()).chat.enabled, false);
  assert.equal(calls, 1);
  connection.setApiBaseUrl("http://localhost:9000");
  globalThis.fetch = async (url) => url.endsWith("/info") ? Response.json({ version: "older" })
    : Response.json({ paths: { "/v1/chat/completions": { post: {} } } });
  assert.equal((await api.info()).chat.enabled, "unknown");
});

test("generic instructions contain delivery rules independently of character defaults; blank and custom prompts migrate safely", () => {
  assert.deepEqual(prompts.DEFAULT_PROMPTS.map((p) => p.id), ["valley-girl", "pirate", "aristocrat"]);
  for (const preset of prompts.DEFAULT_PROMPTS) {
    const character = preset.name.toLowerCase();
    assert.match(preset.text, /responding directly to the user/);
    assert.ok(preset.text.includes(`include "${character}" at the beginning`));
    assert.ok(preset.text.split("\n").at(-1).startsWith(`[${character}, `));
  }
  assert.equal(prompts.DEFAULT_PROMPTS.find((p) => p.id === "pirate").text.split("\n").at(-1),
    "[pirate captain, gregarious male, friendly] Ahoy matey! It's nice t' natter t' ye!");
  assert.equal(chat.loadChatSettings().genericInstructions, `Your responses will be spoken aloud using TTS. Every message you send MUST respond in this format:

[description of vocal delivery] Your message here.

For example,

[attentive, confident] OK, I understand how I should respond now.`);
  assert.equal(chat.loadChatSettings().initialMessage, prompts.DEFAULT_SYSTEM_PROMPT);
  stored.set("drama.chat.v3", JSON.stringify({ initialMessage: "", roleGuard: true }));
  assert.equal(chat.loadChatSettings().initialMessage, prompts.DEFAULT_SYSTEM_PROMPT);
  assert.equal(chat.loadChatSettings().roleGuard, true);
  stored.set("drama.chat.v3", JSON.stringify({ initialMessage: "My custom instructions" }));
  assert.equal(chat.loadChatSettings().initialMessage, "My custom instructions");
  chat.saveChatSettings({ ...chat.loadChatSettings(), initialMessage: "" });
  assert.equal(chat.loadChatSettings().initialMessage, "");
});

test("replaces untouched old presets in active settings and saved copies, preserving custom edits", () => {
  const oldPirate = 'SYSTEM PROMPT:\nYou are a cheerful pirate captain: say "arr" and call the user "matey." Reply with only one short sentence. Begin each reply with [gruff, hearty pirate voice].';
  const pirate = prompts.DEFAULT_PROMPTS.find((p) => p.id === "pirate").text;
  stored.set("drama.chat.v4", JSON.stringify({ initialMessage: oldPirate, maxTokens: "123" }));
  assert.equal(chat.loadChatSettings().initialMessage, pirate);
  assert.equal(chat.loadChatSettings().maxTokens, "123");
  prompts.savePrompts([{ id: "custom", name: "My pirate", text: oldPirate }, { id: "edited", name: "Edited", text: oldPirate + " My own extra rule." }]);
  assert.equal(prompts.loadSavedPrompts()[0].text, pirate);
  assert.equal(prompts.loadSavedPrompts()[1].text, oldPirate + " My own extra rule.");
  const removed = 'SYSTEM PROMPT:\nBe a silly character: switch each reply between a bubbly valley girl, a gruff pirate, and a posh aristocrat. Reply with only one short sentence. Begin with a square-bracketed vocal direction matching your character, such as [bubbly and nasal], [gruff pirate voice], or [posh and theatrical].';
  assert.equal(prompts.upgradeDefaultPrompt(removed), prompts.DEFAULT_SYSTEM_PROMPT);
});

test("saved prompts survive reload and heading formatting is idempotent", () => {
  const custom = [{ id: "custom-one", name: "Robot", text: prompts.formatSystemPrompt("You are a cheerful robot.") }];
  prompts.savePrompts(custom);
  assert.deepEqual(prompts.loadSavedPrompts(), custom);
  assert.equal(prompts.formatSystemPrompt(custom[0].text), custom[0].text);
  assert.equal(prompts.formatSystemPrompt("system prompt: Be brief."), "System prompt:\nBe brief.");
  assert.equal(prompts.formatSystemPrompt("  "), "");
  prompts.savePrompts([]);
  assert.deepEqual(prompts.loadSavedPrompts(), []);
});
