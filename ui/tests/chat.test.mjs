import assert from "node:assert/strict";
import { after, before, beforeEach, test } from "node:test";
import { createServer } from "vite";

let chat, server, stored;
const originalStorage = globalThis.localStorage;
const originalFetch = globalThis.fetch;
before(async () => {
  server = await createServer({ configFile: false, server: { middlewareMode: true, hmr: false, ws: false }, appType: "custom" });
  chat = await server.ssrLoadModule("/src/chat.ts");
});
beforeEach(() => {
  stored = new Map();
  globalThis.localStorage = { getItem: (key) => stored.get(key) ?? null, setItem: (key, value) => stored.set(key, value) };
  globalThis.fetch = originalFetch;
});
after(async () => {
  await server?.close();
  globalThis.localStorage = originalStorage;
  globalThis.fetch = originalFetch;
});
const rule = (pattern, replacement = "", flags = "g", enabled = true) => ({ pattern, replacement, flags, enabled });

test("old saved settings gain empty speech transforms; new settings persist", () => {
  stored.set("drama.chat.v2", JSON.stringify({ initialMessage: "Existing instructions", autoSpeak: false }));
  const settings = chat.loadChatSettings();
  assert.equal(settings.initialMessage, "Existing instructions");
  assert.equal(settings.roleGuard, true);
  assert.equal(settings.speechPrefix, "");
  assert.deepEqual(settings.speechRegex, []);
  const updated = { ...settings, roleGuard: true, speechPrefix: "[whispers]", speechRegex: [rule("old", "new")] };
  chat.saveChatSettings(updated);
  assert.deepEqual(chat.loadChatSettings(), updated);
});

test("enables role labels for older settings while preserving speech rules", () => {
  const previous = { initialMessage: "Your name is Nova.", roleGuard: true, speechPrefix: "[calm]", speechRegex: [rule("Hello", "Hi")], temperature: 0.4 };
  stored.set("drama.chat.v2", JSON.stringify(previous));
  const migrated = chat.loadChatSettings();
  assert.equal(migrated.roleGuard, true);
  assert.equal(migrated.initialMessage, previous.initialMessage);
  assert.equal(migrated.speechPrefix, previous.speechPrefix);
  assert.deepEqual(migrated.speechRegex, previous.speechRegex);
  assert.equal(migrated.temperature, previous.temperature);
  chat.saveChatSettings(migrated);
  assert.equal(chat.loadChatSettings().roleGuard, true);
  chat.saveChatSettings({ ...migrated, roleGuard: true });
  assert.equal(chat.loadChatSettings().roleGuard, true);
});

test("speech rules run in order with flags and captures, then add the prefix once", () => {
  const settings = { ...chat.loadChatSettings(), speechPrefix: "[whispers]",
    speechRegex: [rule("\\*[^*]+\\*"), rule("hello (\\w+)", "Hi $1", "gi"), rule("Hi", "Welcome")] };
  assert.equal(chat.prepareSpeech("*smiles* HELLO Sam, hello Jo!", settings), "[whispers]\nWelcome Sam, Welcome Jo!");
  assert.equal(chat.prepareSpeech("hello Sam", settings), "[whispers]\nWelcome Sam");
});

test("regex literals use their own flags; bare patterns use the Flags field", () => {
  const settings = { ...chat.loadChatSettings(), speechRegex: [rule("/hello (\\w+)/gi", "Hi $1", "")] };
  assert.equal(chat.prepareSpeech("HELLO Sam, hello Jo", settings), "Hi Sam, Hi Jo");
  settings.speechRegex = [rule("/hello/i", "Hi", "g")];
  assert.equal(chat.prepareSpeech("HELLO hello", settings), "Hi hello");
  settings.speechRegex = [rule("/a\\/b/g", "path")];
  assert.equal(chat.prepareSpeech("a/b a/b", settings), "path path");
  settings.speechRegex = [rule("/api/v1", "endpoint")];
  assert.equal(chat.prepareSpeech("See /api/v1", settings), "See endpoint");
  settings.speechRegex = [rule("/hello/gg")];
  assert.throws(() => chat.prepareSpeech("hello", settings), /Speech regex 1/);
});

test("blank and disabled rules are ignored; invalid active patterns and flags report their rule", () => {
  const settings = { ...chat.loadChatSettings(), speechRegex: [rule("[", "", "g", false), rule("", "noise")] };
  assert.equal(chat.prepareSpeech("Hello", settings), "Hello");
  settings.speechRegex.push(rule("["));
  assert.throws(() => chat.prepareSpeech("Hello", settings), /Speech regex 3/);
  settings.speechRegex = [rule("hi", "", "gg")];
  assert.throws(() => chat.validateSpeechSettings(settings), /Speech regex 1/);
});

test("empty, removed or excluded speech never reads the prefix alone", () => {
  const settings = { ...chat.loadChatSettings(), speechPrefix: "Read this:", speechRegex: [rule("^.*$", "", "gs")] };
  assert.equal(chat.prepareSpeech("", settings), "");
  assert.equal(chat.prepareSpeech("Hello", settings), "");
  settings.speechPart = "none";
  assert.equal(chat.prepareSpeech(chat.speechText({ role: "assistant", content: "Hello" }, settings), settings), "");
  settings.speechRegex = [rule("[")];
  assert.equal(chat.prepareSpeech("", settings), "");
});

test("speech selection and transforms leave answer text and reasoning intact", () => {
  const settings = { ...chat.loadChatSettings(), speechPart: "quotes", speechPrefix: "[calm]", speechRegex: [rule("Hey", "Hello")] };
  const message = { role: "assistant", content: 'She says "Hey there." ```"code"```', reasoning_content: "Private reasoning" };
  const before = structuredClone(message);
  assert.equal(chat.prepareSpeech(chat.speechText(message, settings), settings), "[calm]\nHello there.");
  assert.deepEqual(message, before);
});

test("re-sending an edited turn drops all later messages and stale metadata", () => {
  const first = { role: "user", content: "First" }, reply = { role: "assistant", content: "Answer" };
  const target = { role: "user", content: "Second", reasoning_content: "stale", raw_content: "stale", finish_reason: "length" };
  const history = [first, reply, target, { role: "assistant", content: "Old answer" }, { role: "user", content: "Later" }];
  const next = chat.historyForResend(history, target, "Edited question");
  assert.deepEqual(next.slice(0, 2), [first, reply]);
  assert.equal(next.length, 3);
  assert.equal(next.at(-1).content, "Edited question");
  assert.equal(next.at(-1).reasoning_content, "");
  assert.equal(next.at(-1).raw_content, undefined);
  assert.equal(next.at(-1).finish_reason, undefined);
  assert.equal(history.length, 5);
  assert.equal(target.content, "Second");
  assert.throws(() => chat.historyForResend(history, reply), /user message/);
  assert.throws(() => chat.historyForResend(history, target, " "), /non-empty/);
});

test("re-sending an unedited turn retains its text and prior history", () => {
  const target = { role: "user", content: "Question" };
  assert.deepEqual(chat.historyForResend([target, { role: "assistant", content: "Old answer" }], target), [target]);
});

test("chat API uses clean history and server speech selection without sending speech transforms", async () => {
  const settings = { ...chat.loadChatSettings(), speechPrefix: "[whispers]", speechRegex: [rule("Hey", "Hello")] };
  let body;
  globalThis.fetch = async (_url, options) => {
    body = JSON.parse(options.body);
    return Response.json({ choices: [{ message: { content: "Visible answer", speech_text: "Hey there" }, finish_reason: "stop" }] });
  };
  const result = await chat.completeChat(settings, [{ role: "user", content: "Question" }], new AbortController().signal);
  assert.deepEqual(body.messages, [{ role: "user", content: "Question" }]);
  assert.equal(body.speechPrefix, undefined);
  assert.equal(body.speechRegex, undefined);
  assert.equal(body.role_guard, true);
  assert.equal(body.generation_prefix, "[");
  assert.match(body.initial_message, /^System prompt:\n/);
  assert.match(body.initial_message, /Only send ONE sentence/);
  assert.equal(result.message.content, "Visible answer");
  assert.equal(chat.prepareSpeech(result.speechText, settings), "[whispers]\nHello there");
  await chat.completeChat({ ...settings, roleGuard: true }, [{ role: "user", content: "Question" }], new AbortController().signal);
  assert.equal(body.role_guard, true);
  await chat.completeChat({ ...settings, thinking: true }, [{ role: "user", content: "Question" }], new AbortController().signal);
  assert.equal(body.generation_prefix, "");
});

test("speech normalizes both forms of ellipsis", () => {
  assert.equal(chat.prepareSpeech("[hesitant] Well... maybe… yes.", chat.loadChatSettings()), "[hesitant] Well. maybe. yes.");
});
