import assert from "node:assert/strict";
import { after, before, test } from "node:test";
import { createServer } from "vite";

let audio, server;
const rate = 44100;
before(async () => {
  server = await createServer({ configFile: false, server: { middlewareMode: true, hmr: false, ws: false }, appType: "custom" });
  audio = await server.ssrLoadModule("/src/audio.ts");
});
after(async () => { await server?.close(); });
const segment = (seconds, amplitude = 0) => new Int16Array(Math.round(seconds * rate)).fill(amplitude);
function join(...parts) {
  const out = new Int16Array(parts.reduce((n, p) => n + p.length, 0));
  let at = 0;
  for (const part of parts) { out.set(part, at); at += part.length; }
  return out;
}
function bytes(pcm) {
  const out = new Uint8Array(pcm.length * 2), view = new DataView(out.buffer);
  pcm.forEach((value, i) => view.setInt16(i * 2, value, true));
  return out;
}

test("shortens long gaps while preserving speech and normal pauses exactly", () => {
  const voice = segment(0.2, 1000), pause = segment(0.4);
  const source = join(voice, pause, voice, segment(3), voice);
  const result = new audio.SilenceShortener().push(source, true);
  assert.deepEqual(result, join(voice, pause, voice, segment(0.3), voice));
});

test("quiet speech and breaths above the silence threshold are preserved", () => {
  const input = segment(2, 80);
  assert.deepEqual(new audio.SilenceShortener().push(input, true), input);
  const peaks = segment(2);
  for (let i = 0; i < peaks.length; i += 441) peaks[i] = 200;
  assert.deepEqual(new audio.SilenceShortener().push(peaks, true), peaks);
});

test("arbitrary chunk boundaries match complete processing, including final partial frames", () => {
  const source = join(segment(0.123, 500), segment(1.7), segment(0.237, -500), segment(0.799));
  const expected = new audio.SilenceShortener().push(source, true);
  const stream = new audio.SilenceShortener(), parts = [];
  for (let i = 0; i < source.length; i += 997) parts.push(stream.push(source.slice(i, i + 997)));
  parts.push(stream.push(new Int16Array(), true));
  assert.deepEqual(join(...parts), expected);
  const short = segment(0.799);
  assert.deepEqual(new audio.SilenceShortener().push(short, true), short);
});

test("leading, trailing and all-silent audio retain a short pause", () => {
  assert.equal(new audio.SilenceShortener().push(segment(10), true).length, rate * 0.3);
  const source = join(segment(2), segment(0.2, 1000), segment(2));
  assert.deepEqual(new audio.SilenceShortener().push(source, true), join(segment(0.3), segment(0.2, 1000), segment(0.3)));
});

test("streamed playback, waveform callbacks and saved PCM share shortened audio; disabling preserves it", async () => {
  const input = bytes(join(segment(0.2, 1000), segment(2), segment(0.2, -1000)));
  for (const enabled of [true, false]) {
    let scheduled = 0;
    const ctx = {
      currentTime: 0, destination: {},
      createBuffer: (_, n, sampleRate) => ({ duration: n / sampleRate, getChannelData: () => new Float32Array(n) }),
      createBufferSource: () => ({ connect() {}, start() { scheduled += this.buffer.duration; } }),
    };
    const chunks = [], player = new audio.StreamPlayer(ctx, (pcm) => chunks.push(pcm), 0, () => {}, 0, enabled);
    const wav = new Uint8Array(await audio.wavBlob(input).arrayBuffer());
    const response = new Response(new ReadableStream({ start(controller) {
      for (let i = 0; i < wav.length; i += 1111) controller.enqueue(wav.slice(i, i + 1111));
      controller.close();
    } }));
    const result = await player.play(response);
    const expected = enabled ? audio.shortenSilences(input) : input;
    assert.deepEqual(result, expected);
    assert.deepEqual(bytes(join(...chunks)), expected);
    assert.equal(player.samples, expected.length / 2);
    assert.ok(Math.abs(scheduled - player.samples / rate) < 0.000001);
  }
});
