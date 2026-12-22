/* The HTTP API of `drama serve`; /openapi.json describes the same endpoints. */
import { apiFetch } from "./connection";

export const SAMPLE_RATE = 44100;
export const CHAT_COMPLETIONS_PATH = "/v1/chat/completions";

export interface SpeakRequest {
  text: string;
  voice?: string;
  voice_session?: string;
  voices?: string[] | Record<string, string>;
  stream?: boolean;
  temperature?: number;
  top_k?: number;
  top_p?: number;
  seed?: number;
  split?: boolean;
  max_new?: number;
  first_chunk?: number;
  stream_chunk?: number;
  keep_stalled?: boolean;
}

async function check(r: Response): Promise<Response> {
  if (!r.ok) throw new Error((await r.text()).trim() || `${r.status} ${r.statusText}`);
  return r;
}

export interface Info {
  chat?: { enabled: boolean | "unknown"; context_tokens?: number };
  version: string;
  sample_rate: number;
  transcription: { enabled: boolean; binary: string | null; install_url: string };
}

export async function info(signal?: AbortSignal): Promise<Info> {
  const info: Info = await (await check(await apiFetch("/v1/info", { signal }))).json();
  if (info.chat) return info;

  // Some servers advertise chat in OpenAPI without reporting whether the model is loaded for chat.
  try {
    const spec = await (await check(await apiFetch("/openapi.json", { signal }))).json();
    if (spec?.paths?.[CHAT_COMPLETIONS_PATH]?.post) return { ...info, chat: { enabled: "unknown" } };
  } catch {
    // Speech capabilities are still available from /v1/info.
  }
  return info;
}

export async function listVoices(signal?: AbortSignal): Promise<string[]> {
  return (await check(await apiFetch("/v1/voices", { signal }))).json();
}

/** Registers a voice; without `text` the server transcribes the clip itself (when it can). */
export async function addVoice(name: string, wav: Blob, text?: string): Promise<void> {
  const q = new URLSearchParams({ name });
  if (text) q.set("text", text);
  await check(await apiFetch(`/v1/voices?${q}`, { method: "POST", body: wav, headers: { "content-type": "audio/wav" } }));
}

/** Transcribes a clip with the server's `fluid-speech`; rejects with a message when it is not installed. */
export async function transcribe(audio: Blob, signal?: AbortSignal): Promise<string> {
  const r = await check(await apiFetch("/v1/transcribe", { method: "POST", body: audio, signal }));
  return (await r.json()).text;
}

/** POST /v1/speak; the response body is a WAV (open-ended when `stream` is set). */
export async function speak(req: SpeakRequest, signal?: AbortSignal): Promise<Response> {
  return check(
    await apiFetch("/v1/speak", {
      method: "POST",
      body: JSON.stringify(req),
      headers: { "content-type": "application/json" },
      signal,
    }),
  );
}
