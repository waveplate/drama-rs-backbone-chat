//! Chat with the shared backbone, or forward requests to an external compatible API.

use std::io::Read;
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use ntex::http::StatusCode;
use ntex::util::Bytes;
use ntex::web::HttpResponse;
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;

use super::{error, Job};
use std::sync::{mpsc as std_mpsc, Arc, atomic::{AtomicBool, Ordering}};

#[derive(Deserialize, Serialize)]
struct Message {
    role: String,
    content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
}

#[derive(Deserialize)]
struct Request {
    endpoint: String,
    api_key: Option<String>,
    model: Option<String>,
    messages: Vec<Message>,
    temperature: f32,
    max_tokens: Option<u32>,
    extra: Option<serde_json::Map<String, serde_json::Value>>,
}

const MAX_RESPONSE: u64 = 8 << 20;

fn read_response(response: ureq::Response) -> Result<Vec<u8>> {
    let mut body = Vec::new();
    response.into_reader().take(MAX_RESPONSE + 1).read_to_end(&mut body)?;
    if body.len() as u64 > MAX_RESPONSE {
        bail!("chat API response exceeds 8 MiB");
    }
    Ok(body)
}

fn complete_blocking(req: Request) -> Result<Vec<u8>> {
    let mut payload = serde_json::json!({
        "messages": req.messages,
        "stream": false,
        "temperature": req.temperature,
    });
    if let Some(model) = req.model.filter(|m| !m.trim().is_empty()) {
        payload["model"] = model.into();
    }
    if let Some(max_tokens) = req.max_tokens {
        payload["max_tokens"] = max_tokens.into();
    }
    if let Some(extra) = req.extra {
        payload.as_object_mut().unwrap().extend(extra);
    }
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(10))
        .timeout(Duration::from_secs(600))
        .redirects(0)
        .build();
    let mut request = agent.post(&req.endpoint).set("content-type", "application/json").set("accept", "application/json");
    if let Some(key) = req.api_key.filter(|k| !k.trim().is_empty()) {
        request = request.set("authorization", &format!("Bearer {}", key.trim()));
    }
    match request.send_string(&serde_json::to_string(&payload)?) {
        Ok(response) if (200..300).contains(&response.status()) => read_response(response),
        Ok(response) | Err(ureq::Error::Status(_, response)) => {
            let status = response.status();
            let body = read_response(response)?;
            let body = String::from_utf8_lossy(&body);
            bail!("chat API returned HTTP {status}: {}", body.chars().take(2000).collect::<String>().trim());
        }
        Err(ureq::Error::Transport(_)) => bail!("could not reach chat API; check the URL and that the API is reachable from the Drama server"),
    }
}

async fn remote_complete(body: Bytes) -> HttpResponse {
    let req: Request = match serde_json::from_slice(&body) {
        Ok(req) => req,
        Err(e) => return error(StatusCode::BAD_REQUEST, format!("bad chat request: {e}")),
    };
    if !(req.endpoint.starts_with("http://") || req.endpoint.starts_with("https://")) {
        return error(StatusCode::BAD_REQUEST, "chat API URL must start with http:// or https://");
    }
    if req.extra.as_ref().is_some_and(|extra| ["messages", "model", "stream", "temperature", "max_tokens"].iter().any(|key| extra.contains_key(*key))) {
        return error(StatusCode::BAD_REQUEST, "extra options cannot override messages, model, stream, temperature or max_tokens; use the main fields");
    }
    if req.messages.is_empty()
        || req.messages.iter().any(|m| !matches!(m.role.as_str(), "system" | "user" | "assistant")
            || (m.content.trim().is_empty() && !(m.role == "assistant" && m.reasoning_content.as_ref().is_some_and(|r| !r.trim().is_empty()))))
        || !req.temperature.is_finite()
        || !(0.0..=2.0).contains(&req.temperature)
        || req.max_tokens == Some(0)
    {
        return error(StatusCode::BAD_REQUEST, "chat needs nonempty messages, a temperature in 0..2, and a positive token limit");
    }
    // ureq is blocking; keep network waits off the HTTP event loop and the speech engine thread.
    let (tx, rx) = oneshot::channel();
    std::thread::spawn(move || {
        let _ = tx.send(complete_blocking(req));
    });
    match rx.await.unwrap_or_else(|_| Err(anyhow!("chat request thread stopped"))) {
        Ok(body) => HttpResponse::Ok().content_type("application/json").header("cache-control", "no-store").body(body),
        Err(e) => error(StatusCode::BAD_GATEWAY, format!("{e:#}")),
    }
}

#[derive(Deserialize)]
struct NativeRequest {
    messages: Vec<crate::chat::Message>,
    #[serde(flatten)]
    options: crate::chat::Options,
    #[serde(default)]
    stream: bool,
}

struct CancelOnDrop(Arc<AtomicBool>);
impl Drop for CancelOnDrop { fn drop(&mut self) { self.0.store(true, Ordering::Relaxed); } }

pub(super) async fn complete(jobs: std_mpsc::Sender<Job>, body: Bytes) -> HttpResponse {
    let value: serde_json::Value = match serde_json::from_slice(&body) {
        Ok(v) => v, Err(e) => return error(StatusCode::BAD_REQUEST, format!("bad chat request: {e}")),
    };
    if value.get("endpoint").and_then(|e| e.as_str()).is_some_and(|e| !e.is_empty()) {
        return remote_complete(body).await;
    }
    let req: NativeRequest = match serde_json::from_value(value) {
        Ok(v) => v, Err(e) => return error(StatusCode::BAD_REQUEST, format!("bad local chat request: {e}")),
    };
    if req.stream { return error(StatusCode::BAD_REQUEST, "local chat returns a complete JSON response; use stream=false"); }
    if let Err(e) = req.options.validate() { return error(StatusCode::BAD_REQUEST, e.to_string()); }
    let cancel = Arc::new(AtomicBool::new(false));
    let _guard = CancelOnDrop(cancel.clone());
    let (done, rx) = oneshot::channel();
    if jobs.send(Job::Chat { messages: req.messages, options: req.options, cancel, done }).is_err() {
        return error(StatusCode::SERVICE_UNAVAILABLE, "engine stopped");
    }
    match rx.await {
        Ok(Ok(reply)) => HttpResponse::Ok().header("cache-control", "no-store").json(&serde_json::json!({
            "object": "chat.completion", "model": "drama-3",
            "choices": [{"index": 0, "finish_reason": reply.finish_reason, "message": {
                "role": "assistant", "content": reply.content, "reasoning_content": reply.reasoning_content,
                "reasoning_complete": reply.reasoning_complete, "speech_text": reply.speech_text}}],
            "usage": reply.usage,
        })),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, format!("{e:#}")),
        Err(_) => error(StatusCode::SERVICE_UNAVAILABLE, "engine stopped"),
    }
}
