//! Text replies using the same DRAMA engine and worker as speech.

use std::sync::{mpsc as std_mpsc, Arc, atomic::{AtomicBool, Ordering}};

use ntex::http::StatusCode;
use ntex::util::Bytes;
use ntex::web::HttpResponse;
use serde::Deserialize;
use tokio::sync::oneshot;

use super::{error, Job};

#[derive(Deserialize)]
struct Request {
    messages: Vec<crate::chat::Message>,
    #[serde(flatten)]
    options: crate::chat::Options,
    #[serde(default)]
    stream: bool,
}

struct CancelOnDrop(Arc<AtomicBool>);
impl Drop for CancelOnDrop { fn drop(&mut self) { self.0.store(true, Ordering::Relaxed); } }

pub(super) async fn complete(jobs: std_mpsc::Sender<Job>, body: Bytes) -> HttpResponse {
    let req: Request = match serde_json::from_slice(&body) {
        Ok(v) => v, Err(e) => return error(StatusCode::BAD_REQUEST, format!("bad chat request: {e}")),
    };
    if req.stream { return error(StatusCode::BAD_REQUEST, "chat returns a complete JSON response; use stream=false"); }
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
                "reasoning_complete": reply.reasoning_complete, "reasoning_unseparated": reply.reasoning_unseparated,
                "raw_content": reply.raw_content, "speech_text": reply.speech_text}}],
            "usage": reply.usage,
        })),
        Ok(Err(e)) => error(StatusCode::BAD_REQUEST, format!("{e:#}")),
        Err(_) => error(StatusCode::SERVICE_UNAVAILABLE, "engine stopped"),
    }
}
