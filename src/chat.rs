//! Conversation policy and text generation using the loaded DRAMA backbone.
use anyhow::{bail, Result};
#[cfg(not(feature = "mlx"))]
use anyhow::anyhow;
use serde::{Deserialize, Serialize};
#[cfg(not(feature = "mlx"))]
use tokenizers::Tokenizer;

fn yes() -> bool { true }

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Message {
    pub role: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default = "yes")]
    pub reasoning_complete: bool,
}
impl Message {
    pub fn new(role: &str, content: impl Into<String>) -> Self {
        Self { role: role.into(), content: content.into(), reasoning_content: None, reasoning_complete: true }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
#[serde(rename_all = "snake_case")]
pub enum SpeechPart { #[default] Final, Quotes, Tagged, Reasoning, All, None }

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[cfg_attr(feature = "cli", derive(clap::ValueEnum))]
#[serde(rename_all = "snake_case")]
pub enum Overflow { #[default] Trim, Error }

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct Options {
    /// Pinned prompt before the conversation, sent as user text unless use_system_role is enabled.
    pub initial_message: String,
    pub use_system_role: bool,
    pub thinking: bool,
    pub keep_reasoning: bool,
    /// Prior conversation messages, excluding the current user and pinned initial message. None = all that fit.
    pub keep_last_messages: Option<usize>,
    pub context_tokens: Option<usize>,
    pub overflow: Overflow,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub speech_part: SpeechPart,
    pub speech_tag: String,
}
impl Default for Options {
    fn default() -> Self {
        Self { initial_message: String::new(), use_system_role: false, thinking: false, keep_reasoning: false, keep_last_messages: None,
            context_tokens: None, overflow: Overflow::Trim, max_tokens: 512,
            temperature: 0.7, top_k: 40, top_p: 0.9, seed: 0,
            speech_part: SpeechPart::Final, speech_tag: "say".into() }
    }
}
impl Options {
    pub fn validate(&self) -> Result<()> {
        if self.max_tokens == 0 || !self.temperature.is_finite() || self.temperature < 0.0
            || !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            bail!("require max_tokens > 0, temperature >= 0, and 0 < top_p <= 1");
        }
        if self.speech_tag.is_empty() || self.speech_tag.len() > 32
            || !self.speech_tag.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-') {
            bail!("speech_tag must be 1–32 ASCII letters, digits, underscores or hyphens");
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Parts { pub final_text: String, pub reasoning: String, pub reasoning_complete: bool }

/// Thinking mode opens <think> in the prompt, so generated reasoning need not
/// include an opening tag. An unfinished thought has no final answer to speak.
pub fn split_response(raw: &str, thinking: bool) -> Parts {
    let mut thought = thinking || (!raw.contains("<think>") && raw.contains("</think>"));
    let mut result = Parts::default();
    let mut rest = raw;
    loop {
        let open = rest.find("<think>").map(|i| (i, true, 7));
        let close = rest.find("</think>").map(|i| (i, false, 8));
        let next = match (open, close) { (Some(a), Some(b)) => Some(if a.0 < b.0 { a } else { b }), (a, b) => a.or(b) };
        let (piece, next_rest) = if let Some((at, state, size)) = next {
            let piece = &rest[..at];
            let old = thought;
            thought = state;
            (Some((piece, old)), Some(&rest[at + size..]))
        } else { (Some((rest, thought)), None) };
        if let Some((piece, is_thought)) = piece {
            if is_thought { result.reasoning.push_str(piece); } else { result.final_text.push_str(piece); }
        }
        if let Some(next) = next_rest { rest = next; } else { break; }
    }
    result.final_text = result.final_text.trim().into();
    result.reasoning = result.reasoning.trim().into();
    result.reasoning_complete = !thought;
    result
}

fn without_blocks(text: &str, open: &str, close: &str) -> String {
    let mut result = String::new(); let mut rest = text;
    while let Some(start) = rest.find(open) {
        result.push_str(&rest[..start]);
        let after = &rest[start + open.len()..];
        let Some(end) = after.find(close) else { return result };
        rest = &after[end + close.len()..];
    }
    result.push_str(rest); result
}

/// Only complete marked spans are spoken. Missing closing markers never expose
/// the remainder of a response as dialogue.
fn marked(text: &str, open: &str, close: &str) -> String {
    let mut result = Vec::new(); let mut rest = text;
    while let Some(start) = rest.find(open) {
        let after = &rest[start + open.len()..];
        let Some(end) = after.find(close) else { break };
        result.push(after[..end].trim()); rest = &after[end + close.len()..];
    }
    result.join("\n")
}

pub fn select_speech(parts: &Parts, options: &Options) -> String {
    let base = match options.speech_part {
        SpeechPart::None => return String::new(),
        SpeechPart::Reasoning => parts.reasoning.clone(),
        SpeechPart::All => [parts.reasoning.as_str(), parts.final_text.as_str()].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join("\n\n"),
        _ => parts.final_text.clone(),
    };
    let base = without_blocks(&without_blocks(&without_blocks(&base, "```", "```"), "~~~", "~~~"), "<silent>", "</silent>");
    let text = match options.speech_part {
        SpeechPart::Tagged => marked(&base, &format!("<{}>", options.speech_tag), &format!("</{}>", options.speech_tag)),
        SpeechPart::Quotes => {
            let mut spans = Vec::new(); let mut current = String::new();
            let mut end = None; let mut escaped = false;
            for c in base.chars() {
                if escaped { if end.is_some() { current.push(c); } escaped = false; continue; }
                if c == '\\' { escaped = true; continue; }
                if end == Some(c) { spans.push(current.trim().to_string()); current.clear(); end = None; }
                else if end.is_some() { current.push(c); }
                else if c == '"' || c == '“' { end = Some(if c == '“' { '”' } else { '"' }); }
            }
            spans.join("\n")
        }
        _ => base.replace(&format!("<{}>", options.speech_tag), "").replace(&format!("</{}>", options.speech_tag), ""),
    };
    text.trim().into()
}

#[cfg(not(feature = "mlx"))]
fn render(messages: &[Message], options: &Options) -> Result<String> {
    if messages.last().is_none_or(|m| m.role != "user") { bail!("chat must end with a user message"); }
    let mut prompt = String::new();
    // Keep the prompt pinned independently of history trimming. A real system
    // role is opt-in because it can disrupt this speech-trained model's replies.
    let legacy = messages.first().filter(|m| m.role == "system").map_or("", |m| m.content.trim());
    let initial = [options.initial_message.trim(), legacy].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join("\n\n");
    if !initial.is_empty() {
        let role = if options.use_system_role { "system" } else { "user" };
        prompt.push_str(&format!("<|im_start|>{role}\n{initial}<|im_end|>\n"));
    }
    for (index, message) in messages.iter().enumerate() {
        if !matches!(message.role.as_str(), "system" | "user" | "assistant") || (message.role == "system" && index != 0) {
            bail!("use user/assistant messages; a legacy system entry may only appear first and uses the configured prompt role");
        }
        if message.role == "user" && message.content.trim().is_empty() { bail!("user message is empty"); }
        if message.role == "system" { continue; }
        let content = if message.role == "assistant" {
            let parsed = if let Some(reasoning) = &message.reasoning_content {
                Parts { final_text: message.content.clone(), reasoning: reasoning.clone(), reasoning_complete: message.reasoning_complete }
            } else { split_response(&message.content, false) };
            let reasoning = message.reasoning_content.as_deref().unwrap_or(&parsed.reasoning);
            if options.keep_reasoning && message.reasoning_complete && parsed.reasoning_complete && !reasoning.is_empty() {
                format!("<think>\n{reasoning}\n</think>\n\n{}", parsed.final_text)
            } else { parsed.final_text }
        } else { message.content.trim().into() };
        prompt.push_str(&format!("<|im_start|>{}\n{content}<|im_end|>\n", message.role));
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt.push_str(if options.thinking { "<think>\n" } else { "<think>\n\n</think>\n\n" });
    Ok(prompt)
}

#[cfg(not(feature = "mlx"))]
fn drop_turn(messages: &mut Vec<Message>) -> usize {
    let first = usize::from(messages.first().is_some_and(|m| m.role == "system"));
    if first >= messages.len() - 1 { return 0; }
    let mut end = first + 1;
    while end < messages.len() - 1 && messages[end].role != "user" { end += 1; }
    messages.drain(first..end); end - first
}

#[derive(Serialize)]
pub struct Usage {
    pub prompt_tokens: usize, pub completion_tokens: usize, pub total_tokens: usize,
    pub dropped_messages: usize, pub context_tokens: usize,
}
#[derive(Serialize)]
pub struct Reply {
    pub content: String, pub reasoning_content: String, pub reasoning_complete: bool,
    pub reasoning_unseparated: bool,
    pub speech_text: String, pub raw_content: String, pub finish_reason: String,
    pub usage: Usage,
}
impl Reply {
    pub fn message(&self) -> Message {
        Message { role: "assistant".into(), content: self.content.clone(),
            reasoning_content: Some(self.reasoning_content.clone()),
            reasoning_complete: self.reasoning_complete }
    }
}

#[cfg(not(feature = "mlx"))]
fn prepare(messages: &[Message], options: &Options, tok: &Tokenizer, capacity: usize) -> Result<(Vec<u32>, usize, usize)> {
    options.validate()?;
    render(messages, options)?;
    let limit = options.context_tokens.unwrap_or(capacity);
    if limit > capacity || limit < 3 || options.max_tokens >= limit { bail!("context_tokens must fit the engine and exceed max_tokens plus the prompt"); }
    let mut kept = messages.to_vec();
    if let Some(max) = options.keep_last_messages {
        while kept.len() - usize::from(kept.first().is_some_and(|m| m.role == "system")) - 1 > max {
            if drop_turn(&mut kept) == 0 { break; }
        }
    }
    loop {
        let prompt = render(&kept, options)?;
        let ids = tok.encode(prompt, false).map_err(|e| anyhow!("tokenizer: {e}"))?.get_ids().to_vec();
        if ids.len() <= limit - options.max_tokens { return Ok((ids, messages.len() - kept.len(), limit)); }
        if matches!(options.overflow, Overflow::Error) || drop_turn(&mut kept) == 0 {
            bail!("prompt needs {} tokens plus {} response tokens; context budget is {limit}; shorten the current or initial message, or increase the context", ids.len(), options.max_tokens);
        }
    }
}

#[cfg(not(feature = "mlx"))]
impl crate::tts::Tts {
    /// Completes text using this instance's backbone. Speech may run afterward;
    /// every mode switch prefills fresh state, without loading another backbone.
    pub fn chat(&mut self, messages: &[Message], options: &Options, cancelled: impl Fn() -> bool) -> Result<Reply> {
        if self.engine.model.text_head.is_none() { bail!("local chat is disabled; start drama serve with --chat"); }
        let (ids, dropped, limit) = prepare(messages, options, &self.tok, self.engine.max_len)?;
        if cancelled() { bail!("chat cancelled"); }
        self.engine.prefill_text(&ids)?;
        let eos = self.engine.model.cfg.eos_token_id as u32;
        let mut stops = vec![eos];
        if let Some(id) = self.tok.token_to_id("<|endoftext|>") { stops.push(id); }
        let vocab = self.engine.model.text_head.as_ref().unwrap().shape[0];
        let mut allowed = vec![false; vocab];
        for (word, id) in self.tok.get_vocab(true) {
            if (id as usize) < vocab { allowed[id as usize] = !word.starts_with("<|") || stops.contains(&id); }
        }
        let mut sampler = crate::sampling::Sampler::new(options.seed);
        let mut generated = Vec::new(); let mut finish = "length";
        for step in 0..options.max_tokens {
            if cancelled() { bail!("chat cancelled"); }
            let mut logits = self.engine.text_logits()?;
            for (id, ok) in allowed.iter().enumerate() { if !ok { logits[id] = f32::NEG_INFINITY; } }
            let token = sampler.select(&logits, options.temperature, options.top_k, options.top_p)?;
            if stops.contains(&token) { finish = "stop"; break; }
            generated.push(token);
            if step + 1 < options.max_tokens { self.engine.advance_text(token, ids.len() + step)?; }
        }
        let raw = self.tok.decode(&generated, false).map_err(|e| anyhow!("decode: {e}"))?;
        let parts = split_response(&raw, options.thinking);
        let reasoning_unseparated = !parts.reasoning_complete && parts.final_text.is_empty() && !parts.reasoning.is_empty();
        let speech_text = select_speech(&parts, options);
        let completed = generated.len() + usize::from(finish == "stop");
        Ok(Reply { content: parts.final_text, reasoning_content: parts.reasoning,
            reasoning_complete: parts.reasoning_complete, reasoning_unseparated, speech_text, raw_content: raw,
            finish_reason: finish.into(), usage: Usage { prompt_tokens: ids.len(), completion_tokens: completed,
                total_tokens: ids.len() + completed, dropped_messages: dropped, context_tokens: limit } })
    }
}
