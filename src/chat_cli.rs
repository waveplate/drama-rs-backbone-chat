use std::io::{self, Write};
use std::path::PathBuf;
use anyhow::Result;
use clap::ValueEnum;
use drama::chat::{Message, Options, Overflow, SpeechPart};
use drama::{codec, tts};
use super::Common;

#[derive(clap::Args)]
pub(crate) struct Command {
    #[command(flatten)]
    common: Common,
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long)]
    interactive: bool,
    /// Pinned assistant instructions; --use-system-role sends a real system message.
    #[arg(long = "system", visible_alias = "initial-message", default_value = "")]
    initial_message: String,
    /// Prefill the beginning of each answer, for example '['. Requires thinking off.
    #[arg(long, default_value = "")]
    generation_prefix: String,
    /// Send the prompt with the real system role. Can cause unusual replies or refusals with DRAMA.
    #[arg(long)]
    use_system_role: bool,
    /// Add experimental USER:/ASSISTANT: labels to the prompt (off by default).
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true", default_value_t = false)]
    role_guard: bool,
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true", default_value_t = false)]
    thinking: bool,
    #[arg(long)]
    show_reasoning: bool,
    #[arg(long)]
    keep_reasoning: bool,
    /// Maximum prior user/assistant messages in context. Zero keeps only the current user message.
    #[arg(long)]
    keep_last_messages: Option<usize>,
    /// Text context budget, at most --max-len; response tokens are reserved within it.
    #[arg(long)]
    context_tokens: Option<usize>,
    #[arg(long, value_enum, default_value = "trim")]
    context_overflow: Overflow,
    #[arg(long, default_value_t = 512)]
    max_tokens: usize,
    #[arg(long, default_value_t = 0.7)]
    text_temperature: f32,
    #[arg(long, default_value_t = 40)]
    text_top_k: usize,
    #[arg(long, default_value_t = 0.9)]
    text_top_p: f32,
    #[arg(long, value_enum, default_value = "final")]
    speech_part: SpeechPart,
    #[arg(long, default_value = "say")]
    speech_tag: String,
    /// Synthesize the selected part of each reply with the same loaded backbone.
    #[arg(long)]
    speak: bool,
    /// Also play the audio (enables --speak).
    #[arg(long)]
    play: bool,
    #[arg(long, default_value = "outputs/chat")]
    out_dir: PathBuf,
    #[arg(long, default_value_t = 2048)]
    max_audio_frames: usize,
    #[arg(long, requires = "ref_text")]
    ref_wav: Option<PathBuf>,
    #[arg(long, requires = "ref_wav")]
    ref_text: Option<String>,
    /// Save the complete visible transcript, separate reasoning, selections and usage after each reply.
    #[arg(long)]
    session_out: Option<PathBuf>,
}

impl Command {
    pub(crate) fn run(self) -> Result<()> {
        let mut options = Options { initial_message: self.initial_message, use_system_role: self.use_system_role,
            generation_prefix: self.generation_prefix,
            role_guard: self.role_guard,
            thinking: self.thinking, keep_reasoning: self.keep_reasoning,
            keep_last_messages: self.keep_last_messages, context_tokens: self.context_tokens,
            overflow: self.context_overflow, max_tokens: self.max_tokens, temperature: self.text_temperature,
            top_k: self.text_top_k, top_p: self.text_top_p, seed: self.common.seed,
            speech_part: self.speech_part, speech_tag: self.speech_tag };
        options.validate()?;
        anyhow::ensure!(self.max_audio_frames > 0, "max-audio-frames must be positive");
        let resolved = self.common.resolve_chat()?;
        let mut tts = tts::Tts::load_resolved(&resolved, self.common.max_len, self.common.chunk, true)?;
        tts.engine.reuse_voice = !self.common.no_voice_reuse;
        let refs = if let Some(path) = &self.ref_wav {
            vec![tts.reference(path, self.ref_text.as_deref().unwrap())?]
        } else { Vec::new() };
        let mut history = Vec::new();
        let pinned = history.clone();
        let interactive = self.interactive || self.prompt.is_none();
        let mut pending = self.prompt;
        let mut replies = Vec::new();
        let mut audio_index = 1;
        if interactive { eprintln!("/quit, /reset, /system-role on|off, /thinking on|off, /reasoning-context on|off, /keep N|all, /speech final|quotes|tagged|reasoning|all|none"); }
        loop {
            let input = if let Some(prompt) = pending.take() { prompt } else {
                eprint!("you> "); io::stderr().flush()?;
                let mut line = String::new();
                if io::stdin().read_line(&mut line)? == 0 { break; }
                line.trim().into()
            };
            let input = input.trim();
            if input.is_empty() { if interactive { continue; } else { break; } }
            if input == "/quit" { break; }
            if input == "/reset" { history = pinned.clone(); continue; }
            if input.starts_with('/') {
                let fields: Vec<&str> = input.split_whitespace().collect();
                match fields.as_slice() {
                    ["/system-role", "on"] => options.use_system_role = true,
                    ["/system-role", "off"] => options.use_system_role = false,
                    ["/thinking", "on"] => options.thinking = true,
                    ["/thinking", "off"] => options.thinking = false,
                    ["/reasoning-context", "on"] => options.keep_reasoning = true,
                    ["/reasoning-context", "off"] => options.keep_reasoning = false,
                    ["/keep", "all"] => options.keep_last_messages = None,
                    ["/keep", n] => match n.parse() { Ok(n) => options.keep_last_messages = Some(n), Err(_) => eprintln!("/keep expects a nonnegative integer or all") },
                    ["/speech", mode] => match SpeechPart::from_str(mode, true) { Ok(mode) => options.speech_part = mode, Err(e) => eprintln!("{e}") },
                    _ => eprintln!("unknown chat command"),
                }
                continue;
            }
            history.push(Message::new("user", input));
            let reply = match tts.chat(&history, &options, || false) {
                Ok(r) => r,
                Err(e) if interactive => { history.pop(); eprintln!("chat: {e:#}"); continue; }
                Err(e) => return Err(e),
            };
            if self.show_reasoning && !reply.reasoning_content.is_empty() { eprintln!("reasoning:\n{}", reply.reasoning_content); }
            println!("{}", reply.content);
            eprintln!("{} prompt + {} completion tokens; {} messages omitted from context; finish={}",
                reply.usage.prompt_tokens, reply.usage.completion_tokens, reply.usage.dropped_messages, reply.finish_reason);
            if reply.finish_reason == "length" { eprintln!("maximum response tokens reached (reasoning and answer share this budget)"); }
            if reply.reasoning_unseparated { eprintln!("no </think> marker generated; reasoning and final answer could not be separated; inspect --session-out for the raw response"); }
            history.push(reply.message());
            replies.push(reply);
            if let Some(path) = &self.session_out {
                if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) { std::fs::create_dir_all(parent)?; }
                std::fs::write(path, serde_json::to_vec_pretty(&serde_json::json!({"messages": history, "replies": replies, "options": options}))?)?;
            }
            let reply = replies.last().unwrap();
            if (self.speak || self.play) && !reply.speech_text.is_empty() {
                let speech = (|| -> Result<()> {
                    std::fs::create_dir_all(&self.out_dir)?;
                    let path = loop {
                        let p = self.out_dir.join(format!("reply-{audio_index:04}.wav")); audio_index += 1;
                        if !p.exists() { break p; }
                    };
                    let opts = tts::SpeakOpts { params: self.common.params(), max_new: self.max_audio_frames, first_chunk: 4, chunk: 16, split: true, keep_stalled: true };
                    let mut player = if self.play { Some(tts::Player::new()?) } else { None };
                    let spoken = tts.speak(&reply.speech_text, &refs, &opts, |chunk| {
                        if let Some(p) = player.as_mut() { p.write(chunk)?; } Ok(())
                    })?;
                    if let Some(player) = player { player.finish()?; }
                    codec::write_wav(&path, &spoken.audio)?;
                    eprintln!("saved {}", path.display());
                    Ok(())
                })();
                if let Err(e) = speech {
                    if interactive { eprintln!("speech: {e:#}"); } else { return Err(e); }
                }
            }
            if !interactive { break; }
        }
        Ok(())
    }
}
