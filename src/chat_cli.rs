use std::collections::HashMap;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use anyhow::{Context, Result};
use clap::ValueEnum;
use drama::chat::{Message, Options, Overflow, SpeechPart};
use drama::{codec, tts};
use regex::{Regex, RegexBuilder};
use serde::Deserialize;

use super::Common;
use super::chat_cli_audio::ReplyAudio;

const TEMPLATE_FILE: &str = "chat-templates.json";
const BUILTIN_TEMPLATES: &str = include_str!("../chat-templates.json");

#[derive(Clone, Copy, ValueEnum)]
enum Preset {
    ValleyGirl,
    #[value(alias = "pirate-captain")]
    Pirate,
    #[value(alias = "posh-aristocrat")]
    Aristocrat,
    None,
}

#[derive(Deserialize)]
struct Templates {
    instructions: Vec<String>,
    presets: HashMap<String, Vec<String>>,
}

impl Templates {
    fn load(path: Option<&Path>) -> Result<Self> {
        let file = path.unwrap_or_else(|| Path::new(TEMPLATE_FILE));
        let text = match std::fs::read_to_string(file) {
            Ok(text) => text,
            Err(error) if path.is_none() && error.kind() == io::ErrorKind::NotFound => {
                return serde_json::from_str(BUILTIN_TEMPLATES).context("reading embedded chat templates");
            }
            Err(error) => return Err(error).with_context(|| format!("reading {}", file.display())),
        };
        serde_json::from_str(&text).with_context(|| format!("parsing {}", file.display()))
    }

    fn prompt(&self, preset: Preset, instructions: Option<&str>) -> Result<String> {
        let shared = instructions.map(str::to_owned).unwrap_or_else(|| self.instructions.join("\n\n"));
        let character = match preset {
            Preset::None => String::new(),
            selected => {
                let name = selected.to_possible_value().unwrap();
                self.presets.get(name.get_name()).with_context(|| format!("missing '{}' chat preset", name.get_name()))?.join("\n\n")
            }
        };
        Ok([shared.trim(), character.trim()].into_iter().filter(|part| !part.is_empty()).collect::<Vec<_>>().join("\n\n"))
    }
}

struct SpeechRule {
    pattern: Regex,
    replacement: String,
    global: bool,
}

impl SpeechRule {
    fn new(pattern: &str, replacement: &str) -> Result<Self> {
        let (pattern, flags) = pattern.strip_prefix('/').and_then(|text| text.rsplit_once('/'))
            .filter(|(_, flags)| flags.bytes().all(|flag| flag.is_ascii_alphabetic()))
            .unwrap_or((pattern, "g"));
        let mut builder = RegexBuilder::new(pattern);
        let mut seen = String::new();
        for flag in flags.chars() {
            anyhow::ensure!(!seen.contains(flag), "duplicate regex flag '{flag}'");
            seen.push(flag);
            match flag {
                'g' | 'u' => {},
                'i' => { builder.case_insensitive(true); }
                'm' => { builder.multi_line(true); }
                's' => { builder.dot_matches_new_line(true); }
                _ => anyhow::bail!("unsupported regex flag '{flag}'"),
            }
        }
        Ok(Self { pattern: builder.build()?, replacement: replacement.to_owned(), global: flags.contains('g') })
    }
}

fn prepare_speech(text: &str, prefix: &str, rules: &[SpeechRule]) -> String {
    static ELLIPSES: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\.{3,}|…").unwrap());
    if text.trim().is_empty() {
        return String::new();
    }
    let mut text = text.to_owned();
    for rule in rules {
        let count = if rule.global { 0 } else { 1 };
        text = rule.pattern.replacen(&text, count, rule.replacement.as_str()).into_owned();
    }
    let text = text.trim();
    if text.is_empty() {
        return String::new();
    }
    let text = if prefix.trim().is_empty() { text.to_owned() } else { format!("{}\n{text}", prefix.trim()) };
    ELLIPSES.replace_all(&text, ".").into_owned()
}

#[derive(clap::Args)]
pub(crate) struct Command {
    #[command(flatten)]
    common: Common,
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long)]
    interactive: bool,
    /// Replace the full pinned prompt, including the shared instructions and preset.
    #[arg(long = "system", visible_alias = "initial-message")]
    initial_message: Option<String>,
    /// Character preset (default: valley-girl). Use 'none' for shared instructions only.
    #[arg(long, value_enum, conflicts_with = "initial_message")]
    preset: Option<Preset>,
    /// Replace the instructions shared by all voice presets.
    #[arg(long, conflicts_with = "initial_message")]
    instructions: Option<String>,
    /// Read presets and shared instructions from this JSON file.
    #[arg(long)]
    templates: Option<PathBuf>,
    /// Prefill the beginning of each answer. Paused while thinking is enabled.
    #[arg(long, default_value = "[")]
    generation_prefix: String,
    /// Send the prompt with the real system role. Can cause unusual replies or refusals with DRAMA.
    #[arg(long)]
    use_system_role: bool,
    /// Add USER:/ASSISTANT: labels to the prompt, as in the web studio.
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true", default_value_t = true)]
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
    /// Add text or a delivery tag to each spoken reply.
    #[arg(long, default_value = "")]
    speech_prefix: String,
    /// Replace matches in spoken text in order. Repeat to add more rules.
    #[arg(long, value_names = ["PATTERN", "REPLACEMENT"], num_args = 2, action = clap::ArgAction::Append)]
    speech_regex: Vec<String>,
    /// Keep pauses at their generated length.
    #[arg(long)]
    no_shorten_silences: bool,
    /// Choose a fresh default voice for each reply.
    #[arg(long)]
    no_keep_default_voice: bool,
    #[arg(long, default_value = "outputs/chat")]
    out_dir: PathBuf,
    #[arg(long, default_value_t = 2048)]
    max_audio_frames: usize,
    /// Number of audio frames in the first streamed chunk.
    #[arg(long, default_value_t = 4)]
    first_chunk: usize,
    /// Number of audio frames in later streamed chunks.
    #[arg(long, default_value_t = 16)]
    stream_chunk: usize,
    /// Seconds of audio to buffer before playback. Defaults to adaptive buffering.
    #[arg(long)]
    playback_buffer: Option<f64>,
    /// Buffer each sentence and discard attempts that stall and are retried.
    #[arg(long)]
    discard_stalled: bool,
    /// Synthesize each reply as a whole instead of sentence by sentence.
    #[arg(long)]
    no_split: bool,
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
        let templates = Templates::load(self.templates.as_deref())?;
        let initial_message = match self.initial_message {
            Some(text) => text,
            None => templates.prompt(self.preset.unwrap_or(Preset::ValleyGirl), self.instructions.as_deref())?,
        };
        let mut options = Options { initial_message, use_system_role: self.use_system_role,
            generation_prefix: if self.thinking { String::new() } else { self.generation_prefix.clone() },
            role_guard: self.role_guard,
            thinking: self.thinking, keep_reasoning: self.keep_reasoning,
            keep_last_messages: self.keep_last_messages, context_tokens: self.context_tokens,
            overflow: self.context_overflow, max_tokens: self.max_tokens, temperature: self.text_temperature,
            top_k: self.text_top_k, top_p: self.text_top_p, seed: self.common.seed,
            speech_part: self.speech_part, speech_tag: self.speech_tag };
        options.validate()?;
        anyhow::ensure!([self.max_audio_frames, self.first_chunk, self.stream_chunk].into_iter().all(|n| n > 0),
            "max-audio-frames, first-chunk, and stream-chunk must be positive");
        anyhow::ensure!(self.playback_buffer.is_none_or(|seconds| seconds.is_finite() && seconds >= 0.0),
            "playback-buffer must be finite and nonnegative");
        let speech_rules = self.speech_regex.chunks_exact(2).enumerate()
            .filter(|(_, pair)| !pair[0].is_empty())
            .map(|(index, pair)| SpeechRule::new(&pair[0], &pair[1]).with_context(|| format!("speech regex {}", index + 1)))
            .collect::<Result<Vec<_>>>()?;
        let resolved = self.common.resolve_chat()?;
        let mut tts = tts::Tts::load_resolved(&resolved, self.common.max_len, self.common.chunk, true)?;
        tts.engine.reuse_voice = !self.common.no_voice_reuse;
        let reference = self.ref_wav.as_deref().zip(self.ref_text.as_deref())
            .map(|(path, text)| tts.reference(path, text)).transpose()?;
        let mut default_reference = None;
        let mut history = Vec::new();
        let interactive = self.interactive || self.prompt.is_none();
        let mut pending = self.prompt;
        let mut replies = Vec::new();
        let mut audio_index = 1;
        if interactive {
            eprintln!("/quit, /reset, /preset valley-girl|pirate|aristocrat|none, /reset-voice");
            eprintln!("/system-role on|off, /thinking on|off, /reasoning-context on|off, /keep N|all, /speech final|quotes|tagged|reasoning|all|none");
        }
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
            if input == "/reset" { history.clear(); replies.clear(); continue; }
            if input.starts_with('/') {
                let fields: Vec<&str> = input.split_whitespace().collect();
                match fields.as_slice() {
                    ["/system-role", "on"] => options.use_system_role = true,
                    ["/system-role", "off"] => options.use_system_role = false,
                    ["/thinking", "on"] => { options.thinking = true; options.generation_prefix.clear(); }
                    ["/thinking", "off"] => { options.thinking = false; options.generation_prefix.clone_from(&self.generation_prefix); }
                    ["/preset", name] => match Preset::from_str(name, true).map_err(anyhow::Error::msg)
                        .and_then(|preset| templates.prompt(preset, self.instructions.as_deref())) {
                        Ok(prompt) => options.initial_message = prompt,
                        Err(e) => eprintln!("preset: {e}"),
                    },
                    ["/reset-voice"] => default_reference = None,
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
            let mut reply = match tts.chat(&history, &options, || false) {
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
            reply.speech_text = prepare_speech(&reply.speech_text, &self.speech_prefix, &speech_rules);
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
                    let opts = tts::SpeakOpts { params: self.common.params(), max_new: self.max_audio_frames,
                        first_chunk: self.first_chunk, chunk: self.stream_chunk, split: !self.no_split, keep_stalled: !self.discard_stalled };
                    let use_default_voice = !self.no_keep_default_voice && reference.is_none() && !reply.speech_text.contains("<|speaker:");
                    let voice = reference.as_ref().or(default_reference.as_ref().filter(|_| use_default_voice));
                    let refs = voice.map(std::slice::from_ref).unwrap_or_default();
                    let mut audio = ReplyAudio::new(self.play, !self.no_shorten_silences, self.playback_buffer, &reply.speech_text);
                    let spoken = tts.speak(&reply.speech_text, refs, &opts, |chunk| { audio.push(chunk); Ok(()) });
                    let (samples, playback) = audio.finish();
                    let spoken = spoken?;
                    if use_default_voice && default_reference.is_none() {
                        default_reference = spoken.generated_references.into_iter().next();
                    }
                    codec::write_wav(&path, &samples)?;
                    eprintln!("saved {}", path.display());
                    playback?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn cli_and_templates_use_studio_defaults() {
        let crate::Cmd::Chat(command) = crate::Cli::try_parse_from(["drama", "chat", "--play"]).unwrap().cmd else { panic!("expected chat command"); };
        assert!(command.play && command.role_guard);
        assert_eq!(command.generation_prefix, "[");
        let templates: Templates = serde_json::from_str(BUILTIN_TEMPLATES).unwrap();
        let default = templates.prompt(command.preset.unwrap_or(Preset::ValleyGirl), None).unwrap();
        assert!(default.contains("Your responses will be spoken aloud using TTS."));
        assert!(default.contains("[valley girl, bubbly female, upbeat]"));
        let pirate = templates.prompt(Preset::Pirate, Some("Shared custom instructions.")).unwrap();
        assert!(pirate.starts_with("Shared custom instructions.\n\n"));
        assert!(pirate.contains("[pirate captain, gregarious male, friendly]"));
        assert_eq!(templates.prompt(Preset::None, Some("")).unwrap(), "");
        assert!(crate::Cli::try_parse_from(["drama", "chat", "--system", "custom"]).is_ok());
        assert!(crate::Cli::try_parse_from(["drama", "chat", "--system", "custom", "--preset", "pirate"]).is_err());
    }

    #[test]
    fn cleans_only_speech_and_keeps_empty_replies_silent() {
        let rules = [SpeechRule::new("/(hello) (\\w+)/gi", "Hi $2").unwrap(), SpeechRule::new("/Hi/", "Welcome").unwrap()];
        assert_eq!(prepare_speech("HELLO Sam… hello Jo...", "[softly]", &rules), "[softly]\nWelcome Sam. Hi Jo.");
        let rules = [SpeechRule::new(".*", "").unwrap()];
        assert_eq!(prepare_speech("Hello.", "[softly]", &rules), "");
        assert!(SpeechRule::new("/hello/gg", "").is_err());
    }
}
