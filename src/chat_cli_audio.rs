use std::time::Instant;

use anyhow::{Context, Result};
use drama::{codec::SAMPLE_RATE, tts::Player};

const FRAME: usize = SAMPLE_RATE as usize / 100;
const LONG_GAP: usize = FRAME * 80;
const EDGE: usize = FRAME * 15;

/// The same 10 ms quiet-frame test and gap lengths as the web studio.
#[derive(Default)]
struct SilenceShortener {
    frame: Vec<f32>,
    quiet: Vec<f32>,
    shortened: bool,
}

impl SilenceShortener {
    fn push(&mut self, mut input: &[f32], output: &mut Vec<f32>) {
        while !input.is_empty() {
            let (samples, rest) = input.split_at((FRAME - self.frame.len()).min(input.len()));
            self.frame.extend_from_slice(samples);
            if self.frame.len() == FRAME {
                self.flush_frame(output);
            }
            input = rest;
        }
    }

    fn flush_frame(&mut self, output: &mut Vec<f32>) {
        let mut peak = 0.0_f32;
        let mut energy = 0.0;
        for &sample in &self.frame {
            let pcm = (sample.clamp(-1.0, 1.0) * 32767.0).round();
            peak = peak.max(pcm.abs());
            energy += pcm * pcm;
        }
        if peak <= 128.0 && energy <= 64.0 * 64.0 * self.frame.len() as f32 {
            self.quiet.append(&mut self.frame);
            if self.shortened {
                self.quiet.drain(..self.quiet.len().saturating_sub(EDGE));
            } else if self.quiet.len() >= LONG_GAP {
                output.extend_from_slice(&self.quiet[..EDGE]);
                self.quiet.drain(..self.quiet.len() - EDGE);
                self.shortened = true;
            }
        } else {
            output.append(&mut self.quiet);
            output.append(&mut self.frame);
            self.shortened = false;
        }
    }

    fn finish(&mut self, output: &mut Vec<f32>) {
        if !self.frame.is_empty() {
            self.flush_frame(output);
        }
        output.append(&mut self.quiet);
    }
}

/// Buffers playback and keeps the same processed samples for the WAV. Audio playback
/// errors are reported after synthesis so a broken player doesn't discard the reply.
pub(super) struct ReplyAudio {
    samples: Vec<f32>,
    player: Option<Player>,
    playback_error: Option<anyhow::Error>,
    shortener: Option<SilenceShortener>,
    playback_buffer: Option<f64>,
    estimated_seconds: f64,
    started: Instant,
    played_samples: usize,
}

impl ReplyAudio {
    pub(super) fn new(play: bool, shorten: bool, playback_buffer: Option<f64>, text: &str) -> Self {
        let (player, playback_error) = match play.then(Player::new).transpose() {
            Ok(player) => (player, None),
            Err(error) => (None, Some(error)),
        };
        Self {
            samples: Vec::new(),
            player,
            playback_error,
            shortener: shorten.then(SilenceShortener::default),
            playback_buffer,
            estimated_seconds: (text.chars().count() as f64 / 14.0).max(2.0),
            started: Instant::now(),
            played_samples: 0,
        }
    }

    pub(super) fn push(&mut self, chunk: &[f32]) {
        if let Some(shortener) = &mut self.shortener {
            shortener.push(chunk, &mut self.samples);
        } else {
            self.samples.extend_from_slice(chunk);
        }
        self.play_ready(false);
    }

    fn play_ready(&mut self, finished: bool) {
        if self.player.is_none() || self.playback_error.is_some() || self.played_samples == self.samples.len() {
            return;
        }
        if self.played_samples == 0 && !finished {
            let seconds = self.samples.len() as f64 / SAMPLE_RATE as f64;
            let required = self.playback_buffer.unwrap_or_else(|| {
                let rate = seconds / self.started.elapsed().as_secs_f64().max(0.05);
                if rate >= 1.15 {
                    0.4
                } else {
                    (0.4 + self.estimated_seconds * (1.0 - rate.min(1.0)) * 1.1)
                        .min(self.estimated_seconds)
                }
            });
            if seconds < required {
                return;
            }
        }
        if let Some(player) = &mut self.player {
            self.playback_error = player
                .write(&self.samples[self.played_samples..])
                .context("sending audio to the player")
                .err();
            self.played_samples = self.samples.len();
        }
    }

    pub(super) fn finish(mut self) -> (Vec<f32>, Result<()>) {
        if let Some(shortener) = &mut self.shortener {
            shortener.finish(&mut self.samples);
        }
        self.play_ready(true);
        let playback = self.player.map(Player::finish).transpose().map(|_| ());
        (self.samples, self.playback_error.map_or(playback, Err))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_short_pauses_and_quiet_speech_across_chunks() {
        let speech = vec![0.1; FRAME * 10];
        let quiet_speech = vec![80.0 / 32767.0; FRAME * 81];
        let short = vec![0.0; FRAME * 79];
        let long = vec![0.0; FRAME * 150];
        let input = [&speech[..], &short, &speech, &long, &quiet_speech, &long].concat();
        let pause = vec![0.0; 2 * EDGE];
        let expected = [&speech[..], &short, &speech, &pause, &quiet_speech, &pause].concat();
        for shorten in [true, false] {
            let mut audio = ReplyAudio::new(false, shorten, None, "Test reply");
            for chunk in input.chunks(997) {
                audio.push(chunk);
            }
            let (samples, playback) = audio.finish();
            playback.unwrap();
            assert_eq!(&samples, if shorten { &expected } else { &input });
        }
    }
}
