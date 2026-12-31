use std::collections::HashSet;

use serde::Deserialize;

use crate::llm::models::{LlmStreamEvent, TokenUsage};
use crate::llm::provider::LlmError;

const MAX_SSE_BUFFER_BYTES: usize = 1024 * 1024;

/// A single raw Server-Sent Event frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawSseEvent {
    pub event: Option<String>,
    pub data: String,
}

/// Incremental byte-level SSE parser that handles partial lines, multiple events per chunk,
/// and multi-byte UTF-8 sequences split across network chunks.
#[derive(Debug, Default)]
pub struct SseParser {
    buffer: Vec<u8>,
    current_event: Option<String>,
    current_data: Vec<String>,
}

impl SseParser {
    /// Feeds a raw byte chunk and returns any complete SSE frames parsed so far.
    pub fn push(&mut self, chunk: &[u8]) -> Result<Vec<RawSseEvent>, LlmError> {
        if self.buffer.len() + chunk.len() > MAX_SSE_BUFFER_BYTES {
            return Err(LlmError::InvalidResponse(
                "SSE line buffer exceeded maximum allowed size".to_string(),
            ));
        }

        self.buffer.extend_from_slice(chunk);
        let mut events = Vec::new();

        while let Some(newline_pos) = self.buffer.iter().position(|&b| b == b'\n') {
            let mut line_bytes = self.buffer.drain(..=newline_pos).collect::<Vec<u8>>();
            // Remove trailing '\n' and optional '\r'.
            line_bytes.pop();
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }

            let line = String::from_utf8(line_bytes).map_err(|_| {
                LlmError::InvalidResponse("SSE stream contained invalid UTF-8".to_string())
            })?;

            if let Some(ev) = self.process_line(&line) {
                events.push(ev);
            }
        }

        Ok(events)
    }

    /// Flushes any remaining buffered event on EOF.
    pub fn finish(&mut self) -> Result<Option<RawSseEvent>, LlmError> {
        if !self.buffer.is_empty() {
            let mut line_bytes = std::mem::take(&mut self.buffer);
            if line_bytes.last() == Some(&b'\r') {
                line_bytes.pop();
            }
            let line = String::from_utf8(line_bytes).map_err(|_| {
                LlmError::InvalidResponse("SSE stream ended with incomplete UTF-8".to_string())
            })?;
            if let Some(ev) = self.process_line(&line) {
                return Ok(Some(ev));
            }
        }
        Ok(self.flush_event())
    }

    fn process_line(&mut self, line: &str) -> Option<RawSseEvent> {
        if line.is_empty() {
            return self.flush_event();
        }
        if line.starts_with(':') {
            return None;
        }

        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };

        match field {
            "event" => self.current_event = Some(value.to_string()),
            "data" => self.current_data.push(value.to_string()),
            _ => {}
        }

        None
    }

    fn flush_event(&mut self) -> Option<RawSseEvent> {
        if self.current_event.is_none() && self.current_data.is_empty() {
            return None;
        }
        let event = self.current_event.take();
        let data = std::mem::take(&mut self.current_data).join("\n");
        Some(RawSseEvent { event, data })
    }
}

/// Stateful decoder for Gemini Interactions API SSE events.
#[derive(Debug)]
pub struct GeminiSseDecoder {
    default_model: String,
    thought_step_indices: HashSet<usize>,
}

#[derive(Debug, Deserialize)]
struct GeminiStreamEnvelope {
    event_type: Option<String>,
    index: Option<usize>,
    step: Option<GeminiStepMeta>,
    delta: Option<GeminiStreamDelta>,
    interaction: Option<GeminiInteractionMeta>,
    error: Option<GeminiStreamError>,
}

#[derive(Debug, Deserialize)]
struct GeminiStepMeta {
    #[serde(rename = "type")]
    step_type: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GeminiStreamDelta {
    #[serde(rename = "type")]
    delta_type: Option<String>,
    text: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GeminiInteractionMeta {
    model: Option<String>,
    usage: Option<GeminiStreamUsage>,
    usage_metadata: Option<GeminiStreamUsage>,
}

#[derive(Debug, Deserialize)]
struct GeminiStreamUsage {
    total_input_tokens: Option<u32>,
    total_output_tokens: Option<u32>,
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
    total_tokens: Option<u32>,
    prompt_token_count: Option<u32>,
    candidates_token_count: Option<u32>,
    total_token_count: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct GeminiStreamError {
    code: Option<u16>,
}

impl GeminiSseDecoder {
    pub fn new(default_model: impl Into<String>) -> Self {
        Self {
            default_model: default_model.into(),
            thought_step_indices: HashSet::new(),
        }
    }

    pub fn decode_event(&mut self, raw: &RawSseEvent) -> Result<Option<LlmStreamEvent>, LlmError> {
        let data = raw.data.trim();
        if data.is_empty() || data == "[DONE]" {
            return Ok(None);
        }

        let envelope: GeminiStreamEnvelope = serde_json::from_str(data)
            .map_err(|err| LlmError::InvalidResponse(format!("invalid SSE JSON: {err}")))?;

        let event_type = envelope
            .event_type
            .as_deref()
            .or(raw.event.as_deref())
            .unwrap_or("");

        if event_type == "error" || envelope.error.is_some() {
            let code = envelope.error.and_then(|e| e.code).unwrap_or(502);
            return Err(match code {
                401 | 403 => LlmError::Unauthorized,
                429 => LlmError::RateLimited,
                other => LlmError::UpstreamStatus { status: other },
            });
        }

        match event_type {
            "step.start" => {
                if let (Some(idx), Some(step)) = (envelope.index, envelope.step)
                    && step.step_type.as_deref() == Some("thought")
                {
                    self.thought_step_indices.insert(idx);
                }
                Ok(None)
            }
            "step.delta" | "content.delta" => {
                if let Some(idx) = envelope.index
                    && self.thought_step_indices.contains(&idx)
                {
                    return Ok(None);
                }
                if let Some(delta) = envelope.delta {
                    if let Some(kind) = delta.delta_type.as_deref()
                        && kind != "text"
                    {
                        return Ok(None);
                    }
                    if let Some(text) = delta.text
                        && !text.is_empty()
                    {
                        return Ok(Some(LlmStreamEvent::TextDelta(text)));
                    }
                }
                Ok(None)
            }
            "interaction.completed" | "interaction.complete" => {
                let model = envelope
                    .interaction
                    .as_ref()
                    .and_then(|i| i.model.clone())
                    .unwrap_or_else(|| self.default_model.clone());
                let usage = envelope
                    .interaction
                    .and_then(|i| map_stream_usage(i.usage.or(i.usage_metadata)));
                Ok(Some(LlmStreamEvent::Completed { model, usage }))
            }
            _ => Ok(None),
        }
    }
}

fn map_stream_usage(usage: Option<GeminiStreamUsage>) -> Option<TokenUsage> {
    let u = usage?;
    let input_tokens = u
        .total_input_tokens
        .or(u.input_tokens)
        .or(u.prompt_token_count);
    let output_tokens = u
        .total_output_tokens
        .or(u.output_tokens)
        .or(u.candidates_token_count);
    let total_tokens = u.total_tokens.or(u.total_token_count);
    if input_tokens.is_none() && output_tokens.is_none() && total_tokens.is_none() {
        None
    } else {
        Some(TokenUsage {
            input_tokens,
            output_tokens,
            total_tokens,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fragmented_chunks_and_split_utf8_characters() {
        let mut parser = SseParser::default();
        let mut decoder = GeminiSseDecoder::new("gemini-3.5-flash-lite");

        // "🦀" is 4 UTF-8 bytes: F0 9F A6 80. Split it across two network chunks.
        let mut full = Vec::new();
        full.extend_from_slice(
            b"event: step.delta\ndata: {\"event_type\":\"step.delta\",\"index\":1,\"delta\":{\"type\":\"text\",\"text\":\"Rust ",
        );
        full.extend_from_slice(&[0xF0, 0x9F, 0xA6, 0x80]);
        full.extend_from_slice(b"\"}}\n\nevent: interaction.completed\ndata: {\"event_type\":\"interaction.completed\",\"interaction\":{\"model\":\"gemini-3.5-flash-lite\",\"usage\":{\"total_input_tokens\":10,\"total_output_tokens\":5,\"total_tokens\":15}}}\n\n");

        // Cut right in the middle of the 4-byte emoji.
        let split_at = full.len() - 180;
        let part1 = &full[..split_at];
        let part2 = &full[split_at..];

        let mut decoded = Vec::new();
        for ev in parser.push(part1).expect("part1 should parse") {
            if let Some(item) = decoder.decode_event(&ev).expect("decode should succeed") {
                decoded.push(item);
            }
        }
        for ev in parser.push(part2).expect("part2 should parse") {
            if let Some(item) = decoder.decode_event(&ev).expect("decode should succeed") {
                decoded.push(item);
            }
        }

        assert_eq!(
            decoded,
            vec![
                LlmStreamEvent::TextDelta("Rust 🦀".to_string()),
                LlmStreamEvent::Completed {
                    model: "gemini-3.5-flash-lite".to_string(),
                    usage: Some(TokenUsage {
                        input_tokens: Some(10),
                        output_tokens: Some(5),
                        total_tokens: Some(15),
                    }),
                }
            ]
        );
    }

    #[test]
    fn filters_out_thought_steps_and_signatures() {
        let mut parser = SseParser::default();
        let mut decoder = GeminiSseDecoder::new("gemini-3.5-flash-lite");

        let payload = concat!(
            "event: step.start\n",
            "data: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"thought\"}}\n\n",
            "event: step.delta\n",
            "data: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"thought\",\"text\":\"secret thinking\"}}\n\n",
            "event: step.start\n",
            "data: {\"event_type\":\"step.start\",\"index\":1,\"step\":{\"type\":\"model_output\"}}\n\n",
            "event: step.delta\n",
            "data: {\"event_type\":\"step.delta\",\"index\":1,\"delta\":{\"type\":\"text\",\"text\":\"Hello\"}}\n\n",
        );

        let events = parser.push(payload.as_bytes()).expect("should parse");
        let mut out = Vec::new();
        for ev in events {
            if let Some(item) = decoder.decode_event(&ev).expect("should decode") {
                out.push(item);
            }
        }

        assert_eq!(out, vec![LlmStreamEvent::TextDelta("Hello".to_string())]);
    }

    #[test]
    fn maps_upstream_error_event() {
        let mut parser = SseParser::default();
        let mut decoder = GeminiSseDecoder::new("gemini-3.5-flash-lite");

        let payload = "event: error\ndata: {\"error\":{\"code\":429,\"message\":\"quota\"}}\n\n";
        let events = parser.push(payload.as_bytes()).expect("should parse");
        let err = decoder.decode_event(&events[0]).unwrap_err();
        assert!(matches!(err, LlmError::RateLimited));
    }
}
