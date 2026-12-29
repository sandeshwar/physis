//! Deterministic JSON serialization for simulation checkpoints.
//!
//! A [`Checkpoint`] captures everything needed to resume a run: the
//! solver identity, step counter, simulation time, named `f64` fields,
//! the generator state, and any pending events. [`Checkpoint::to_json`]
//! writes a compact, fixed-shape JSON object and
//! [`Checkpoint::from_json`] parses that shape back with a small
//! hand-rolled scanner (the workspace intentionally has no serde
//! dependency). The parser tolerates JSON whitespace between tokens
//! and object keys in any order, but rejects malformed input, missing
//! or duplicate keys, non-finite numbers, and unsupported format
//! versions with a [`CheckpointError`].

use std::fmt;

/// The checkpoint format version written by [`Checkpoint::to_json`] and
/// required by [`Checkpoint::from_json`] and
/// [`Checkpoint::check_compatible`].
pub const FORMAT_VERSION: u32 = 1;

/// An event scheduled inside a run, carried across a checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct PendingEvent {
    /// Simulation time at which the event fires.
    pub time: f64,
    /// Caller-defined event kind.
    pub kind: String,
}

/// A resumable snapshot of a simulation run.
#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    /// Format version; always [`FORMAT_VERSION`] for checkpoints
    /// produced by [`Checkpoint::new`].
    pub format_version: u32,
    /// Identifier of the solver that produced this checkpoint.
    pub solver_id: String,
    /// Number of steps the solver had taken.
    pub step: u64,
    /// Current simulation time.
    pub time: f64,
    /// Named solver fields, each a vector of `f64` values.
    pub fields: Vec<(String, Vec<f64>)>,
    /// Generator state for resuming the run's random stream.
    pub rng_state: u64,
    /// Events still pending at checkpoint time.
    pub pending_events: Vec<PendingEvent>,
}

/// Errors produced while encoding, decoding, or checking a checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub enum CheckpointError {
    /// The checkpoint declares a format version other than the
    /// supported [`FORMAT_VERSION`].
    UnsupportedVersion(u32),
    /// The checkpoint belongs to a different solver than expected.
    SolverMismatch {
        /// The solver id the caller required.
        expected: String,
        /// The solver id stored in the checkpoint.
        found: String,
    },
    /// The input is not a well-formed checkpoint JSON document.
    Malformed(String),
    /// A numeric field held a non-finite value (`NaN` or infinite);
    /// the payload names the offending field.
    NonFiniteValue(String),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedVersion(version) => write!(
                f,
                "unsupported checkpoint format version {version} (expected {FORMAT_VERSION})"
            ),
            Self::SolverMismatch { expected, found } => write!(
                f,
                "checkpoint solver mismatch: expected '{expected}', found '{found}'"
            ),
            Self::Malformed(message) => write!(f, "malformed checkpoint: {message}"),
            Self::NonFiniteValue(context) => {
                write!(f, "non-finite value in checkpoint field '{context}'")
            }
        }
    }
}

impl std::error::Error for CheckpointError {}

fn malformed(message: impl Into<String>) -> CheckpointError {
    CheckpointError::Malformed(message.into())
}

impl Checkpoint {
    /// Create a checkpoint at [`FORMAT_VERSION`] from its parts.
    pub fn new(
        solver_id: impl Into<String>,
        step: u64,
        time: f64,
        fields: Vec<(String, Vec<f64>)>,
        rng_state: u64,
        pending_events: Vec<PendingEvent>,
    ) -> Self {
        Self {
            format_version: FORMAT_VERSION,
            solver_id: solver_id.into(),
            step,
            time,
            fields,
            rng_state,
            pending_events,
        }
    }

    /// Serialize to the fixed-shape compact JSON document:
    ///
    /// ```text
    /// {"format_version":1,"solver_id":"...","step":3,"time":0.5,"fields":[["temp",[1.0,2.0]]],"rng_state":42,"pending_events":[{"time":1.0,"kind":"swap"}]}
    /// ```
    ///
    /// Floats are written with the Rust `Display` representation
    /// (shortest round-trip). Strings escape `"`, `\`, `\n`, `\r`,
    /// and `\t`; other control characters are written as `\uXXXX`.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"format_version\":");
        out.push_str(&self.format_version.to_string());
        out.push_str(",\"solver_id\":");
        escape_into(&mut out, &self.solver_id);
        out.push_str(",\"step\":");
        out.push_str(&self.step.to_string());
        out.push_str(",\"time\":");
        out.push_str(&self.time.to_string());
        out.push_str(",\"fields\":[");
        for (index, (name, values)) in self.fields.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            out.push('[');
            escape_into(&mut out, name);
            out.push_str(",[");
            for (value_index, value) in values.iter().enumerate() {
                if value_index > 0 {
                    out.push(',');
                }
                out.push_str(&value.to_string());
            }
            out.push_str("]]");
        }
        out.push_str("],\"rng_state\":");
        out.push_str(&self.rng_state.to_string());
        out.push_str(",\"pending_events\":[");
        for (index, event) in self.pending_events.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            out.push_str("{\"time\":");
            out.push_str(&event.time.to_string());
            out.push_str(",\"kind\":");
            escape_into(&mut out, &event.kind);
            out.push('}');
        }
        out.push_str("]}");
        out
    }

    /// Parse a checkpoint from JSON in the shape written by
    /// [`Checkpoint::to_json`]. JSON whitespace between tokens and
    /// object keys in any order are tolerated. Malformed input,
    /// missing or duplicate keys, and non-finite numbers (including
    /// `NaN`/`Infinity` tokens and numbers that overflow `f64`) are
    /// rejected; a `format_version` other than [`FORMAT_VERSION`]
    /// yields [`CheckpointError::UnsupportedVersion`].
    pub fn from_json(text: &str) -> Result<Self, CheckpointError> {
        let mut scanner = Scanner::new(text);
        scanner.expect(b'{', "checkpoint object")?;
        let mut format_version: Option<u32> = None;
        let mut solver_id: Option<String> = None;
        let mut step: Option<u64> = None;
        let mut time: Option<f64> = None;
        let mut fields: Option<Vec<(String, Vec<f64>)>> = None;
        let mut rng_state: Option<u64> = None;
        let mut pending_events: Option<Vec<PendingEvent>> = None;
        if !scanner.eat(b'}') {
            loop {
                let key = scanner.parse_string()?;
                scanner.expect(b':', "checkpoint object")?;
                match key.as_str() {
                    "format_version" => {
                        if format_version.is_some() {
                            return Err(malformed("duplicate key 'format_version'"));
                        }
                        format_version = Some(scanner.parse_u32("format_version")?);
                    }
                    "solver_id" => {
                        if solver_id.is_some() {
                            return Err(malformed("duplicate key 'solver_id'"));
                        }
                        solver_id = Some(scanner.parse_string()?);
                    }
                    "step" => {
                        if step.is_some() {
                            return Err(malformed("duplicate key 'step'"));
                        }
                        step = Some(scanner.parse_u64("step")?);
                    }
                    "time" => {
                        if time.is_some() {
                            return Err(malformed("duplicate key 'time'"));
                        }
                        time = Some(scanner.parse_f64("time")?);
                    }
                    "fields" => {
                        if fields.is_some() {
                            return Err(malformed("duplicate key 'fields'"));
                        }
                        fields = Some(scanner.parse_fields()?);
                    }
                    "rng_state" => {
                        if rng_state.is_some() {
                            return Err(malformed("duplicate key 'rng_state'"));
                        }
                        rng_state = Some(scanner.parse_u64("rng_state")?);
                    }
                    "pending_events" => {
                        if pending_events.is_some() {
                            return Err(malformed("duplicate key 'pending_events'"));
                        }
                        pending_events = Some(scanner.parse_pending_events()?);
                    }
                    other => {
                        return Err(malformed(format!("unknown key '{other}' in checkpoint")));
                    }
                }
                if scanner.eat(b',') {
                    continue;
                }
                if scanner.eat(b'}') {
                    break;
                }
                return Err(malformed("expected ',' or '}' in checkpoint object"));
            }
        }
        scanner.skip_ws();
        if scanner.pos != scanner.text.len() {
            return Err(malformed("trailing characters after checkpoint object"));
        }
        let format_version =
            format_version.ok_or_else(|| malformed("missing key 'format_version'"))?;
        let solver_id = solver_id.ok_or_else(|| malformed("missing key 'solver_id'"))?;
        let step = step.ok_or_else(|| malformed("missing key 'step'"))?;
        let time = time.ok_or_else(|| malformed("missing key 'time'"))?;
        let fields = fields.ok_or_else(|| malformed("missing key 'fields'"))?;
        let rng_state = rng_state.ok_or_else(|| malformed("missing key 'rng_state'"))?;
        let pending_events =
            pending_events.ok_or_else(|| malformed("missing key 'pending_events'"))?;
        if format_version != FORMAT_VERSION {
            return Err(CheckpointError::UnsupportedVersion(format_version));
        }
        Ok(Self {
            format_version,
            solver_id,
            step,
            time,
            fields,
            rng_state,
            pending_events,
        })
    }

    /// Check that this checkpoint can be resumed by `solver_id`: the
    /// format version must equal [`FORMAT_VERSION`] and the stored
    /// solver id must match.
    pub fn check_compatible(&self, solver_id: &str) -> Result<(), CheckpointError> {
        if self.format_version != FORMAT_VERSION {
            return Err(CheckpointError::UnsupportedVersion(self.format_version));
        }
        if self.solver_id != solver_id {
            return Err(CheckpointError::SolverMismatch {
                expected: solver_id.to_string(),
                found: self.solver_id.clone(),
            });
        }
        Ok(())
    }
}

/// Append `value` to `out` as a quoted JSON string, escaping `"`,
/// `\`, `\n`, `\r`, and `\t` by name and any other control
/// character as `\uXXXX`.
fn escape_into(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => {
                out.push('\\');
                out.push('"');
            }
            '\\' => {
                out.push('\\');
                out.push('\\');
            }
            '\n' => {
                out.push('\\');
                out.push('n');
            }
            '\r' => {
                out.push('\\');
                out.push('r');
            }
            '\t' => {
                out.push('\\');
                out.push('t');
            }
            c if c.is_control() => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Minimal scanner over the exact checkpoint JSON shape. Work is
/// byte-based; string contents are copied as bytes (the input is a
/// `&str`, and multi-byte UTF-8 sequences never contain bytes that
/// look like JSON punctuation) and validated as UTF-8 on completion.
struct Scanner<'a> {
    text: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Scanner<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            text,
            bytes: text.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.pos += 1;
        Some(byte)
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    /// Consume `expected` if it is next (after whitespace).
    fn eat(&mut self, expected: u8) -> bool {
        self.skip_ws();
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: u8, context: &str) -> Result<(), CheckpointError> {
        self.skip_ws();
        if self.bump() == Some(expected) {
            Ok(())
        } else {
            Err(malformed(format!(
                "expected '{}' in {context}",
                expected as char
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String, CheckpointError> {
        self.skip_ws();
        if self.bump() != Some(b'"') {
            return Err(malformed("expected string"));
        }
        let mut out: Vec<u8> = Vec::new();
        loop {
            let byte = self
                .bump()
                .ok_or_else(|| malformed("unterminated string"))?;
            match byte {
                b'"' => break,
                b'\\' => {
                    let escaped = self
                        .bump()
                        .ok_or_else(|| malformed("unterminated escape in string"))?;
                    match escaped {
                        b'"' | b'\\' | b'/' => out.push(escaped),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0c),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let ch = self.parse_unicode_escape()?;
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return Err(malformed("invalid escape in string")),
                    }
                }
                0x00..=0x1f => {
                    return Err(malformed("unescaped control character in string"));
                }
                _ => out.push(byte),
            }
        }
        String::from_utf8(out).map_err(|_| malformed("invalid UTF-8 in string"))
    }

    fn parse_hex4(&mut self) -> Result<u32, CheckpointError> {
        let mut value: u32 = 0;
        for _ in 0..4 {
            let byte = self
                .bump()
                .ok_or_else(|| malformed("unterminated unicode escape in string"))?;
            let digit = char::from(byte)
                .to_digit(16)
                .ok_or_else(|| malformed("invalid hex digit in unicode escape"))?;
            value = (value << 4) | digit;
        }
        Ok(value)
    }

    fn parse_unicode_escape(&mut self) -> Result<char, CheckpointError> {
        let first = self.parse_hex4()?;
        if (0xd800..=0xdbff).contains(&first) {
            if self.bump() != Some(b'\\') || self.bump() != Some(b'u') {
                return Err(malformed("unpaired high surrogate in string escape"));
            }
            let second = self.parse_hex4()?;
            if !(0xdc00..=0xdfff).contains(&second) {
                return Err(malformed("unpaired high surrogate in string escape"));
            }
            let combined = 0x1_0000 + ((first - 0xd800) << 10) + (second - 0xdc00);
            char::from_u32(combined).ok_or_else(|| malformed("invalid unicode escape in string"))
        } else if (0xdc00..=0xdfff).contains(&first) {
            Err(malformed("unpaired low surrogate in string escape"))
        } else {
            char::from_u32(first).ok_or_else(|| malformed("invalid unicode escape in string"))
        }
    }

    fn parse_f64(&mut self, context: &str) -> Result<f64, CheckpointError> {
        self.skip_ws();
        let start = self.pos;
        let starts_word = match self.peek() {
            Some(byte) if byte.is_ascii_alphabetic() => true,
            Some(b'+') | Some(b'-') => {
                matches!(self.peek_at(1), Some(byte) if byte.is_ascii_alphabetic())
            }
            _ => false,
        };
        if starts_word {
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(byte) if byte.is_ascii_alphabetic()) {
                self.pos += 1;
            }
            let word = &self.text[start..self.pos];
            let unsigned = word
                .strip_prefix('+')
                .or_else(|| word.strip_prefix('-'))
                .unwrap_or(word);
            if unsigned.eq_ignore_ascii_case("nan")
                || unsigned.eq_ignore_ascii_case("inf")
                || unsigned.eq_ignore_ascii_case("infinity")
            {
                return Err(CheckpointError::NonFiniteValue(context.to_string()));
            }
            return Err(malformed(format!("invalid number '{word}' for {context}")));
        }
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(byte) if byte.is_ascii_digit()) {
                    return Err(malformed(format!("leading zero in number for {context}")));
                }
            }
            Some(byte) if (b'1'..=b'9').contains(&byte) => {
                while matches!(self.peek(), Some(byte) if byte.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err(malformed(format!("expected number for {context}"))),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(byte) if byte.is_ascii_digit()) {
                return Err(malformed(format!(
                    "expected digit after '.' in number for {context}"
                )));
            }
            while matches!(self.peek(), Some(byte) if byte.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(byte) if byte.is_ascii_digit()) {
                return Err(malformed(format!(
                    "expected digit in exponent for {context}"
                )));
            }
            while matches!(self.peek(), Some(byte) if byte.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        let token = &self.text[start..self.pos];
        let value: f64 = token
            .parse()
            .map_err(|_| malformed(format!("invalid number '{token}' for {context}")))?;
        if !value.is_finite() {
            return Err(CheckpointError::NonFiniteValue(context.to_string()));
        }
        Ok(value)
    }

    fn parse_integer_token(&mut self, context: &str) -> Result<String, CheckpointError> {
        self.skip_ws();
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(byte) if byte.is_ascii_digit()) {
                    return Err(malformed(format!("leading zero in integer for {context}")));
                }
            }
            Some(byte) if (b'1'..=b'9').contains(&byte) => {
                while matches!(self.peek(), Some(byte) if byte.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err(malformed(format!("expected integer for {context}"))),
        }
        if matches!(self.peek(), Some(b'.') | Some(b'e') | Some(b'E')) {
            return Err(malformed(format!("expected integer for {context}")));
        }
        Ok(self.text[start..self.pos].to_string())
    }

    fn parse_u32(&mut self, context: &str) -> Result<u32, CheckpointError> {
        let token = self.parse_integer_token(context)?;
        token
            .parse::<u32>()
            .map_err(|_| malformed(format!("integer out of range for {context}: '{token}'")))
    }

    fn parse_u64(&mut self, context: &str) -> Result<u64, CheckpointError> {
        let token = self.parse_integer_token(context)?;
        token
            .parse::<u64>()
            .map_err(|_| malformed(format!("integer out of range for {context}: '{token}'")))
    }

    fn parse_fields(&mut self) -> Result<Vec<(String, Vec<f64>)>, CheckpointError> {
        self.expect(b'[', "fields")?;
        let mut fields: Vec<(String, Vec<f64>)> = Vec::new();
        if self.eat(b']') {
            return Ok(fields);
        }
        loop {
            self.expect(b'[', "field entry")?;
            let name = self.parse_string()?;
            self.expect(b',', "field entry")?;
            self.expect(b'[', "field values")?;
            let mut values: Vec<f64> = Vec::new();
            if !self.eat(b']') {
                loop {
                    let context = format!("fields[{name}][{}]", values.len());
                    values.push(self.parse_f64(&context)?);
                    self.skip_ws();
                    if self.eat(b',') {
                        continue;
                    }
                    if self.eat(b']') {
                        break;
                    }
                    return Err(malformed("expected ',' or ']' in field values"));
                }
            }
            fields.push((name, values));
            self.expect(b']', "field entry")?;
            if self.eat(b',') {
                continue;
            }
            if self.eat(b']') {
                break;
            }
            return Err(malformed("expected ',' or ']' in fields"));
        }
        Ok(fields)
    }

    fn parse_pending_events(&mut self) -> Result<Vec<PendingEvent>, CheckpointError> {
        self.expect(b'[', "pending_events")?;
        let mut events: Vec<PendingEvent> = Vec::new();
        if self.eat(b']') {
            return Ok(events);
        }
        loop {
            let index = events.len();
            events.push(self.parse_pending_event(index)?);
            if self.eat(b',') {
                continue;
            }
            if self.eat(b']') {
                break;
            }
            return Err(malformed("expected ',' or ']' in pending_events"));
        }
        Ok(events)
    }

    fn parse_pending_event(&mut self, index: usize) -> Result<PendingEvent, CheckpointError> {
        self.expect(b'{', "pending event")?;
        let mut time: Option<f64> = None;
        let mut kind: Option<String> = None;
        if !self.eat(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect(b':', "pending event")?;
                match key.as_str() {
                    "time" => {
                        if time.is_some() {
                            return Err(malformed(format!(
                                "duplicate key 'time' in pending_events[{index}]"
                            )));
                        }
                        let context = format!("pending_events[{index}].time");
                        time = Some(self.parse_f64(&context)?);
                    }
                    "kind" => {
                        if kind.is_some() {
                            return Err(malformed(format!(
                                "duplicate key 'kind' in pending_events[{index}]"
                            )));
                        }
                        kind = Some(self.parse_string()?);
                    }
                    other => {
                        return Err(malformed(format!(
                            "unknown key '{other}' in pending_events[{index}]"
                        )));
                    }
                }
                if self.eat(b',') {
                    continue;
                }
                if self.eat(b'}') {
                    break;
                }
                return Err(malformed("expected ',' or '}' in pending event"));
            }
        }
        let time = time
            .ok_or_else(|| malformed(format!("missing key 'time' in pending_events[{index}]")))?;
        let kind = kind
            .ok_or_else(|| malformed(format!("missing key 'kind' in pending_events[{index}]")))?;
        Ok(PendingEvent { time, kind })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Checkpoint {
        Checkpoint::new(
            "solver-a",
            3,
            0.5,
            vec![("temp".to_string(), vec![1.0, 2.0])],
            42,
            vec![PendingEvent {
                time: 1.0,
                kind: "swap".to_string(),
            }],
        )
    }

    #[test]
    fn round_trip_matches_spec_shape() {
        let checkpoint = sample();
        let json = checkpoint.to_json();
        assert_eq!(
            json,
            r#"{"format_version":1,"solver_id":"solver-a","step":3,"time":0.5,"fields":[["temp",[1,2]]],"rng_state":42,"pending_events":[{"time":1,"kind":"swap"}]}"#
        );
        assert_eq!(Checkpoint::from_json(&json), Ok(checkpoint));
    }

    #[test]
    fn parses_spec_example_with_spaces() {
        let text = r#"{
            "format_version" : 1 ,
            "solver_id" : "heat" ,
            "step" : 3 , "time" : 0.5 ,
            "fields" : [ [ "temp" , [ 1.0 , 2.0 ] ] ] ,
            "rng_state" : 42 ,
            "pending_events" : [ { "time" : 1.0 , "kind" : "swap" } ]
        }"#;
        let expected = Checkpoint::new(
            "heat",
            3,
            0.5,
            vec![("temp".to_string(), vec![1.0, 2.0])],
            42,
            vec![PendingEvent {
                time: 1.0,
                kind: "swap".to_string(),
            }],
        );
        assert_eq!(Checkpoint::from_json(text), Ok(expected));
    }

    #[test]
    fn round_trip_negative_and_exponent_floats() {
        let checkpoint = Checkpoint::new(
            "solver",
            7,
            -273.15,
            vec![(
                "vals".to_string(),
                vec![1e-10, -2.5e20, 0.0, -0.0, 123456.789, 5e-324],
            )],
            9,
            vec![PendingEvent {
                time: -1.5e-3,
                kind: "tick".to_string(),
            }],
        );
        assert_eq!(Checkpoint::from_json(&checkpoint.to_json()), Ok(checkpoint));
        let text = r#"{"format_version":1,"solver_id":"s","step":1,"time":1.5e-3,"fields":[],"rng_state":0,"pending_events":[]}"#;
        let expected = Checkpoint::new("s", 1, 1.5e-3, Vec::new(), 0, Vec::new());
        assert_eq!(Checkpoint::from_json(text), Ok(expected));
    }

    #[test]
    fn round_trip_special_characters() {
        let mut weird_name = String::new();
        weird_name.push_str("quo");
        weird_name.push('"');
        weird_name.push_str("te back");
        weird_name.push('\\');
        weird_name.push_str("slash new");
        weird_name.push('\n');
        weird_name.push_str("line tab");
        weird_name.push('\t');
        weird_name.push_str(" cr");
        weird_name.push('\r');
        weird_name.push_str(" ctrl");
        weird_name.push('\u{1}');
        weird_name.push_str(" unicode \u{e9}");
        let checkpoint = Checkpoint::new(
            r#"sol"ver\x"#,
            1,
            2.5,
            vec![(weird_name, vec![3.25])],
            7,
            vec![PendingEvent {
                time: 4.0,
                kind: "sw\ta\u{7}p".to_string(),
            }],
        );
        assert!(checkpoint.to_json().contains("\\u0001"));
        assert_eq!(Checkpoint::from_json(&checkpoint.to_json()), Ok(checkpoint));
    }

    #[test]
    fn parser_reverses_string_escapes() {
        let text = r#"{"format_version":1,"solver_id":"a\"b\\c\nd\t\u0001\u00e9","step":0,"time":0,"fields":[],"rng_state":0,"pending_events":[]}"#;
        let parsed = Checkpoint::from_json(text).unwrap();
        let mut expected = String::new();
        expected.push('a');
        expected.push('"');
        expected.push('b');
        expected.push('\\');
        expected.push('c');
        expected.push('\n');
        expected.push('d');
        expected.push('\t');
        expected.push('\u{1}');
        expected.push('\u{e9}');
        assert_eq!(parsed.solver_id, expected);
    }

    #[test]
    fn unsupported_version_is_rejected() {
        let text = r#"{"format_version":2,"solver_id":"s","step":0,"time":0,"fields":[],"rng_state":0,"pending_events":[]}"#;
        assert_eq!(
            Checkpoint::from_json(text),
            Err(CheckpointError::UnsupportedVersion(2))
        );
        let mut checkpoint = sample();
        checkpoint.format_version = 99;
        assert_eq!(
            checkpoint.check_compatible("solver-a"),
            Err(CheckpointError::UnsupportedVersion(99))
        );
    }

    #[test]
    fn malformed_inputs_are_rejected() {
        let cases = [
            "",
            "{",
            "[]",
            "{}",
            r#"{"format_version":1,"solver_id":"unterminated"#,
            r#"{"format_version":1,"solver_id":"s","step":0,"time":0,"fields":[],"rng_state":0,"pending_events":[]} trailing"#,
            r#"{"format_version":1,"solver_id":"s","step":0,"time":0,"fields":[],"rng_state":0}"#,
            r#"{"format_version":1,"solver_id":"s","step":0,"time":0,"fields":[],"rng_state":0,"pending_events":[],}"#,
            r#"{"format_version":1,"solver_id":"s","step":-1,"time":0,"fields":[],"rng_state":0,"pending_events":[]}"#,
            r#"{"format_version":1,"solver_id":"s","step":0,"time":0,"fields":[],"rng_state":0,"pending_events":[],"extra":1}"#,
            r#"{"format_version":1,"format_version":1,"solver_id":"s","step":0,"time":0,"fields":[],"rng_state":0,"pending_events":[]}"#,
            r#"{"format_version":1,"solver_id":"s","step":0,"time":0,"fields":[["f",[1,]]],"rng_state":0,"pending_events":[]}"#,
        ];
        for text in cases {
            assert!(
                matches!(
                    Checkpoint::from_json(text),
                    Err(CheckpointError::Malformed(_))
                ),
                "expected Malformed for {text:?}"
            );
        }
    }

    #[test]
    fn non_finite_values_are_rejected() {
        let template = r#"{"format_version":1,"solver_id":"s","step":0,"time":TIME,"fields":[],"rng_state":0,"pending_events":[]}"#;
        for token in ["NaN", "Infinity", "-Infinity", "inf", "1e999"] {
            let text = template.replace("TIME", token);
            assert!(
                matches!(
                    Checkpoint::from_json(&text),
                    Err(CheckpointError::NonFiniteValue(_))
                ),
                "expected NonFiniteValue for token {token}"
            );
        }
        let fields_text = r#"{"format_version":1,"solver_id":"s","step":0,"time":0,"fields":[["f",[1e999]]],"rng_state":0,"pending_events":[]}"#;
        assert!(matches!(
            Checkpoint::from_json(fields_text),
            Err(CheckpointError::NonFiniteValue(_))
        ));
        let event_text = r#"{"format_version":1,"solver_id":"s","step":0,"time":0,"fields":[],"rng_state":0,"pending_events":[{"time":-Infinity,"kind":"x"}]}"#;
        assert!(matches!(
            Checkpoint::from_json(event_text),
            Err(CheckpointError::NonFiniteValue(_))
        ));
    }

    #[test]
    fn solver_mismatch_is_reported() {
        let checkpoint = sample();
        assert_eq!(checkpoint.check_compatible("solver-a"), Ok(()));
        assert_eq!(
            checkpoint.check_compatible("other"),
            Err(CheckpointError::SolverMismatch {
                expected: "other".to_string(),
                found: "solver-a".to_string(),
            })
        );
    }

    #[test]
    fn empty_arrays_round_trip() {
        let checkpoint = Checkpoint::new("s", 0, 0.0, Vec::new(), 0, Vec::new());
        assert_eq!(Checkpoint::from_json(&checkpoint.to_json()), Ok(checkpoint));
    }

    #[test]
    fn error_display_and_std_error() {
        let error = CheckpointError::UnsupportedVersion(2);
        assert!(error.to_string().contains('2'));
        let as_std_error: &dyn std::error::Error = &error;
        assert!(as_std_error.to_string().contains("version"));
    }
}
