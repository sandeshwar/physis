//! Versioned material registry: a sorted, duplicate-free collection of
//! MaterialRecords with deterministic hand-rolled JSON round-trip.
//!
//! The workspace intentionally has no serde dependency, so encoding and
//! decoding use a small scanner in the style of the runtime checkpoint
//! module. to_json writes object keys in a fixed order (see the method
//! docs); from_json tolerates whitespace between tokens and object keys
//! in any order, but rejects unknown, missing, or duplicate keys,
//! malformed or non-finite numbers, and any format_version other than
//! REGISTRY_FORMAT_VERSION with a MaterialError.
//!
//! The format version remains 1. Property objects now also carry
//! temp_coeff2_per_k2, which the writer always emits. For backward
//! compatibility the parser accepts a missing temp_coeff2_per_k2 key
//! and defaults it to 0.0, so registries written before the quadratic
//! coefficient was added (which have no such key) still parse. The keys
//! source and temp_range_k ([min, max] in kelvin) of a property are
//! optional too, and are written only when the property has them, so
//! libraries that do not use them serialise as before. Every other
//! property key remains required.
//!
//! Units are canonicalised through `physis-core` when a library is built:
//! [`MaterialLibrary::new`] converts convertible non-SI property units
//! (for example `g/cm^3` to `kg/m^3`) and then validates each record, so a
//! parsed registry is always serialised back with canonical coherent-SI
//! units. Records whose units cannot be parsed, have the wrong dimension,
//! or are not physically admissible are rejected with
//! [`MaterialError::InvalidRecord`].

use crate::materials::{MaterialClass, MaterialError, MaterialRecord, Property, builtin_library};

/// The registry JSON format version written by to_json and required by
/// from_json.
pub const REGISTRY_FORMAT_VERSION: u32 = 1;

/// A validated, id-sorted collection of material records.
///
/// Construct through new (or builtin/from_json), which validates every
/// record and keeps materials sorted by id; direct field mutation can
/// break those invariants.
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialLibrary {
    /// Format version; REGISTRY_FORMAT_VERSION for built libraries.
    pub format_version: u32,
    /// Material records sorted by id, with no duplicate ids.
    pub materials: Vec<MaterialRecord>,
}

impl MaterialLibrary {
    /// Create a library at REGISTRY_FORMAT_VERSION from records: every
    /// record's property units are first canonicalised into coherent SI
    /// (see [`MaterialRecord::canonicalize_units`]), then every record is
    /// validated (including physical admissibility), records are sorted by
    /// id for determinism, and a duplicate id yields
    /// MaterialError::DuplicateId.
    pub fn new(mut materials: Vec<MaterialRecord>) -> Result<Self, MaterialError> {
        for record in &mut materials {
            record.canonicalize_units()?;
            record.validate()?;
        }
        materials.sort_by(|a, b| a.id.cmp(&b.id));
        for pair in materials.windows(2) {
            if pair[0].id == pair[1].id {
                return Err(MaterialError::DuplicateId(pair[0].id.clone()));
            }
        }
        Ok(Self {
            format_version: REGISTRY_FORMAT_VERSION,
            materials,
        })
    }

    /// The builtin material library (materials::builtin_library).
    pub fn builtin() -> Result<Self, MaterialError> {
        Self::new(builtin_library())
    }

    /// Look up a record by id; MaterialError::NotFound(id) if absent.
    pub fn get(&self, id: &str) -> Result<&MaterialRecord, MaterialError> {
        self.materials
            .iter()
            .find(|record| record.id == id)
            .ok_or_else(|| MaterialError::NotFound(id.to_string()))
    }

    /// All records of class, in id order.
    pub fn by_class(&self, class: MaterialClass) -> Vec<&MaterialRecord> {
        self.materials
            .iter()
            .filter(|record| record.class == class)
            .collect()
    }

    /// Material ids in sorted (library) order.
    pub fn ids(&self) -> Vec<&str> {
        self.materials
            .iter()
            .map(|record| record.id.as_str())
            .collect()
    }

    /// All records in id order (the stored slice).
    pub fn materials(&self) -> &[MaterialRecord] {
        &self.materials
    }

    /// Number of records in the library.
    pub fn len(&self) -> usize {
        self.materials.len()
    }

    /// Whether the library holds no records.
    pub fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }

    /// Serialize to the fixed-shape compact JSON document:
    ///
    /// {"format_version":1,"materials":[{"id":"...","name":"...","class":"metal","revision":1,"source":"...","properties":[{"name":"density","value":7850.0,"unit":"kg/m^3","uncertainty":0.0,"temp_coeff_per_k":0.0,"temp_coeff2_per_k2":0.0}],"min_temp_k":200.0,"max_temp_k":800.0,"min_pressure_pa":0.0,"max_pressure_pa":200000000.0,"constitutive":"...","notes":"..."}]}
    ///
    /// Keys are written in exactly that order, records in id order, and
    /// floats with the Rust Display representation (shortest round-trip
    /// digits, e.g. 7850.0 writes as 7850). Strings escape quote,
    /// backslash, newline, carriage return, and tab by name; any other
    /// control character is written as \uXXXX.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"format_version\":");
        out.push_str(&self.format_version.to_string());
        out.push_str(",\"materials\":[");
        for (index, record) in self.materials.iter().enumerate() {
            if index > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":");
            escape_into(&mut out, &record.id);
            out.push_str(",\"name\":");
            escape_into(&mut out, &record.name);
            out.push_str(",\"class\":");
            escape_into(&mut out, record.class.as_str());
            out.push_str(",\"revision\":");
            out.push_str(&record.revision.to_string());
            out.push_str(",\"source\":");
            escape_into(&mut out, &record.source);
            out.push_str(",\"properties\":[");
            for (property_index, property) in record.properties.iter().enumerate() {
                if property_index > 0 {
                    out.push(',');
                }
                out.push_str("{\"name\":");
                escape_into(&mut out, &property.name);
                out.push_str(",\"value\":");
                out.push_str(&property.value.to_string());
                out.push_str(",\"unit\":");
                escape_into(&mut out, &property.unit);
                out.push_str(",\"uncertainty\":");
                out.push_str(&property.uncertainty.to_string());
                out.push_str(",\"temp_coeff_per_k\":");
                out.push_str(&property.temp_coeff_per_k.to_string());
                if !property.source.is_empty() {
                    out.push_str(",\"source\":");
                    escape_into(&mut out, &property.source);
                }
                if let Some((min, max)) = property.temp_range_k {
                    out.push_str(&format!(",\"temp_range_k\":[{min},{max}]"));
                }
                out.push_str(",\"temp_coeff2_per_k2\":");
                out.push_str(&property.temp_coeff2_per_k2.to_string());
                out.push('}');
            }
            out.push_str("],\"min_temp_k\":");
            out.push_str(&record.min_temp_k.to_string());
            out.push_str(",\"max_temp_k\":");
            out.push_str(&record.max_temp_k.to_string());
            out.push_str(",\"min_pressure_pa\":");
            out.push_str(&record.min_pressure_pa.to_string());
            out.push_str(",\"max_pressure_pa\":");
            out.push_str(&record.max_pressure_pa.to_string());
            out.push_str(",\"constitutive\":");
            escape_into(&mut out, &record.constitutive);
            out.push_str(",\"notes\":");
            escape_into(&mut out, &record.notes);
            out.push('}');
        }
        out.push_str("]}");
        out
    }

    /// Parse a library from JSON in the shape written by to_json.
    ///
    /// JSON whitespace between tokens and object keys in any order are
    /// tolerated. A property may omit temp_coeff2_per_k2 (as in
    /// registries written before the quadratic coefficient existed), in
    /// which case it defaults to 0.0, and source and temp_range_k, which
    /// then stay unset. Unknown, missing (other than those keys), or
    /// duplicate keys, malformed or
    /// non-finite numbers, trailing characters, and unknown material
    /// classes are rejected with MaterialError::InvalidRecord; a
    /// format_version other than REGISTRY_FORMAT_VERSION yields
    /// MaterialError::UnsupportedFormat(version). Parsed records go
    /// through new, so validation and DuplicateId checks apply.
    pub fn from_json(text: &str) -> Result<Self, MaterialError> {
        let mut scanner = Scanner::new(text);
        scanner.expect(b'{', "material registry object")?;
        let mut format_version: Option<u32> = None;
        let mut materials: Option<Vec<MaterialRecord>> = None;
        if !scanner.eat(b'}') {
            loop {
                let key = scanner.parse_string()?;
                scanner.expect(b':', "material registry object")?;
                match key.as_str() {
                    "format_version" => {
                        if format_version.is_some() {
                            return Err(invalid("duplicate key 'format_version'"));
                        }
                        format_version = Some(scanner.parse_u32("format_version")?);
                    }
                    "materials" => {
                        if materials.is_some() {
                            return Err(invalid("duplicate key 'materials'"));
                        }
                        materials = Some(scanner.parse_materials()?);
                    }
                    other => {
                        return Err(invalid(format!(
                            "unknown key '{other}' in material registry"
                        )));
                    }
                }
                if scanner.eat(b',') {
                    continue;
                }
                if scanner.eat(b'}') {
                    break;
                }
                return Err(invalid("expected ',' or '}' in material registry object"));
            }
        }
        scanner.skip_ws();
        if scanner.pos != scanner.text.len() {
            return Err(invalid(
                "trailing characters after material registry object",
            ));
        }
        let format_version =
            format_version.ok_or_else(|| invalid("missing key 'format_version'"))?;
        let materials = materials.ok_or_else(|| invalid("missing key 'materials'"))?;
        if format_version != REGISTRY_FORMAT_VERSION {
            return Err(MaterialError::UnsupportedFormat(format_version));
        }
        Self::new(materials)
    }

    /// Increment the revision of the named record (a new version of
    /// that material) and return the new revision. Existing assignments
    /// pinned to the old revision become stale and are rejected by
    /// assignment validation. NotFound if absent.
    pub fn bump_revision(&mut self, id: &str) -> Result<u32, MaterialError> {
        let index = self
            .materials
            .iter()
            .position(|record| record.id == id)
            .ok_or_else(|| MaterialError::NotFound(id.to_string()))?;
        let record = &mut self.materials[index];
        record.revision = record.revision.checked_add(1).ok_or_else(|| {
            MaterialError::InvalidRecord(format!("revision overflow for material '{id}'"))
        })?;
        Ok(record.revision)
    }
}

fn invalid(message: impl Into<String>) -> MaterialError {
    MaterialError::InvalidRecord(message.into())
}

/// Append value to out as a quoted JSON string, escaping quote,
/// backslash, newline, carriage return, and tab by name and any other
/// control character as \uXXXX.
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

/// Minimal scanner over the registry JSON shape. Work is byte-based;
/// string contents are copied as bytes (the input is a &str, and
/// multi-byte UTF-8 sequences never contain bytes that look like JSON
/// punctuation) and validated as UTF-8 on completion.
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

    /// Consume expected if it is next (after whitespace).
    fn eat(&mut self, expected: u8) -> bool {
        self.skip_ws();
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: u8, context: &str) -> Result<(), MaterialError> {
        self.skip_ws();
        if self.bump() == Some(expected) {
            Ok(())
        } else {
            Err(invalid(format!(
                "expected '{}' in {context}",
                expected as char
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String, MaterialError> {
        self.skip_ws();
        if self.bump() != Some(b'"') {
            return Err(invalid("expected string"));
        }
        let mut out: Vec<u8> = Vec::new();
        loop {
            let byte = self.bump().ok_or_else(|| invalid("unterminated string"))?;
            match byte {
                b'"' => break,
                b'\\' => {
                    let escaped = self
                        .bump()
                        .ok_or_else(|| invalid("unterminated escape in string"))?;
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
                        _ => return Err(invalid("invalid escape in string")),
                    }
                }
                0x00..=0x1f => {
                    return Err(invalid("unescaped control character in string"));
                }
                _ => out.push(byte),
            }
        }
        String::from_utf8(out).map_err(|_| invalid("invalid UTF-8 in string"))
    }

    fn parse_hex4(&mut self) -> Result<u32, MaterialError> {
        let mut value: u32 = 0;
        for _ in 0..4 {
            let byte = self
                .bump()
                .ok_or_else(|| invalid("unterminated unicode escape in string"))?;
            let digit = char::from(byte)
                .to_digit(16)
                .ok_or_else(|| invalid("invalid hex digit in unicode escape"))?;
            value = (value << 4) | digit;
        }
        Ok(value)
    }

    fn parse_unicode_escape(&mut self) -> Result<char, MaterialError> {
        let first = self.parse_hex4()?;
        if (0xd800..=0xdbff).contains(&first) {
            if self.bump() != Some(b'\\') || self.bump() != Some(b'u') {
                return Err(invalid("unpaired high surrogate in string escape"));
            }
            let second = self.parse_hex4()?;
            if !(0xdc00..=0xdfff).contains(&second) {
                return Err(invalid("unpaired high surrogate in string escape"));
            }
            let combined = 0x1_0000 + ((first - 0xd800) << 10) + (second - 0xdc00);
            char::from_u32(combined).ok_or_else(|| invalid("invalid unicode escape in string"))
        } else if (0xdc00..=0xdfff).contains(&first) {
            Err(invalid("unpaired low surrogate in string escape"))
        } else {
            char::from_u32(first).ok_or_else(|| invalid("invalid unicode escape in string"))
        }
    }

    fn parse_f64(&mut self, context: &str) -> Result<f64, MaterialError> {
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
            return Err(invalid(format!("invalid number '{word}' for {context}")));
        }
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(byte) if byte.is_ascii_digit()) {
                    return Err(invalid(format!("leading zero in number for {context}")));
                }
            }
            Some(byte) if (b'1'..=b'9').contains(&byte) => {
                while matches!(self.peek(), Some(byte) if byte.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err(invalid(format!("expected number for {context}"))),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(byte) if byte.is_ascii_digit()) {
                return Err(invalid(format!(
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
                return Err(invalid(format!("expected digit in exponent for {context}")));
            }
            while matches!(self.peek(), Some(byte) if byte.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        let token = &self.text[start..self.pos];
        let value: f64 = token
            .parse()
            .map_err(|_| invalid(format!("invalid number '{token}' for {context}")))?;
        if !value.is_finite() {
            return Err(invalid(format!(
                "non-finite number '{token}' for {context}"
            )));
        }
        Ok(value)
    }

    fn parse_integer_token(&mut self, context: &str) -> Result<String, MaterialError> {
        self.skip_ws();
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(byte) if byte.is_ascii_digit()) {
                    return Err(invalid(format!("leading zero in integer for {context}")));
                }
            }
            Some(byte) if (b'1'..=b'9').contains(&byte) => {
                while matches!(self.peek(), Some(byte) if byte.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            _ => return Err(invalid(format!("expected integer for {context}"))),
        }
        if matches!(self.peek(), Some(b'.') | Some(b'e') | Some(b'E')) {
            return Err(invalid(format!("expected integer for {context}")));
        }
        Ok(self.text[start..self.pos].to_string())
    }

    fn parse_u32(&mut self, context: &str) -> Result<u32, MaterialError> {
        let token = self.parse_integer_token(context)?;
        token
            .parse::<u32>()
            .map_err(|_| invalid(format!("integer out of range for {context}: '{token}'")))
    }

    fn parse_materials(&mut self) -> Result<Vec<MaterialRecord>, MaterialError> {
        self.expect(b'[', "materials")?;
        let mut materials: Vec<MaterialRecord> = Vec::new();
        if self.eat(b']') {
            return Ok(materials);
        }
        loop {
            let index = materials.len();
            materials.push(self.parse_material(index)?);
            if self.eat(b',') {
                continue;
            }
            if self.eat(b']') {
                break;
            }
            return Err(invalid("expected ',' or ']' in materials"));
        }
        Ok(materials)
    }

    fn parse_material(&mut self, index: usize) -> Result<MaterialRecord, MaterialError> {
        let ctx = format!("materials[{index}]");
        self.expect(b'{', &ctx)?;
        let mut id: Option<String> = None;
        let mut name: Option<String> = None;
        let mut class: Option<MaterialClass> = None;
        let mut revision: Option<u32> = None;
        let mut source: Option<String> = None;
        let mut properties: Option<Vec<Property>> = None;
        let mut min_temp_k: Option<f64> = None;
        let mut max_temp_k: Option<f64> = None;
        let mut min_pressure_pa: Option<f64> = None;
        let mut max_pressure_pa: Option<f64> = None;
        let mut constitutive: Option<String> = None;
        let mut notes: Option<String> = None;
        if !self.eat(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect(b':', &ctx)?;
                match key.as_str() {
                    "id" => {
                        if id.is_some() {
                            return Err(invalid(format!("duplicate key 'id' in {ctx}")));
                        }
                        id = Some(self.parse_string()?);
                    }
                    "name" => {
                        if name.is_some() {
                            return Err(invalid(format!("duplicate key 'name' in {ctx}")));
                        }
                        name = Some(self.parse_string()?);
                    }
                    "class" => {
                        if class.is_some() {
                            return Err(invalid(format!("duplicate key 'class' in {ctx}")));
                        }
                        let label = self.parse_string()?;
                        class = Some(MaterialClass::from_label(&label).ok_or_else(|| {
                            invalid(format!("unknown material class '{label}' in {ctx}"))
                        })?);
                    }
                    "revision" => {
                        if revision.is_some() {
                            return Err(invalid(format!("duplicate key 'revision' in {ctx}")));
                        }
                        let context = format!("{ctx}.revision");
                        revision = Some(self.parse_u32(&context)?);
                    }
                    "source" => {
                        if source.is_some() {
                            return Err(invalid(format!("duplicate key 'source' in {ctx}")));
                        }
                        source = Some(self.parse_string()?);
                    }
                    "properties" => {
                        if properties.is_some() {
                            return Err(invalid(format!("duplicate key 'properties' in {ctx}")));
                        }
                        properties = Some(self.parse_properties(index)?);
                    }
                    "min_temp_k" => {
                        if min_temp_k.is_some() {
                            return Err(invalid(format!("duplicate key 'min_temp_k' in {ctx}")));
                        }
                        let context = format!("{ctx}.min_temp_k");
                        min_temp_k = Some(self.parse_f64(&context)?);
                    }
                    "max_temp_k" => {
                        if max_temp_k.is_some() {
                            return Err(invalid(format!("duplicate key 'max_temp_k' in {ctx}")));
                        }
                        let context = format!("{ctx}.max_temp_k");
                        max_temp_k = Some(self.parse_f64(&context)?);
                    }
                    "min_pressure_pa" => {
                        if min_pressure_pa.is_some() {
                            return Err(invalid(format!(
                                "duplicate key 'min_pressure_pa' in {ctx}"
                            )));
                        }
                        let context = format!("{ctx}.min_pressure_pa");
                        min_pressure_pa = Some(self.parse_f64(&context)?);
                    }
                    "max_pressure_pa" => {
                        if max_pressure_pa.is_some() {
                            return Err(invalid(format!(
                                "duplicate key 'max_pressure_pa' in {ctx}"
                            )));
                        }
                        let context = format!("{ctx}.max_pressure_pa");
                        max_pressure_pa = Some(self.parse_f64(&context)?);
                    }
                    "constitutive" => {
                        if constitutive.is_some() {
                            return Err(invalid(format!("duplicate key 'constitutive' in {ctx}")));
                        }
                        constitutive = Some(self.parse_string()?);
                    }
                    "notes" => {
                        if notes.is_some() {
                            return Err(invalid(format!("duplicate key 'notes' in {ctx}")));
                        }
                        notes = Some(self.parse_string()?);
                    }
                    other => {
                        return Err(invalid(format!("unknown key '{other}' in {ctx}")));
                    }
                }
                if self.eat(b',') {
                    continue;
                }
                if self.eat(b'}') {
                    break;
                }
                return Err(invalid(format!("expected ',' or '}}' in {ctx}")));
            }
        }
        let missing = |field: &str| invalid(format!("missing key '{field}' in {ctx}"));
        Ok(MaterialRecord {
            id: id.ok_or_else(|| missing("id"))?,
            name: name.ok_or_else(|| missing("name"))?,
            class: class.ok_or_else(|| missing("class"))?,
            revision: revision.ok_or_else(|| missing("revision"))?,
            source: source.ok_or_else(|| missing("source"))?,
            properties: properties.ok_or_else(|| missing("properties"))?,
            min_temp_k: min_temp_k.ok_or_else(|| missing("min_temp_k"))?,
            max_temp_k: max_temp_k.ok_or_else(|| missing("max_temp_k"))?,
            min_pressure_pa: min_pressure_pa.ok_or_else(|| missing("min_pressure_pa"))?,
            max_pressure_pa: max_pressure_pa.ok_or_else(|| missing("max_pressure_pa"))?,
            constitutive: constitutive.ok_or_else(|| missing("constitutive"))?,
            notes: notes.ok_or_else(|| missing("notes"))?,
        })
    }

    fn parse_properties(&mut self, material_index: usize) -> Result<Vec<Property>, MaterialError> {
        let ctx = format!("materials[{material_index}].properties");
        self.expect(b'[', &ctx)?;
        let mut properties: Vec<Property> = Vec::new();
        if self.eat(b']') {
            return Ok(properties);
        }
        loop {
            let index = properties.len();
            properties.push(self.parse_property(material_index, index)?);
            if self.eat(b',') {
                continue;
            }
            if self.eat(b']') {
                break;
            }
            return Err(invalid(format!("expected ',' or ']' in {ctx}")));
        }
        Ok(properties)
    }

    fn parse_property(
        &mut self,
        material_index: usize,
        property_index: usize,
    ) -> Result<Property, MaterialError> {
        let ctx = format!("materials[{material_index}].properties[{property_index}]");
        self.expect(b'{', &ctx)?;
        let mut name: Option<String> = None;
        let mut value: Option<f64> = None;
        let mut unit: Option<String> = None;
        let mut uncertainty: Option<f64> = None;
        let mut temp_coeff_per_k: Option<f64> = None;
        let mut temp_coeff2_per_k2: Option<f64> = None;
        let mut source: Option<String> = None;
        let mut temp_range_k: Option<(f64, f64)> = None;
        if !self.eat(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect(b':', &ctx)?;
                match key.as_str() {
                    "name" => {
                        if name.is_some() {
                            return Err(invalid(format!("duplicate key 'name' in {ctx}")));
                        }
                        name = Some(self.parse_string()?);
                    }
                    "value" => {
                        if value.is_some() {
                            return Err(invalid(format!("duplicate key 'value' in {ctx}")));
                        }
                        let context = format!("{ctx}.value");
                        value = Some(self.parse_f64(&context)?);
                    }
                    "unit" => {
                        if unit.is_some() {
                            return Err(invalid(format!("duplicate key 'unit' in {ctx}")));
                        }
                        unit = Some(self.parse_string()?);
                    }
                    "uncertainty" => {
                        if uncertainty.is_some() {
                            return Err(invalid(format!("duplicate key 'uncertainty' in {ctx}")));
                        }
                        let context = format!("{ctx}.uncertainty");
                        uncertainty = Some(self.parse_f64(&context)?);
                    }
                    "temp_coeff_per_k" => {
                        if temp_coeff_per_k.is_some() {
                            return Err(invalid(format!(
                                "duplicate key 'temp_coeff_per_k' in {ctx}"
                            )));
                        }
                        let context = format!("{ctx}.temp_coeff_per_k");
                        temp_coeff_per_k = Some(self.parse_f64(&context)?);
                    }
                    "temp_coeff2_per_k2" => {
                        if temp_coeff2_per_k2.is_some() {
                            return Err(invalid(format!(
                                "duplicate key 'temp_coeff2_per_k2' in {ctx}"
                            )));
                        }
                        let context = format!("{ctx}.temp_coeff2_per_k2");
                        temp_coeff2_per_k2 = Some(self.parse_f64(&context)?);
                    }
                    "source" => {
                        if source.is_some() {
                            return Err(invalid(format!("duplicate key 'source' in {ctx}")));
                        }
                        source = Some(self.parse_string()?);
                    }
                    "temp_range_k" => {
                        if temp_range_k.is_some() {
                            return Err(invalid(format!("duplicate key 'temp_range_k' in {ctx}")));
                        }
                        let context = format!("{ctx}.temp_range_k");
                        self.expect(b'[', &context)?;
                        let min = self.parse_f64(&context)?;
                        self.expect(b',', &context)?;
                        let max = self.parse_f64(&context)?;
                        self.expect(b']', &context)?;
                        temp_range_k = Some((min, max));
                    }
                    other => {
                        return Err(invalid(format!("unknown key '{other}' in {ctx}")));
                    }
                }
                if self.eat(b',') {
                    continue;
                }
                if self.eat(b'}') {
                    break;
                }
                return Err(invalid(format!("expected ',' or '}}' in {ctx}")));
            }
        }
        let missing = |field: &str| invalid(format!("missing key '{field}' in {ctx}"));
        Ok(Property {
            name: name.ok_or_else(|| missing("name"))?,
            value: value.ok_or_else(|| missing("value"))?,
            unit: unit.ok_or_else(|| missing("unit"))?,
            uncertainty: uncertainty.ok_or_else(|| missing("uncertainty"))?,
            temp_coeff_per_k: temp_coeff_per_k.ok_or_else(|| missing("temp_coeff_per_k"))?,
            // Backward compatibility: registries written before the
            // quadratic coefficient existed have no temp_coeff2_per_k2
            // key; default it to the linear-only model.
            temp_coeff2_per_k2: temp_coeff2_per_k2.unwrap_or(0.0),
            source: source.unwrap_or_default(),
            temp_range_k,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::materials::builtin_library;

    fn find_builtin(needle: &str) -> MaterialRecord {
        builtin_library()
            .into_iter()
            .find(|record| {
                record.id.contains(needle) || record.name.to_lowercase().contains(needle)
            })
            .unwrap_or_else(|| panic!("builtin record containing '{needle}'"))
    }

    fn steel_record() -> MaterialRecord {
        find_builtin("steel")
    }

    #[test]
    fn builtin_constructs_with_sorted_unique_ids() {
        let library = MaterialLibrary::builtin().expect("builtin library constructs");
        assert_eq!(library.format_version, REGISTRY_FORMAT_VERSION);
        assert!(!library.is_empty());
        assert_eq!(library.len(), library.materials().len());
        let ids = library.ids();
        assert_eq!(ids.len(), library.len());
        for pair in ids.windows(2) {
            assert!(pair[0] < pair[1], "ids not strictly sorted/unique: {ids:?}");
        }
        for record in library.materials() {
            assert_eq!(library.get(&record.id).expect("id resolves"), record);
        }
    }

    #[test]
    fn subset_round_trip_including_steel() {
        let steel = steel_record();
        let steel_id = steel.id.clone();
        let other = builtin_library()
            .into_iter()
            .find(|record| {
                record.id != steel_id
                    && (record.id.contains("alumin")
                        || record.name.to_lowercase().contains("alumin"))
            })
            .or_else(|| {
                builtin_library()
                    .into_iter()
                    .find(|record| record.id != steel_id)
            })
            .expect("a second builtin record");
        let original = MaterialLibrary::new(vec![steel, other]).expect("subset library constructs");
        let json = original.to_json();
        assert!(
            json.starts_with("{\"format_version\":1,\"materials\":["),
            "{json}"
        );
        assert!(json.contains("\"class\":\"metal\""), "{json}");
        assert_eq!(
            MaterialLibrary::from_json(&json).expect("round-trip parses"),
            original
        );
    }

    #[test]
    fn builtin_round_trip_is_exact_and_emits_quadratic_coeff() {
        let library = MaterialLibrary::builtin().expect("builtin library constructs");
        assert_eq!(library.len(), 21);
        let json = library.to_json();
        assert!(
            json.contains("\"temp_coeff2_per_k2\":0"),
            "writer emits temp_coeff2_per_k2: {json}"
        );
        // The two fitted density models carry nonzero quadratic coefficients.
        for (id, expected) in [
            ("water_liquid", -3.84810350310288e-6),
            ("dry_air", 1.59088751269915e-5),
        ] {
            let record = library.get(id).unwrap();
            assert_eq!(
                record.property("density").unwrap().temp_coeff2_per_k2,
                expected
            );
        }
        assert_eq!(
            MaterialLibrary::from_json(&json).expect("builtin round-trip parses"),
            library
        );
    }

    #[test]
    fn library_new_and_json_parse_canonicalize_convertible_units() {
        let steel = steel_record();
        let mut non_si = steel.clone();
        non_si.properties[0].value = 7.85;
        non_si.properties[0].unit = "g/cm^3".to_string();
        non_si.properties[0].uncertainty = 0.05;
        let library = MaterialLibrary::new(vec![non_si]).expect("convertible-unit library builds");
        let record = library.get(&steel.id).unwrap();
        assert_eq!(record.property("density").unwrap().unit, "kg/m^3");
        assert!((record.property("density").unwrap().value - 7850.0).abs() < 1e-9);
        assert!((record.property("density").unwrap().uncertainty - 50.0).abs() < 1e-9);

        // JSON path: start from canonical text, substitute a non-SI density
        // spelling, and confirm the parser canonicalises it back.
        let json = library.to_json();
        let density = record.property("density").unwrap();
        let needle = format!(
            "{{\"name\":\"density\",\"value\":{},\"unit\":\"kg/m^3\",\"uncertainty\":{},",
            density.value, density.uncertainty
        );
        assert!(json.contains(&needle), "{json}");
        let non_si_json = json.replace(
            &needle,
            r#"{"name":"density","value":7.85,"unit":"g/cm^3","uncertainty":0.05,"#,
        );
        let parsed = MaterialLibrary::from_json(&non_si_json).expect("non-SI registry parses");
        assert_eq!(parsed.get(&steel.id).unwrap(), record);
        let reserialised = parsed.to_json();
        assert!(
            reserialised.contains(r#""unit":"kg/m^3""#),
            "{reserialised}"
        );
        assert!(!reserialised.contains("g/cm^3"), "{reserialised}");
    }

    #[test]
    fn registry_and_library_reject_invalid_units_and_inadmissible_records() {
        let library = MaterialLibrary::new(vec![steel_record()]).expect("subset library");
        let json = library.to_json();
        for (from, to) in [
            (r#""unit":"kg/m^3""#, r#""unit":"kg per m^3""#),
            (r#""unit":"kg/m^3""#, r#""unit":"Pa""#),
            (r#""value":7850"#, r#""value":-7850"#),
        ] {
            let broken = json.replacen(from, to, 1);
            assert!(
                matches!(
                    MaterialLibrary::from_json(&broken),
                    Err(MaterialError::InvalidRecord(_))
                ),
                "expected InvalidRecord for {to}"
            );
        }
        let mut bad_unit = steel_record();
        bad_unit.properties[0].unit = "kg per m^3".to_string();
        assert!(matches!(
            MaterialLibrary::new(vec![bad_unit]),
            Err(MaterialError::InvalidRecord(_))
        ));
        let mut negative = steel_record();
        negative.properties[0].value = -1.0;
        assert!(matches!(
            MaterialLibrary::new(vec![negative]),
            Err(MaterialError::InvalidRecord(_))
        ));
    }

    #[test]
    fn missing_quadratic_coeff_defaults_to_zero_backward_compatible() {
        let mut records = builtin_library();
        records[0].properties[0].temp_coeff2_per_k2 = 1.0e-6;
        records[1].properties[0].temp_coeff2_per_k2 = -2.0e-6;
        let original =
            MaterialLibrary::new(records.clone()).expect("library with quadratic coeffs builds");
        let json = original.to_json();
        assert!(json.contains("\"temp_coeff2_per_k2\""), "{json}");
        // Textually remove every ,"temp_coeff2_per_k2":<value> entry
        // (it is the last key the writer emits in a property object, so
        // the value runs up to the closing brace), simulating a
        // registry written before the quadratic coefficient existed.
        let marker = ",\"temp_coeff2_per_k2\":";
        let mut stripped = json.clone();
        while let Some(start) = stripped.find(marker) {
            let after_marker = &stripped[start + marker.len()..];
            let end =
                start + marker.len() + after_marker.find('}').expect("property object closes");
            stripped.replace_range(start..end, "");
        }
        assert!(!stripped.contains("temp_coeff2_per_k2"), "{stripped}");
        let parsed = MaterialLibrary::from_json(&stripped)
            .expect("pre-quadratic-coefficient registry parses");
        let mut expected_records = records;
        for record in &mut expected_records {
            for property in &mut record.properties {
                property.temp_coeff2_per_k2 = 0.0;
            }
        }
        let expected =
            MaterialLibrary::new(expected_records).expect("zeroed-coefficient library builds");
        assert_eq!(parsed, expected);
        assert_ne!(parsed, original);
    }

    #[test]
    fn property_source_and_range_are_optional_and_round_trip() {
        let steel = steel_record();
        let library = MaterialLibrary::new(vec![steel.clone()]).expect("steel library builds");
        let json = library.to_json();
        assert!(json.contains("\"temp_range_k\":[283.15,303.15]"), "{json}");
        assert_eq!(MaterialLibrary::from_json(&json).unwrap(), library);

        // Without them the keys are not written at all.
        let mut plain = steel;
        for property in &mut plain.properties {
            property.source = String::new();
            property.temp_range_k = None;
        }
        let plain = MaterialLibrary::new(vec![plain]).expect("plain library builds");
        let plain_json = plain.to_json();
        assert!(!plain_json.contains("temp_range_k"), "{plain_json}");
        assert_eq!(plain_json.matches("\"source\"").count(), 1);
        assert_eq!(MaterialLibrary::from_json(&plain_json).unwrap(), plain);

        for (from, to) in [
            ("[283.15,303.15]", "[303.15,283.15]"),
            ("[283.15,303.15]", "[283.15]"),
            (
                "[283.15,303.15]",
                "[283.15,303.15],\"temp_range_k\":[283.15,303.15]",
            ),
            ("[283.15,303.15]", "[283.15,303.15],\"source\":\"twice\""),
        ] {
            let broken = json.replacen(from, to, 1);
            assert_ne!(broken, json);
            assert!(
                matches!(
                    MaterialLibrary::from_json(&broken),
                    Err(MaterialError::InvalidRecord(_))
                ),
                "accepted {to}"
            );
        }
    }

    #[test]
    fn unsupported_format_version_99_rejected() {
        let library =
            MaterialLibrary::new(vec![steel_record()]).expect("subset library constructs");
        let json = library
            .to_json()
            .replace("\"format_version\":1", "\"format_version\":99");
        assert!(json.contains("\"format_version\":99"), "{json}");
        match MaterialLibrary::from_json(&json) {
            Err(MaterialError::UnsupportedFormat(99)) => {}
            other => panic!("expected UnsupportedFormat(99), got {other:?}"),
        }
    }

    #[test]
    fn duplicate_id_rejected() {
        let record = steel_record();
        let id = record.id.clone();
        match MaterialLibrary::new(vec![record.clone(), record]) {
            Err(MaterialError::DuplicateId(found)) => assert_eq!(found, id),
            other => panic!("expected DuplicateId, got {other:?}"),
        }
    }

    #[test]
    fn bump_revision_increments_and_reports_missing() {
        let steel = steel_record();
        let original_revision = steel.revision;
        let steel_id = steel.id.clone();
        let mut library = MaterialLibrary::new(vec![steel]).expect("subset library constructs");
        assert_eq!(
            library.bump_revision(&steel_id).expect("bump succeeds"),
            original_revision + 1
        );
        assert_eq!(
            library.get(&steel_id).expect("record resolves").revision,
            original_revision + 1
        );
        assert_eq!(
            library
                .bump_revision(&steel_id)
                .expect("second bump succeeds"),
            original_revision + 2
        );
        match library.bump_revision("materials-registry-missing-id") {
            Err(MaterialError::NotFound(found)) => {
                assert_eq!(found, "materials-registry-missing-id")
            }
            other => panic!("expected NotFound, got {other:?}"),
        }
    }

    #[test]
    fn by_class_metal_contains_steel_and_aluminium() {
        let library = MaterialLibrary::builtin().expect("builtin library constructs");
        let metals = library.by_class(MaterialClass::Metal);
        assert!(!metals.is_empty());
        assert!(
            metals.iter().any(|record| record.id.contains("steel")
                || record.name.to_lowercase().contains("steel")),
            "no steel among metals"
        );
        assert!(
            metals.iter().any(|record| record.id.contains("alumin")
                || record.name.to_lowercase().contains("alumin")),
            "no aluminium/aluminum among metals"
        );
        assert!(
            metals
                .iter()
                .all(|record| record.class == MaterialClass::Metal)
        );
    }

    #[test]
    fn string_escape_round_trip() {
        let mut record = steel_record();
        record.name = "Steel \"special\" \\ alloy\n\t\u{1}é".to_string();
        record.source = "src\\test \"x\"".to_string();
        record.notes = "quote \" backslash \\ newline\n control \u{2}".to_string();
        let library = MaterialLibrary::new(vec![record]).expect("escaped library constructs");
        let json = library.to_json();
        assert!(json.contains("\\\""), "quote escaped in {json}");
        assert!(json.contains("\\\\"), "backslash escaped in {json}");
        assert!(json.contains("\\u0001"), "control escaped in {json}");
        let parsed = MaterialLibrary::from_json(&json).expect("escaped json parses");
        assert_eq!(parsed, library);
        let restored = parsed.materials()[0].clone();
        assert_eq!(restored.name, "Steel \"special\" \\ alloy\n\t\u{1}é");
    }

    #[test]
    fn unknown_key_rejected_as_invalid_record() {
        let library =
            MaterialLibrary::new(vec![steel_record()]).expect("subset library constructs");
        let json = library.to_json().replace("\"notes\":", "\"bogus\":");
        assert!(matches!(
            MaterialLibrary::from_json(&json),
            Err(MaterialError::InvalidRecord(_))
        ));
    }

    #[test]
    fn get_missing_is_not_found() {
        let library = MaterialLibrary::builtin().expect("builtin library constructs");
        match library.get("materials-registry-missing-id") {
            Err(MaterialError::NotFound(found)) => {
                assert_eq!(found, "materials-registry-missing-id")
            }
            other => panic!("expected NotFound, got {other:?}"),
        }
    }
}
