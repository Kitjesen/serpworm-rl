//! Minimal zero-dependency RFC-8259 JSON parser for `.swb` metadata headers.

use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_object(&self) -> Result<&BTreeMap<String, JsonValue>, String> {
        match self {
            JsonValue::Object(m) => Ok(m),
            _ => Err("expected JSON object".to_string()),
        }
    }

    pub fn as_array(&self) -> Result<&[JsonValue], String> {
        match self {
            JsonValue::Array(v) => Ok(v),
            _ => Err("expected JSON array".to_string()),
        }
    }

    pub fn as_str(&self) -> Result<&str, String> {
        match self {
            JsonValue::String(s) => Ok(s),
            _ => Err("expected JSON string".to_string()),
        }
    }

    pub fn as_f64(&self) -> Result<f64, String> {
        match self {
            JsonValue::Number(v) => Ok(*v),
            _ => Err("expected JSON number".to_string()),
        }
    }

    pub fn as_usize(&self) -> Result<usize, String> {
        let v = self.as_f64()?;
        if !v.is_finite() || v < 0.0 || v.fract() != 0.0 {
            return Err(format!("expected non-negative integer, got {v}"));
        }
        Ok(v as usize)
    }

    pub fn as_bool(&self) -> Result<bool, String> {
        match self {
            JsonValue::Bool(b) => Ok(*b),
            _ => Err("expected JSON bool".to_string()),
        }
    }

    pub fn get(&self, key: &str) -> Result<&JsonValue, String> {
        self.as_object()?
            .get(key)
            .ok_or_else(|| format!("missing JSON key '{key}'"))
    }

    pub fn get_opt(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(m) => m.get(key),
            _ => None,
        }
    }

    pub fn get_str(&self, key: &str) -> Result<&str, String> {
        self.get(key)?.as_str()
    }

    pub fn get_f64(&self, key: &str) -> Result<f64, String> {
        self.get(key)?.as_f64()
    }

    pub fn get_f64_or(&self, key: &str, default: f64) -> f64 {
        self.get_opt(key).and_then(|v| v.as_f64().ok()).unwrap_or(default)
    }

    pub fn get_usize(&self, key: &str) -> Result<usize, String> {
        self.get(key)?.as_usize()
    }

    pub fn get_usize_or(&self, key: &str, default: usize) -> usize {
        self.get_opt(key).and_then(|v| v.as_usize().ok()).unwrap_or(default)
    }

    pub fn get_bool(&self, key: &str) -> Result<bool, String> {
        self.get(key)?.as_bool()
    }

    pub fn get_bool_or(&self, key: &str, default: bool) -> bool {
        self.get_opt(key).and_then(|v| v.as_bool().ok()).unwrap_or(default)
    }

    pub fn get_f64_vec(&self, key: &str) -> Result<Vec<f64>, String> {
        let arr = self.get(key)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(item.as_f64()?);
        }
        Ok(out)
    }

    pub fn get_usize_vec(&self, key: &str) -> Result<Vec<usize>, String> {
        let arr = self.get(key)?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for item in arr {
            out.push(item.as_usize()?);
        }
        Ok(out)
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b't') => {
                self.expect_lit(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.expect_lit(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'n') => {
                self.expect_lit(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(c) => Err(format!("unexpected JSON byte '{}' at offset {}", c as char, self.pos)),
            None => Err("unexpected EOF while parsing JSON".to_string()),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.bytes.len() >= self.pos + lit.len() && &self.bytes[self.pos..self.pos + lit.len()] == lit {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("invalid JSON literal at offset {}", self.pos))
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.bump(); // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.bump();
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("expected object key string at offset {}", self.pos));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bump() != Some(b':') {
                return Err(format!("expected ':' after key '{key}' at offset {}", self.pos));
            }
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b'}') => break,
                _ => return Err(format!("expected ',' or '}}' in JSON object at offset {}", self.pos)),
            }
        }
        Ok(JsonValue::Object(map))
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.bump(); // '['
        let mut arr = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.bump();
            return Ok(JsonValue::Array(arr));
        }
        loop {
            let val = self.parse_value()?;
            arr.push(val);
            self.skip_ws();
            match self.bump() {
                Some(b',') => continue,
                Some(b']') => break,
                _ => return Err(format!("expected ',' or ']' in JSON array at offset {}", self.pos)),
            }
        }
        Ok(JsonValue::Array(arr))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.bump(); // '"'
        let mut out = String::new();
        while let Some(b) = self.bump() {
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = self.bump().ok_or_else(|| "truncated string escape".to_string())?;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            if self.pos + 4 > self.bytes.len() {
                                return Err("truncated \\uXXXX escape".to_string());
                            }
                            let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                                .map_err(|e| e.to_string())?;
                            let code = u32::from_str_radix(hex, 16)
                                .map_err(|_| format!("invalid \\u escape '{hex}'"))?;
                            self.pos += 4;
                            let ch = char::from_u32(code).unwrap_or('\u{FFFD}');
                            out.push(ch);
                        }
                        other => return Err(format!("invalid escape '\\{}'", other as char)),
                    }
                }
                c if c < 0x80 => out.push(c as char),
                _ => {
                    // Multi-byte UTF-8 sequence
                    let start = self.pos - 1;
                    let s = std::str::from_utf8(&self.bytes[start..])
                        .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                    let ch = s.chars().next().ok_or_else(|| "invalid UTF-8 char".to_string())?;
                    out.push(ch);
                    self.pos = start + ch.len_utf8();
                }
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b'0'..=b'9') = self.peek() {
            self.pos += 1;
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
        let val: f64 = slice
            .parse()
            .map_err(|_| format!("invalid JSON number '{slice}' at offset {start}"))?;
        if !val.is_finite() {
            return Err(format!("non-finite JSON number '{slice}' at offset {start}"));
        }
        Ok(JsonValue::Number(val))
    }
}

pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let mut p = Parser::new(input);
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing bytes in JSON at offset {}", p.pos));
    }
    Ok(val)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_nested_json() {
        let s = r#"{"a": 1, "b": -2.5e-3, "c": [true, false, null, "hi\n\"x\""], "d": {"k": 42}}"#;
        let v = parse_json(s).unwrap();
        assert_eq!(v.get_usize("a").unwrap(), 1);
        assert!((v.get_f64("b").unwrap() + 0.0025).abs() < 1e-12);
        let arr = v.get("c").unwrap().as_array().unwrap();
        assert!(arr[0].as_bool().unwrap());
        assert_eq!(arr[3].as_str().unwrap(), "hi\n\"x\"");
        assert_eq!(v.get("d").unwrap().get_usize("k").unwrap(), 42);
    }
}
