//! Small S-expression parser shared by reduction conversion and C codegen.

use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Sexp {
    Atom(String),
    List(Vec<Sexp>),
}

impl Sexp {
    pub fn atom(&self) -> Option<&str> {
        match self {
            Self::Atom(s) => Some(s),
            Self::List(_) => None,
        }
    }

    pub fn list(&self) -> Option<&[Sexp]> {
        match self {
            Self::Atom(_) => None,
            Self::List(xs) => Some(xs),
        }
    }
}

impl fmt::Display for Sexp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Atom(s) => f.write_str(s),
            Self::List(xs) => {
                f.write_str("(")?;
                for (idx, x) in xs.iter().enumerate() {
                    if idx != 0 {
                        f.write_str(" ")?;
                    }
                    write!(f, "{x}")?;
                }
                f.write_str(")")
            }
        }
    }
}

pub fn atom(s: impl Into<String>) -> Sexp {
    Sexp::Atom(s.into())
}

pub fn list(xs: impl Into<Vec<Sexp>>) -> Sexp {
    Sexp::List(xs.into())
}

pub fn parse(input: &str) -> Result<Sexp, String> {
    let mut parser = Parser {
        input,
        pos: 0,
        bytes: input.as_bytes(),
    };
    let expr = parser.parse_expr()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!("trailing input at byte {}", parser.pos));
    }
    Ok(expr)
}

struct Parser<'a> {
    input: &'a str,
    pos: usize,
    bytes: &'a [u8],
}

impl Parser<'_> {
    fn parse_expr(&mut self) -> Result<Sexp, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'(') => self.parse_list(),
            Some(b'"') => self.parse_quoted_atom(),
            Some(_) => self.parse_atom(),
            None => Err("unexpected end of input".to_string()),
        }
    }

    fn parse_list(&mut self) -> Result<Sexp, String> {
        self.expect(b'(')?;
        let mut xs = Vec::new();
        loop {
            self.skip_ws();
            match self.peek() {
                Some(b')') => {
                    self.pos += 1;
                    return Ok(Sexp::List(xs));
                }
                Some(_) => xs.push(self.parse_expr()?),
                None => return Err("unterminated list".to_string()),
            }
        }
    }

    fn parse_quoted_atom(&mut self) -> Result<Sexp, String> {
        let start = self.pos;
        self.pos += 1;
        while let Some(b) = self.peek() {
            self.pos += 1;
            if b == b'"' {
                return Ok(Sexp::Atom(self.input[start..self.pos].to_string()));
            }
            if b == b'\\' {
                if self.peek().is_none() {
                    return Err("unterminated quoted atom".to_string());
                }
                self.pos += 1;
            }
        }
        Err("unterminated quoted atom".to_string())
    }

    fn parse_atom(&mut self) -> Result<Sexp, String> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if matches!(b, b'(' | b')' | b' ' | b'\t' | b'\n' | b'\r') {
                break;
            }
            self.pos += 1;
        }
        if start == self.pos {
            return Err(format!("expected atom at byte {}", self.pos));
        }
        Ok(Sexp::Atom(self.input[start..self.pos].to_string()))
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, expected: u8) -> Result<(), String> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(b) => Err(format!(
                "expected {:?} at byte {}, got {:?}",
                expected as char, self.pos, b as char
            )),
            None => Err(format!("expected {:?} at end of input", expected as char)),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nested_lists_and_quoted_atoms() {
        let sexp = parse("(Rat (bigrat (from-string \"5\") (bigint 1)))").unwrap();
        assert_eq!(
            sexp.to_string(),
            "(Rat (bigrat (from-string \"5\") (bigint 1)))"
        );
    }
}
