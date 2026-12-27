//! Parameters of the built-in animation presets: a preset declares knobs (`duration`,
//! `intensity`, `direction`…) under `params`, and uses them in its values as small formulas.
//!
//! * A string value that starts with `=` is a formula giving a number: `"=duration * 0.5"`.
//!   It can use the preset's numeric parameters, `dx`/`dy` (the unit vector of a `direction`
//!   parameter), `<name>Index` (position of a choice parameter's value in its options),
//!   `compW`/`compH`, the operators `+ - * /`, parentheses and `min`, `max`, `abs`, `sin`,
//!   `cos` (degrees), `clamp(x, lo, hi)`.
//! * `${name}` or `${formula}` inside any other string (an expression's text) is replaced by
//!   the number.
//!
//! Everything else is left as written, so a preset without parameters reads as before.

use std::collections::BTreeMap;

use serde_json::{Map, Value, json};

/// The numbers a preset's formulas can read.
pub(super) type Env = BTreeMap<String, f64>;

/// Deepest nesting of a preset's JSON that is resolved.
const MAX_DEPTH: usize = 32;

/// The environment for one application: the preset's declared `params` with `given` over
/// their defaults. Also returns the resolved parameters as JSON, for the command's result.
/// Unknown names, values outside a choice's options and non-numbers are errors that name what
/// is accepted.
pub(super) fn environment(declared: Option<&Value>, given: Option<&Value>, comp: [f64; 2]) -> Result<(Env, Value), String> {
    let empty = Map::new();
    let declared = declared.and_then(Value::as_object).unwrap_or(&empty);
    let given = match given {
        None | Some(Value::Null) => &empty,
        Some(Value::Object(o)) => o,
        Some(_) => return Err("`params` must be an object".into()),
    };
    if let Some(unknown) = given.keys().find(|k| !declared.contains_key(*k)) {
        let known: Vec<&str> = declared.keys().map(String::as_str).collect();
        return Err(if known.is_empty() { format!("this preset has no parameter `{unknown}` (it has none)") } else { format!("this preset has no parameter `{unknown}`: {}", known.join(", ")) });
    }
    let mut env = Env::from([("compW".to_string(), comp[0]), ("compH".to_string(), comp[1])]);
    let mut resolved = Map::new();
    for (name, spec) in declared {
        let default = spec.get("default").unwrap_or(&Value::Null);
        let v = given.get(name).filter(|v| !v.is_null()).unwrap_or(default);
        if let Some(options) = spec.get("options").and_then(Value::as_array) {
            let i = options.iter().position(|o| o == v).ok_or_else(|| {
                let list: Vec<String> = options.iter().map(|o| o.as_str().map_or_else(|| o.to_string(), str::to_string)).collect();
                format!("`{name}` must be one of: {}", list.join(", "))
            })?;
            env.insert(format!("{name}Index"), i as f64);
            if let Some((dx, dy)) = v.as_str().and_then(direction) {
                env.insert("dx".into(), dx);
                env.insert("dy".into(), dy);
            }
            resolved.insert(name.clone(), v.clone());
            continue;
        }
        let x = v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| format!("`{name}` must be a number"))?;
        let lo = spec.get("min").and_then(Value::as_f64).unwrap_or(f64::MIN);
        let hi = spec.get("max").and_then(Value::as_f64).unwrap_or(f64::MAX);
        let x = if lo <= hi { x.clamp(lo, hi) } else { x };
        env.insert(name.clone(), x);
        resolved.insert(name.clone(), json!(x));
    }
    Ok((env, Value::Object(resolved)))
}

/// Unit vector of a named direction, in comp space (Y down).
fn direction(name: &str) -> Option<(f64, f64)> {
    Some(match name {
        "left" => (-1.0, 0.0),
        "right" => (1.0, 0.0),
        "up" => (0.0, -1.0),
        "down" => (0.0, 1.0),
        _ => return None,
    })
}

/// `v` with every formula and `${…}` replaced by its number.
pub(super) fn resolve(v: &Value, env: &Env) -> Result<Value, String> {
    resolve_at(v, env, 0)
}

fn resolve_at(v: &Value, env: &Env, depth: usize) -> Result<Value, String> {
    if depth > MAX_DEPTH {
        return Err("preset is nested too deeply".into());
    }
    Ok(match v {
        Value::String(s) => match s.strip_prefix('=') {
            Some(formula) => json!(eval(formula, env)?),
            None if s.contains("${") => Value::String(interpolate(s, env)?),
            None => v.clone(),
        },
        Value::Array(a) => Value::Array(a.iter().map(|x| resolve_at(x, env, depth + 1)).collect::<Result<_, _>>()?),
        Value::Object(o) => Value::Object(o.iter().map(|(k, x)| Ok((k.clone(), resolve_at(x, env, depth + 1)?))).collect::<Result<_, String>>()?),
        _ => v.clone(),
    })
}

fn interpolate(s: &str, env: &Env) -> Result<String, String> {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find("${") {
        out.push_str(&rest[..i]);
        let after = &rest[i + 2..];
        let end = after.find('}').ok_or_else(|| format!("unclosed `${{` in `{s}`"))?;
        out.push_str(&number_text(eval(&after[..end], env)?));
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// A number as expression text: no exponent form surprises, no trailing noise.
fn number_text(x: f64) -> String {
    let r = (x * 1e6).round() / 1e6;
    if r == r.trunc() && r.abs() < 1e15 { format!("{r:.0}") } else { format!("{r}") }
}

/// Value of a formula.
pub(super) fn eval(text: &str, env: &Env) -> Result<f64, String> {
    let mut p = Parser { src: text.as_bytes(), pos: 0, env, depth: 0 };
    let v = p.sum().and_then(|v| {
        p.space();
        if p.pos == p.src.len() { Ok(v) } else { Err(format!("unexpected `{}`", &text[p.pos..])) }
    });
    match v {
        Ok(x) if x.is_finite() => Ok(x),
        Ok(_) => Err(format!("formula `{text}` does not give a finite number")),
        Err(e) => Err(format!("formula `{text}`: {e}")),
    }
}

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
    env: &'a Env,
    depth: usize,
}

impl Parser<'_> {
    fn space(&mut self) {
        while self.src.get(self.pos).is_some_and(u8::is_ascii_whitespace) {
            self.pos += 1;
        }
    }
    fn eat(&mut self, c: u8) -> bool {
        self.space();
        let hit = self.src.get(self.pos) == Some(&c);
        if hit {
            self.pos += 1;
        }
        hit
    }
    fn sum(&mut self) -> Result<f64, String> {
        let mut v = self.product()?;
        loop {
            if self.eat(b'+') {
                v += self.product()?;
            } else if self.eat(b'-') {
                v -= self.product()?;
            } else {
                return Ok(v);
            }
        }
    }
    fn product(&mut self) -> Result<f64, String> {
        let mut v = self.unary()?;
        loop {
            if self.eat(b'*') {
                v *= self.unary()?;
            } else if self.eat(b'/') {
                v /= self.unary()?;
            } else {
                return Ok(v);
            }
        }
    }
    fn unary(&mut self) -> Result<f64, String> {
        self.depth += 1;
        if self.depth > 64 {
            return Err("nested too deeply".into());
        }
        let v = if self.eat(b'-') { self.unary().map(|v| -v) } else { self.atom() };
        self.depth -= 1;
        v
    }
    fn atom(&mut self) -> Result<f64, String> {
        self.space();
        if self.eat(b'(') {
            let v = self.sum()?;
            return if self.eat(b')') { Ok(v) } else { Err("missing `)`".into()) };
        }
        let start = self.pos;
        let word = |c: &u8| c.is_ascii_alphanumeric() || *c == b'_' || *c == b'.';
        while self.src.get(self.pos).is_some_and(word) {
            self.pos += 1;
        }
        let token = std::str::from_utf8(&self.src[start..self.pos]).unwrap_or_default();
        if token.is_empty() {
            return Err("a number or a parameter name is missing".into());
        }
        if token.as_bytes()[0].is_ascii_digit() || token.starts_with('.') {
            return token.parse().map_err(|_| format!("`{token}` is not a number"));
        }
        if self.eat(b'(') {
            return self.call(token);
        }
        self.env.get(token).copied().ok_or_else(|| format!("no parameter `{token}`"))
    }
    fn call(&mut self, name: &str) -> Result<f64, String> {
        let mut args = Vec::new();
        if !self.eat(b')') {
            loop {
                args.push(self.sum()?);
                if self.eat(b')') {
                    break;
                }
                if !self.eat(b',') || args.len() >= 8 {
                    return Err(format!("bad arguments to `{name}`"));
                }
            }
        }
        Ok(match (name, args.as_slice()) {
            ("min", [a, b]) => a.min(*b),
            ("max", [a, b]) => a.max(*b),
            ("abs", [a]) => a.abs(),
            ("sin", [a]) => a.to_radians().sin(),
            ("cos", [a]) => a.to_radians().cos(),
            ("clamp", [x, lo, hi]) if lo <= hi => x.clamp(*lo, *hi),
            _ => return Err(format!("no function `{name}` with {} argument(s)", args.len())),
        })
    }
}

/// Play a resolved preset backwards: every `keys` list keeps its values but mirrors its times
/// around the preset's longest key time, so an "in" animation becomes its "out".
pub(super) fn reverse_keys(preset: &mut Value) {
    let mut longest = 0.0_f64;
    visit_keys(preset, 0, &mut |list| {
        for k in list.iter() {
            longest = longest.max(k.get(0).and_then(Value::as_f64).unwrap_or(0.0));
        }
    });
    visit_keys(preset, 0, &mut |list| {
        for k in list.iter_mut() {
            if let Some(t) = k.get(0).and_then(Value::as_f64)
                && let Some(slot) = k.get_mut(0)
            {
                *slot = json!(longest - t);
            }
        }
        list.reverse();
    });
}

/// Call `f` on every key list (`"keys": {path: [[t, v], …]}`) in the preset.
fn visit_keys(v: &mut Value, depth: usize, f: &mut dyn FnMut(&mut Vec<Value>)) {
    if depth > MAX_DEPTH {
        return;
    }
    match v {
        Value::Object(o) => {
            for (k, x) in o.iter_mut() {
                match (k.as_str(), x) {
                    ("keys", Value::Object(lists)) => lists.values_mut().filter_map(Value::as_array_mut).for_each(&mut *f),
                    ("params", _) => {}
                    (_, x) => visit_keys(x, depth + 1, f),
                }
            }
        }
        Value::Array(a) => a.iter_mut().for_each(|x| visit_keys(x, depth + 1, f)),
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &[(&str, f64)]) -> Env {
        pairs.iter().map(|(k, v)| ((*k).to_string(), *v)).collect()
    }

    #[test]
    fn formulas_follow_arithmetic_rules() {
        let e = env(&[("duration", 2.0), ("intensity", 0.5)]);
        for (text, want) in [
            ("1 + 2 * 3", 7.0),
            ("(1 + 2) * 3", 9.0),
            ("-duration * -2", 4.0),
            ("duration / 4 - .5", 0.0),
            ("max(duration, 3) + min(1, intensity)", 3.5),
            ("clamp(intensity * 10, 0, 2)", 2.0),
            ("abs(-3) + sin(90) + cos(0)", 5.0),
            ("2 - 3 - 4", -5.0),
            ("1e3", 1000.0),
        ] {
            assert!((eval(text, &e).unwrap() - want).abs() < 1e-9, "{text}");
        }
        for bad in ["", "1 +", "nope * 2", "2 2", "(1", "1 / 0", "pow(2, 3)", "min(1)", "1 +* 2", "clamp(1, 3, 2)", &"(".repeat(500)] {
            assert!(eval(bad, &e).is_err(), "{bad}");
        }
    }

    #[test]
    fn parameters_take_defaults_clamp_and_name_what_is_accepted() {
        let declared = json!({
            "duration": {"default": 0.5, "min": 0.1, "max": 4},
            "direction": {"default": "left", "options": ["left", "right", "up", "down"]},
            "style": {"default": "soft", "options": ["soft", "hard"]},
        });
        let (e, shown) = environment(Some(&declared), None, [1920.0, 1080.0]).unwrap();
        assert_eq!((e["duration"], e["dx"], e["dy"], e["directionIndex"], e["styleIndex"], e["compW"]), (0.5, -1.0, 0.0, 0.0, 0.0, 1920.0));
        assert_eq!(shown, json!({"duration": 0.5, "direction": "left", "style": "soft"}));
        let (e, shown) = environment(Some(&declared), Some(&json!({"duration": 99, "direction": "down", "style": "hard"})), [1.0, 1.0]).unwrap();
        assert_eq!((e["duration"], e["dx"], e["dy"], e["styleIndex"]), (4.0, 0.0, 1.0, 1.0));
        assert_eq!(shown["duration"], json!(4.0));
        let err = |given: Value| environment(Some(&declared), Some(&given), [1.0, 1.0]).unwrap_err();
        assert!(err(json!({"speed": 2})).contains("direction, duration, style"), "{}", err(json!({"speed": 2})));
        assert!(err(json!({"direction": "sideways"})).contains("left, right, up, down"));
        assert!(err(json!({"duration": "long"})).contains("must be a number"));
        assert!(err(json!([1])).contains("object"));
        assert!(environment(None, Some(&json!({"x": 1})), [1.0, 1.0]).unwrap_err().contains("has none"));
    }

    #[test]
    fn values_resolve_and_plain_ones_are_untouched() {
        let e = env(&[("duration", 2.0), ("amp", 18.0)]);
        let preset = json!({
            "set": {"angle": 270, "name": "plain text", "feather": "=amp * 2"},
            "keys": {"completion": [[0, 100], ["=duration", 0], ["=duration * 1.5", [1, "=amp"]]]},
            "expr": {"transform/position": "[value[0], value[1] + Math.sin(time*${6.2832 / duration})*${amp}]"},
        });
        assert_eq!(
            resolve(&preset, &e).unwrap(),
            json!({
                "set": {"angle": 270, "name": "plain text", "feather": 36.0},
                "keys": {"completion": [[0, 100], [2.0, 0], [3.0, [1, 18.0]]]},
                "expr": {"transform/position": "[value[0], value[1] + Math.sin(time*3.1416)*18]"},
            })
        );
        assert!(resolve(&json!({"a": "=missing"}), &e).unwrap_err().contains("no parameter `missing`"));
        assert!(resolve(&json!({"a": "x ${amp"}), &e).is_err());
        let mut deep = json!(1);
        for _ in 0..100 {
            deep = json!([deep]);
        }
        assert!(resolve(&deep, &e).is_err());
    }

    #[test]
    fn reversing_mirrors_every_key_list_around_the_longest() {
        let mut p = json!({
            "params": {"keys": {"x": [[0, 1]]}},
            "effects": [{"keys": {"completion": [[0, 100], [1, 0]]}}],
            "layer": {"keys": {"transform/opacity": [[0, 0], [0.5, 100]]}},
            "animators": [{"selectors": [{"keys": {"start": [[0, 0], [2, 100]]}}]}],
        });
        reverse_keys(&mut p);
        assert_eq!(p["effects"][0]["keys"]["completion"], json!([[1.0, 0], [2.0, 100]]));
        assert_eq!(p["layer"]["keys"]["transform/opacity"], json!([[1.5, 100], [2.0, 0]]));
        assert_eq!(p["animators"][0]["selectors"][0]["keys"]["start"], json!([[0.0, 100], [2.0, 0]]));
        assert_eq!(p["params"]["keys"]["x"], json!([[0, 1]]), "parameter declarations are not animation");
    }
}
