//! Recover tool-call arguments from tool-call template markup leaked through
//! the text channel.
//!
//! Background (session 20260923_263149bf, mimo-v2.6-flash): the provider
//! occasionally writes the same tool call on two channels — the native
//! tool_call stream's `arguments` is truncated mid-way (e.g. a 15-byte
//! `{"fork_turns":"` with the finish falsely reporting `Stop`), while the
//! content text channel leaks the chat template's call markup:
//!
//! ```text
//! ...<tool_call><function=SpawnAgent><parameter=fork_turns>none<parameter=task>只读调研…
//! ```
//!
//! The leaked markup is often more complete than the truncated native
//! arguments (it carries the model's original intent), so the truncation
//! guard can salvage the call from here before discarding it. The parser
//! recognizes only the observed shapes: the parameter-markup style
//! (closing tag optional), the Hermes JSON style, and the MiniMax native
//! `invoke` style (session 20261230_083d7cee — see `harvest_minimax`)
//! (`<tool_call>{"name":…,"arguments":…}</tool_call>`).
//!
//! Known limitation: a `<parameter=` literal appearing again inside a
//! parameter value is cut off early; an incomplete JSON-style block
//! (JSON parse failure) cannot be recovered; a MiniMax parameter value
//! containing a real tag-shaped literal is cut at it.

use serde_json::Value;

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";
const PARAM: &str = "<parameter=";
/// Closing tags the template puts between parameters. A parameter-markup
/// value ends at one of these as surely as at the next header — when the model
/// leaks the closers into the value stream, keeping them in the value is what
/// produced the polluted `agent_path` seen in session 20261121_f984398e.
/// Written with escapes so this file never contains the literal sequences.
const PARAM_CLOSE: &str = "\u{3c}/parameter>";
const FUNCTION_CLOSE: &str = "\u{3c}/function>";

/// Tag names the tool-call markup uses. Only a trailing run of these counts as
/// residue — a value legitimately ending in an html tag or any other content
/// is kept.
const MARKUP_TAG_NAMES: &[&str] = &[
    "parameter",
    "function",
    "_parameter",
    "_function",
    "tool_call",
    "args",
    "invoke",
];

/// Strip a trailing run of leaked tool-call markup tags (closing parameter /
/// function tags and kin) from a parameter value.
///
/// Session 20261121_f984398e: the model wrote the template's closing tags
/// inside native JSON argument values too (e.g. `"all"` + a trailing
/// parameter-close — see [`scrub_arguments`]), so the cleanup lives here and
/// not only in the markup parser. Only *trailing* `<...>` tokens with a
/// whitelisted name go; everything else is the model's content.
pub fn strip_markup_tail(mut s: &str) -> &str {
    loop {
        let trimmed = s.trim_end();
        let Some(lt) = trimmed.rfind('<') else {
            return trimmed;
        };
        if !is_markup_tag(&trimmed[lt..]) {
            return trimmed;
        }
        s = &trimmed[..lt];
    }
}

/// A whole `<tag>` / `</tag>` / `<_tag>` token whose name is in
/// [`MARKUP_TAG_NAMES`] — anything wider is content.
fn is_markup_tag(tag: &str) -> bool {
    let Some(inner) = tag.strip_prefix('<').and_then(|t| t.strip_suffix('>')) else {
        return false;
    };
    MARKUP_TAG_NAMES.contains(&inner.trim_start_matches('/'))
}

/// Scrub leaked markup residue from every string value in a JSON arguments
/// payload. Returns the re-serialized JSON when anything changed, `None` when
/// it did not (so callers can skip the rewrite).
///
/// Recurses through arrays and objects; object keys are left alone (a key is
/// an identifier the schema matches on — renaming it would only move the
/// failure).
pub fn scrub_arguments(args: &str) -> Option<String> {
    let mut v: Value = serde_json::from_str(args).ok()?;
    if !scrub_value(&mut v) {
        return None;
    }
    Some(v.to_string())
}

fn scrub_value(v: &mut Value) -> bool {
    match v {
        Value::String(s) => {
            let stripped = strip_markup_tail(s);
            if stripped.len() == s.len() {
                false
            } else {
                *s = stripped.to_string();
                true
            }
        }
        // Bitwise `|`, not `||`: scrub_value mutates in place, so every element
        // must be visited — an `any`-style short circuit would skip the rest.
        Value::Array(a) => a.iter_mut().map(scrub_value).fold(false, |acc, c| acc | c),
        Value::Object(o) => o
            .values_mut()
            .map(scrub_value)
            .fold(false, |acc, c| acc | c),
        _ => false,
    }
}

/// A tool call recovered from the leaked markup: function name + raw string
/// parameters (declaration order preserved; for duplicate names the first one
/// wins). Type coercion is done by [`build_arguments`] based on the schema;
/// this struct only performs plain-text parsing.
pub struct HarvestedCall {
    pub name: String,
    pub params: Vec<(String, String)>,
}

/// Scan text for all `<tool_call>…` blocks and parse each one; blocks that
/// cannot be parsed are silently skipped (the phrase occasionally appearing in
/// normal text must not raise an error, let alone interrupt the dialog).
pub fn harvest(text: &str) -> Vec<HarvestedCall> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find(OPEN) {
        let after_open = &rest[start + OPEN.len()..];
        // Block body: up to the closing tag, the next block's start, or the end
        // of the text (leaked markup often has no closing tag).
        let body_len = after_open
            .find(CLOSE)
            .map(|i| i + CLOSE.len())
            .or_else(|| after_open.find(OPEN))
            .unwrap_or(after_open.len());
        if body_len == 0 {
            break; // Defensive: impossible path, avoid an infinite loop
        }
        if let Some(call) = parse_block(&after_open[..body_len]) {
            out.push(call);
        }
        rest = &after_open[body_len..];
    }
    out
}

fn parse_block(body: &str) -> Option<HarvestedCall> {
    let body = body.strip_suffix(CLOSE).unwrap_or(body);
    let body = body.trim();

    // Hermes JSON style: the block body itself is `{","arguments":{…}}`.
    if body.starts_with('{') {
        let v: Value = serde_json::from_str(body).ok()?;
        let name = strip_markup_tail(v.get("name").and_then(Value::as_str)?.trim()).to_string();
        if name.is_empty() {
            return None;
        }
        let args = v
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
        let obj = args.as_object()?;
        // Flatten uniformly into raw string parameters; objects/arrays are
        // serialized to JSON text, and build_arguments restores the types
        // according to the schema.
        let params = obj
            .iter()
            .map(|(k, val)| {
                let raw = match val {
                    Value::String(s) => strip_markup_tail(s).to_string(),
                    other => other.to_string(),
                };
                (k.clone(), raw)
            })
            .collect();
        return Some(HarvestedCall { name, params });
    }

    // parameter-markup style: `<function=NAME><parameter=KEY>VALUE…`
    let rest = body.strip_prefix("<function=")?;
    // The name runs to the first '>' — or '<', when the model leaked a closing
    // tag right behind it (see session 20261121_f984398e).
    let end = rest.find(['>', '<'])?;
    let name = rest[..end].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let mut params = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut cursor = &rest[end..];
    if cursor.starts_with('>') {
        cursor = &cursor[1..];
    }
    while let Some(p) = cursor.find(PARAM) {
        let after = &cursor[p + PARAM.len()..];
        // When a parameter header is truncated (no '>'), keep the parameters
        // already collected — partial recovery beats discarding everything.
        let Some(key_gt) = after.find('>') else {
            break;
        };
        let key = after[..key_gt].trim().to_string();
        let value_part = &after[key_gt + 1..];
        // The value ends at the nearest next parameter header / leaked closing
        // tag / closing tag / end of text.
        let value_len = value_part
            .find(PARAM)
            .into_iter()
            .chain(value_part.find(PARAM_CLOSE))
            .chain(value_part.find(FUNCTION_CLOSE))
            .chain(value_part.find(CLOSE))
            .min()
            .unwrap_or(value_part.len());
        let value = strip_markup_tail(value_part[..value_len].trim()).to_string();
        if !key.is_empty() && seen.insert(key.clone()) {
            params.push((key, value));
        }
        cursor = &value_part[value_len..];
    }
    Some(HarvestedCall { name, params })
}

// ── MiniMax native `invoke` markup (session 20261230_083d7cee) ────────────

/// Separator token MiniMax-M3.1-Flash puts between every tag of a native
/// call block, verbatim from the content-channel leak.
const MINIMAX_SEP: &str = "]\u{3c}]minimax\u{5b}\u{3e}\u{5b}";
/// Block opener — the tag carries `name="NAME"` after it.
const INVOKE_OPEN: &str = "\u{3c}invoke";
const INVOKE_CLOSE: &str = "\u{3c}/invoke>";

/// Scan text for MiniMax native call blocks and parse each one; blocks that
/// cannot be parsed are silently skipped (same contract as [`harvest`]).
///
/// Observed shape (session 20261230_083d7cee): `SEP` + `invoke` opener with a
/// `name="…"` attribute, then one `<key>value` parameter per field, each
/// closed by a matching-or-drifting closer, block closed by the `invoke`
/// closer. The model closes the last parameter with a `description` closer
/// (the emission bug that broke the provider's envelope conversion), so
/// closers here are skipped by name — only openers name a parameter.
pub fn harvest_minimax(text: &str) -> Vec<HarvestedCall> {
    // Separators are pure noise around tags; strip them so tag scanning sees
    // only the markup. A separator literal inside a parameter value is not an
    // observed shape and is treated as noise (documented limitation).
    let stripped = text.replace(MINIMAX_SEP, "");
    let mut out = Vec::new();
    let mut rest: &str = &stripped;
    while let Some(start) = rest.find(INVOKE_OPEN) {
        let after = &rest[start + INVOKE_OPEN.len()..];
        // Block body: up to the closing tag, the next block's start, or the
        // end of the text (leaked blocks are often cut off).
        let body_len = after
            .find(INVOKE_CLOSE)
            .map(|i| i + INVOKE_CLOSE.len())
            .or_else(|| after.find(INVOKE_OPEN))
            .unwrap_or(after.len());
        if body_len == 0 {
            break; // Defensive: impossible path, avoid an infinite loop
        }
        if let Some(call) = parse_minimax_block(&after[..body_len]) {
            out.push(call);
        }
        rest = &after[body_len..];
    }
    out
}

fn parse_minimax_block(body: &str) -> Option<HarvestedCall> {
    let body = body.strip_suffix(INVOKE_CLOSE).unwrap_or(body);
    // Function name: `name="NAME"` (single quotes tolerated).
    let eq = body.find("name=")?;
    let rest = &body[eq + "name=".len()..];
    let quote = rest.chars().next()?;
    let (name_raw, after_name) = if quote == '"' || quote == '\'' {
        let end = rest[1..].find(quote)?;
        (&rest[1..1 + end], &rest[1 + end + 1..])
    } else {
        let end = rest.find(['>', ' '])?;
        (&rest[..end], &rest[end..])
    };
    let name = name_raw.trim().to_string();
    if name.is_empty() {
        return None;
    }
    // Parameters region starts after the opener's '>'.
    let gt = after_name.find('>')?;
    let mut cursor = &after_name[gt + 1..];
    let mut params = Vec::new();
    let mut seen = std::collections::HashSet::new();
    while let Some(lt) = cursor.find('<') {
        let Some(gt) = cursor[lt..].find('>') else {
            break;
        };
        let tag = cursor[lt + 1..lt + gt].trim();
        let after_tag = &cursor[lt + gt + 1..];
        if tag.starts_with('/') {
            // Closer — the observed emission drifts on closer names, so a
            // closer is just a value boundary here.
            cursor = after_tag;
            continue;
        }
        if tag.is_empty() || !tag.chars().all(is_tag_name_char) {
            // Not a real tag — the '<' is value content (e.g. `x < y`).
            cursor = &cursor[lt + 1..];
            continue;
        }
        let key = tag.to_string();
        // Value ends at the next real tag; the end of the block otherwise.
        let value_len = next_tag_start(after_tag).unwrap_or(after_tag.len());
        let value = after_tag[..value_len].trim().to_string();
        if seen.insert(key.clone()) {
            params.push((key, value));
        }
        cursor = &after_tag[value_len..];
    }
    Some(HarvestedCall { name, params })
}

fn is_tag_name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-'
}

/// Offset of the next real tag start ('<' opening a bare-identifier opener or
/// any closer) in `s`, scanning past '<' characters that are value content.
fn next_tag_start(s: &str) -> Option<usize> {
    let mut from = 0;
    while let Some(rel) = s[from..].find('<') {
        let lt = from + rel;
        let gt = s[lt..].find('>')?;
        let tag = s[lt + 1..lt + gt].trim();
        if tag.starts_with('/') || (!tag.is_empty() && tag.chars().all(is_tag_name_char)) {
            return Some(lt);
        }
        from = lt + 1;
    }
    None
}

/// All recoverable calls of both grammars, in text order.
pub fn harvest_all(text: &str) -> Vec<HarvestedCall> {
    let mut calls = harvest(text);
    calls.extend(harvest_minimax(text));
    calls
}

/// Recover tool calls leaked into the text channel — but only when the text
/// is *nothing but* leaked markup.
///
/// The observed provider drops (session 20261230_083d7cee) arrive as a
/// 100%-markup text with zero prose: the model emitted a call, the envelope
/// failed to convert it, and the block fell into `content`. Prose around the
/// blocks means the model may be *quoting* the format (a pasted example, a
/// tutorial answer) — executing that would run whatever the paste carried, so
/// the caller must keep the old fall-through there.
pub fn harvest_pure_markup(text: &str) -> Option<Vec<HarvestedCall>> {
    if !is_pure_markup(text) {
        return None;
    }
    let calls = harvest_all(text);
    if calls.is_empty() { None } else { Some(calls) }
}

/// True when `text` contains only tool-call markup blocks, MiniMax
/// separators, and whitespace — no prose at all.
pub fn is_pure_markup(text: &str) -> bool {
    let mut rest = text;
    while let Some((_, end)) = first_block_span(rest) {
        rest = &rest[end..];
    }
    let residue = rest.replace(MINIMAX_SEP, "");
    residue.chars().all(char::is_whitespace)
}

/// Remove every leaked tool-call markup block (both grammars) and every
/// MiniMax separator from `text`, keeping the surrounding prose.
/// Returns `None` when the text carries no markup (callers skip the rewrite).
///
/// This is the history-side sanitizer: the model must never see its own
/// unparsed call markup in context — it imitates the shape back (session
/// 20261230_083d7cee: the leak rate quadrupled while two stale leak blobs
/// sat in history) — and the transcript must never show it as prose.
pub fn strip_call_markup(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut removed = 0usize;
    while let Some((start, end)) = first_block_span(rest) {
        out.push_str(&rest[..start]);
        rest = &rest[end..];
        removed += 1;
    }
    out.push_str(rest);
    if removed == 0 && !out.contains(MINIMAX_SEP) {
        return None;
    }
    Some(out.replace(MINIMAX_SEP, ""))
}

/// The first tool-call markup block in `text` — either grammar — as
/// `(start, end)` byte offsets (`end` exclusive). Blocks run from their
/// opener to the closing tag (inclusive), the next block's start, or the end
/// of the text (leaked blocks are often cut off) — the same boundaries
/// [`harvest`] uses.
fn first_block_span(text: &str) -> Option<(usize, usize)> {
    let tool = text.find(OPEN).map(|i| (i, span_end(text, i, OPEN, CLOSE)));
    let invoke = text
        .find(INVOKE_OPEN)
        .map(|i| (i, span_end(text, i, INVOKE_OPEN, INVOKE_CLOSE)));
    match (tool, invoke) {
        (None, None) => None,
        (Some(t), None) => Some(t),
        (None, Some(i)) => Some(i),
        (Some(t), Some(i)) => Some(if t.0 <= i.0 { t } else { i }),
    }
}

/// End of the block starting at `start`: the closing tag (inclusive), the
/// next block's start, or the end of the text — the same boundaries
/// [`harvest`] uses for block bodies.
fn span_end(text: &str, start: usize, open: &str, close: &str) -> usize {
    let after = &text[start + open.len()..];
    let len = after
        .find(close)
        .map(|i| i + close.len())
        .or_else(|| after.find(open))
        .unwrap_or(after.len());
    start + open.len() + len
}

/// Assemble the raw string parameters into an arguments JSON string according
/// to the tool schema.
///
/// - A `required` field declared by the schema is missing → `None`: a salvaged
///   call missing a required field is bound to fail typed parsing at execution
///   time, which merely swaps the death-spiral entry from "truncation" to
///   "missing argument" — better not to salvage it.
/// - Scalars are coerced by schema type (integer/number/boolean); object/array
///   first try JSON parsing to restore them; when the schema is missing or the
///   type is unknown, the value stays a string (in the observed leaks all
///   parameters were long text fields, so string is a safe default).
pub fn build_arguments(call: &HarvestedCall, schema: Option<&Value>) -> Option<String> {
    let mut obj = serde_json::Map::new();
    for (key, raw) in &call.params {
        let ty = schema
            .and_then(|s| s.get("properties"))
            .and_then(|p| p.get(key))
            .and_then(|p| p.get("type"))
            .and_then(Value::as_str);
        obj.insert(key.clone(), coerce(raw, ty));
    }
    if let Some(required) = schema
        .and_then(|s| s.get("required"))
        .and_then(Value::as_array)
    {
        for field in required.iter().filter_map(Value::as_str) {
            if !obj.contains_key(field) {
                return None;
            }
        }
    }
    Some(Value::Object(obj).to_string())
}

fn coerce(raw: &str, ty: Option<&str>) -> Value {
    match ty {
        Some("integer") => raw
            .parse::<i64>()
            .map(Value::from)
            .unwrap_or_else(|_| Value::String(raw.to_string())),
        Some("number") => raw
            .parse::<f64>()
            .map(Value::from)
            .unwrap_or_else(|_| Value::String(raw.to_string())),
        Some("boolean") => match raw {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => Value::String(raw.to_string()),
        },
        Some("object") | Some("array") => {
            serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
        }
        _ => Value::String(raw.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harvests_observed_leak_with_unterminated_value() {
        // Verbatim leak from session 20260923_263149bf turn 2: no closing tag,
        // the task value was cut off mid-sentence by the server — it must still
        // be salvaged (the content is already 95% usable).
        let text = "参数流被截断了，我改为逐个发起、缩短任务描述。<tool_call>\
<function=SpawnAgent><parameter=fork_turns>none<parameter=task>只读调研，不改文件。\
分析 /Users/kangzengchen/source/buka/demo/codex。产出中文结构化报告，";
        let calls = harvest(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "SpawnAgent");
        assert_eq!(calls[0].params[0], ("fork_turns".into(), "none".into()));
        assert_eq!(
            calls[0].params[1].1,
            "只读调研，不改文件。分析 /Users/kangzengchen/source/buka/demo/codex。产出中文结构化报告，"
        );
        let args = build_arguments(&calls[0], None).expect("arguments build");
        let v: Value = serde_json::from_str(&args).expect("valid JSON");
        assert_eq!(v["fork_turns"], "none");
        assert!(v["task"].as_str().unwrap().ends_with('，'));
    }

    #[test]
    fn value_stops_at_closing_tag_and_prose_after_is_ignored() {
        let text = "前言<tool_call><function=SpawnAgent><parameter=task_name>r1\
</tool_call>后记文字不属于参数。";
        let calls = harvest(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].params.len(), 1);
        assert_eq!(calls[0].params[0], ("task_name".into(), "r1".into()));
    }

    #[test]
    fn hermes_json_style_block_recovered() {
        let text = "before <tool_call>{\"name\":\"read_file\",\"arguments\":\
{\"path\":\"/a/b\",\"limit\":5}}</tool_call> after";
        let calls = harvest(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read_file");
        // JSON objects are unordered: compare by key, don't rely on the Map's
        // internal ordering.
        let params: std::collections::HashMap<_, _> = calls[0].params.iter().cloned().collect();
        assert_eq!(params.get("path").map(String::as_str), Some("/a/b"));
        assert_eq!(params.get("limit").map(String::as_str), Some("5"));
        assert_eq!(calls[0].params.len(), 2);
    }

    #[test]
    fn coerces_scalars_by_schema_type() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "limit": { "type": "integer" },
                "all": { "type": "boolean" },
                "task": { "type": "string" },
            },
            "required": ["limit", "task"]
        });
        let call = HarvestedCall {
            name: "t".into(),
            params: vec![
                ("limit".into(), "42".into()),
                ("all".into(), "true".into()),
                ("task".into(), "只读调研".into()),
            ],
        };
        let args = build_arguments(&call, Some(&schema)).expect("build");
        let v: Value = serde_json::from_str(&args).unwrap();
        assert_eq!(v["limit"], 42);
        assert_eq!(v["all"], true);
        assert_eq!(v["task"], "只读调研");
    }

    #[test]
    fn missing_required_field_rejected() {
        // A leak carrying only task_name is missing the required message →
        // reject the salvage, leave it on the re-issue path.
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "task_name": { "type": "string" },
                "message": { "type": "string" },
            },
            "required": ["task_name", "message"]
        });
        let call = HarvestedCall {
            name: "SpawnAgent".into(),
            params: vec![("task_name".into(), "research".into())],
        };
        assert!(build_arguments(&call, Some(&schema)).is_none());
    }

    #[test]
    fn truncated_parameter_header_keeps_earlier_params() {
        // The text is cut off at `<parameter=tas`: the earlier parameters must
        // be preserved.
        let text = "<tool_call><function=SpawnAgent><parameter=fork_turns>none<parameter=tas";
        let calls = harvest(text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].params.len(), 1);
        assert_eq!(calls[0].params[0], ("fork_turns".into(), "none".into()));
    }

    #[test]
    fn multiple_blocks_returned_in_order() {
        let text = "<tool_call><function=a_tool><parameter=x>1</tool_call>\
mid<tool_call><function=a_tool><parameter=x>2</tool_call>";
        let calls = harvest(text);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].params[0].1, "1");
        assert_eq!(calls[1].params[0].1, "2");
    }

    #[test]
    fn no_markup_or_plain_mention_yields_empty() {
        assert!(harvest("普通正文，没有调用。").is_empty());
        // Mentions the phrase but is not a real block: no <function= header →
        // skip
        assert!(harvest("我们讨论 <tool_call> 标签的历史").is_empty());
        // Parameter header truncated with no parameters at all → the
        // empty-parameter block is still returned; the caller validates it
        // against the schema
        let calls = harvest("<tool_call><function=SpawnAgent>");
        assert_eq!(calls.len(), 1);
        assert!(calls[0].params.is_empty());
    }

    /// Value: protects=parameter values from leaked template closers — the
    /// residue must never ride into registered names and paths
    /// (`agent_path: root/…<…>` in session 20261121_f984398e);
    /// fails_when=a trailing closer run survives in the value. why_new=the
    /// residue case is new. seam=markup -> params; no_claim=about values whose
    /// legitimate content ends in other tags.
    #[test]
    fn trailing_markup_closers_stripped_from_values() {
        let text = format!(
            "{OPEN}<function=SpawnAgent><parameter=task_name>interpret-phi-tui\u{3c}/parameter>\u{3c}/function>"
        );
        let calls = harvest(&text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "SpawnAgent");
        assert_eq!(calls[0].params[0].1, "interpret-phi-tui");
    }

    /// Value: protects=the model's own content — only *trailing whitelisted*
    /// tags are residue; html or prose-ending tags are content;
    /// fails_when=the cleanup eats a value like `see the </html>`. why_new=the
    /// whitelist boundary is new. seam=cleanup.
    #[test]
    fn only_whitelisted_trailing_tags_are_residue() {
        assert_eq!(strip_markup_tail("all\u{3c}/parameter>"), "all");
        assert_eq!(strip_markup_tail("x\u{3c}/parameter>\u{3c}/function>"), "x");
        assert_eq!(
            strip_markup_tail("see the \u{3c}/html>"),
            "see the \u{3c}/html>"
        );
        assert_eq!(
            strip_markup_tail("a\u{3c}/parameter>b"),
            "a\u{3c}/parameter>b"
        );
        assert_eq!(strip_markup_tail("plain"), "plain");
    }

    /// Value: protects=native-JSON argument values (the observed leak shape:
    /// the model writes the closers inside JSON strings) — every string in the
    /// payload gets cleaned, arrays and objects included;
    /// fails_when=`"fork_turns":"all"` + closer survives ingestion.
    /// why_new=session 20261121_f984398e. seam=args JSON -> engine.
    #[test]
    fn scrub_arguments_cleans_every_string_value() {
        let dirty = concat!(
            "{\"fork_turns\":\"all\u{3c}/parameter>\",",
            "\"task_name\":\"t\u{3c}/parameter>\u{3c}/function>\",",
            "\"nested\":{\"list\":[\"k\u{3c}/function>\",\"ok\"]},\"n\":1}"
        );
        let cleaned = scrub_arguments(dirty).expect("residue must trigger a rewrite");
        assert_eq!(
            serde_json::from_str::<Value>(&cleaned).unwrap(),
            serde_json::json!({
                "fork_turns": "all",
                "task_name": "t",
                "nested": {"list": ["k", "ok"]},
                "n": 1
            })
        );
        // Clean input → no rewrite at all.
        assert_eq!(scrub_arguments(r#"{"a":"b"}"#), None);
    }

    // ── MiniMax native `invoke` markup (session 20261230_083d7cee) ────────

    /// Build one MiniMax native call block exactly as the leak arrives:
    /// one separator before every tag, values raw between tags. `drift_closer`
    /// closes the LAST parameter with a `description` closer — the observed
    /// emission bug. Built around [`MINIMAX_SEP`] (byte-verified against the
    /// llm-proxy dump) so the sample and the parser can never disagree.
    fn minimax_block(name: &str, params: &[(&str, &str)], drift_closer: bool) -> String {
        let mut s = String::from(MINIMAX_SEP);
        s.push_str(&format!("\u{3c}invoke name=\"{name}\">"));
        for (i, (k, v)) in params.iter().enumerate() {
            s.push_str(MINIMAX_SEP);
            s.push_str(&format!("\u{3c}{k}>{v}"));
            s.push_str(MINIMAX_SEP);
            let closer = if drift_closer && i + 1 == params.len() {
                "description"
            } else {
                k
            };
            s.push_str(&format!("\u{3c}/{closer}>"));
        }
        s.push_str(MINIMAX_SEP);
        s.push_str("\u{3c}/invoke>");
        s
    }

    /// The session's turn-7 leak (llm-proxy dump `fe9fef87-…-resp`), verbatim
    /// values: the block whose drifting closer broke the provider's envelope
    /// conversion and landed the whole call in `content`.
    #[test]
    fn minimax_drifting_closer_still_recovers_params() {
        let text = minimax_block(
            "Shell",
            &[
                (
                    "command",
                    "cd /Users/kangzengchen/source/buka/buka-works/demo/terminal-bench \
                     && echo \"tasks at v4.1.0:\" && git ls-tree --name-only v4.1.0 tasks/ | wc -l",
                ),
                ("purpose", "Check v4.1.0 tag task inventory"),
            ],
            true,
        );
        let calls = harvest_minimax(&text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "Shell");
        assert_eq!(calls[0].params[0].0, "command");
        assert!(
            calls[0].params[0]
                .1
                .ends_with("git ls-tree --name-only v4.1.0 tasks/ | wc -l")
        );
        assert_eq!(
            calls[0].params[1],
            ("purpose".into(), "Check v4.1.0 tag task inventory".into())
        );
    }

    #[test]
    fn minimax_unterminated_block_keeps_params() {
        let text = format!(
            "{}{}{}",
            MINIMAX_SEP, "\u{3c}invoke name=\"Shell\">", MINIMAX_SEP
        );
        let text = format!("{text}\u{3c}command>echo hi");
        let calls = harvest_minimax(&text);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].params, vec![("command".into(), "echo hi".into())]);
    }

    #[test]
    fn minimax_multiple_blocks_all_recovered() {
        let text = format!(
            "{}{}",
            minimax_block("Shell", &[("command", "one")], false),
            minimax_block("Shell", &[("command", "two")], false)
        );
        let calls = harvest_minimax(&text);
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].params[0].1, "one");
        assert_eq!(calls[1].params[0].1, "two");
    }

    /// Value: protects=the execution gate — only a 100%-markup text recovers;
    /// prose around a block means the model may be quoting the format and the
    /// caller must keep its fall-through;
    /// fails_when=pure-markup falls through or quoted markup recovers.
    /// why_new=the purity gate is new. seam=gate.
    #[test]
    fn pure_markup_gate_only_admits_markup_only_text() {
        let block = minimax_block("Shell", &[("command", "echo hi")], true);
        assert!(harvest_pure_markup(&block).is_some());
        // Prose around the block — quotation, not a call.
        assert!(harvest_pure_markup(&format!("这个格式长这样：{block} 看到了吗")).is_none());
        // Plain prose — nothing to recover.
        assert!(harvest_pure_markup("普通正文，没有调用。").is_none());
    }

    /// Value: protects=the record's imitate-safety — leaked call markup must
    /// never reach the model's context or the transcript (session
    /// 20261230_083d7cee: the leak rate quadrupled while two stale leak blobs
    /// sat in history); fails_when=markup survives the scrub or prose is
    /// eaten along with it. why_new=the history-side sanitizer is new.
    /// seam=record ingestion.
    #[test]
    fn strip_call_markup_removes_blocks_keeps_prose() {
        let block = minimax_block(
            "Shell",
            &[("command", "echo hi"), ("purpose", "resume")],
            true,
        );
        // Pure markup → everything gone.
        assert_eq!(strip_call_markup(&block).as_deref(), Some(""));
        // Prose + markup → prose kept, block and separators gone.
        let mixed = format!("好的，我来查。{block} 继续。");
        assert_eq!(
            strip_call_markup(&mixed).as_deref(),
            Some("好的，我来查。 继续。")
        );
        // The other grammar goes too (a call block mid-prose). Built from
        // escapes — tag-shaped literals must never be copied from rendered
        // output (this pipeline's display drops them; hex-verified).
        let old_style =
            "前言\u{3c}tool_call>\u{3c}function=Shell>\u{3c}parameter=command>echo hi\
             \u{3c}/tool_call>后记";
        let cleaned = strip_call_markup(old_style).expect("removes the block");
        assert_eq!(cleaned, "前言后记");
        // No markup → no rewrite at all.
        assert_eq!(strip_call_markup("普通正文，没有调用。"), None);
    }
}
