//! Large-output withholding negotiation (C 域 §3.2): the call identity and
//! the opt-in key shared by the result middleware, the MCP forwarders and
//! the receipts.
//!
//! 三道闸：闸1 工具自限 `max_output_chars` → 闸2 扣留协商（this module）→
//! 闸3 引擎 16K 整单拒绝。 The release paths are jcode's two clever points:
//! repeating the identical call accepts (identity hash — the freely reworded
//! `purpose` is NOT part of identity), or the caller passes
//! [`ACCEPT_LARGE_OUTPUT_KEY`].

use serde::ser::{Serialize, SerializeMap, Serializer};
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::types::SessionId;

/// Input key a caller sets to accept the token cost of a withheld result.
///
/// Deliberately absent from every tool schema: one more property on every
/// tool is paid on every request, while the receipt that names it is only
/// shown when it is relevant. MCP proxies strip it before forwarding.
pub const ACCEPT_LARGE_OUTPUT_KEY: &str = "accept_large_output";

/// True when this call opts into spending the context on a large output.
///
/// Only a real JSON `true` counts. A string `"true"` is also accepted
/// because models routinely stringify booleans, but anything else
/// (including `1`) is treated as absent: accidentally spending context
/// should take an unambiguous yes.
pub fn accepts_large_output(input: &Value) -> bool {
    match input.get(ACCEPT_LARGE_OUTPUT_KEY) {
        Some(Value::Bool(accepted)) => *accepted,
        Some(Value::String(raw)) => raw.trim().eq_ignore_ascii_case("true"),
        _ => false,
    }
}

/// Repeat-call identity without cloning the input tree.
///
/// Top-level metadata (`purpose`, [`ACCEPT_LARGE_OUTPUT_KEY`]) and top-level
/// nulls are not identity-bearing: purpose is a freely reworded display
/// label — rewording must still count as the same call (C 域 §3.2).
struct IdentityInput<'a>(&'a Value);

impl Serialize for IdentityInput<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            Value::Object(object) => {
                let mut map = serializer.serialize_map(None)?;
                for (key, value) in object {
                    if key != super::purpose::PURPOSE_FIELD
                        && key != ACCEPT_LARGE_OUTPUT_KEY
                        && !value.is_null()
                    {
                        map.serialize_entry(key, value)?;
                    }
                }
                map.end()
            }
            value => value.serialize(serializer),
        }
    }
}

/// The identity hash of one tool call: tool name + effective arguments.
pub fn withheld_call_key(tool: &str, input: &Value) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    tool.hash(&mut hasher);
    let serialized = if input.is_object() {
        let mut bytes = Vec::new();
        serde_json::to_writer(&mut bytes, &IdentityInput(input))
            .expect("serializing a JSON Value cannot fail");
        String::from_utf8(bytes).expect("JSON serialization is UTF-8")
    } else {
        input.to_string()
    };
    serialized.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// protects: the flag takes an unambiguous yes only — models stringify
    /// booleans, so `"true"` counts, but `1` or `""` must not silently spend
    /// the context. fails_when=a sloppy value is treated as acceptance.
    #[test]
    fn only_an_explicit_yes_accepts() {
        assert!(accepts_large_output(
            &serde_json::json!({"accept_large_output": true})
        ));
        assert!(accepts_large_output(
            &serde_json::json!({"accept_large_output": "true"})
        ));
        assert!(accepts_large_output(
            &serde_json::json!({"accept_large_output": " True "})
        ));
        assert!(!accepts_large_output(
            &serde_json::json!({"accept_large_output": 1})
        ));
        assert!(!accepts_large_output(
            &serde_json::json!({"accept_large_output": false})
        ));
        assert!(!accepts_large_output(
            &serde_json::json!({"accept_large_output": "yes"})
        ));
        assert!(!accepts_large_output(&serde_json::json!({})));
    }

    /// protects: purpose is not identity (C 域 §3.2: 改措辞仍算同一次调用)
    /// and neither is the opt-in key — repeating a call with reworded
    /// purpose must be recognized as the same call. fails_when=rewording
    /// purpose changes the identity hash.
    #[test]
    fn identity_ignores_purpose_and_the_opt_in_key() {
        let base = serde_json::json!({"path": "a.rs", "old": "x", "new": "y"});
        let reworded = serde_json::json!({
            "path": "a.rs", "old": "x", "new": "y",
            "purpose": "rewrite the file completely"
        });
        let flagged = serde_json::json!({
            "path": "a.rs", "old": "x", "new": "y",
            "purpose": "a",
            "accept_large_output": true
        });
        let key = withheld_call_key("edit_file", &base);
        assert_eq!(key, withheld_call_key("edit_file", &reworded));
        assert_eq!(key, withheld_call_key("edit_file", &flagged));
    }

    /// protects: identity is per tool and per effective arguments — a
    /// different tool or a different argument set is a different call.
    /// fails_when=two distinct calls collide on one hash.
    #[test]
    fn identity_separates_tools_and_arguments() {
        let args = serde_json::json!({"path": "a.rs"});
        assert_ne!(
            withheld_call_key("edit_file", &args),
            withheld_call_key("write_file", &args)
        );
        assert_ne!(
            withheld_call_key("edit_file", &args),
            withheld_call_key("edit_file", &serde_json::json!({"path": "b.rs"}))
        );
    }

    /// protects: top-level nulls are not identity-bearing (a provider
    /// padding the args must not split an identity), while nested values
    /// are. fails_when=null padding changes the hash, or nested data stops
    /// changing it.
    #[test]
    fn identity_ignores_top_level_nulls_but_not_nested_values() {
        let base = serde_json::json!({"a": 1});
        let padded = serde_json::json!({"a": 1, "b": null});
        assert_eq!(
            withheld_call_key("t", &base),
            withheld_call_key("t", &padded)
        );
        let nested = serde_json::json!({"a": {"x": null}});
        let nested2 = serde_json::json!({"a": {"x": 1}});
        assert_ne!(
            withheld_call_key("t", &nested),
            withheld_call_key("t", &nested2),
            "nested values are identity"
        );
    }
}

/// Per-session identity ledger for the withholding negotiation (C 域 §3.2).
///
/// Remembered identities pass without re-negotiation: withholding a call
/// remembers it, so the model's identical repeat is the acceptance (原样重调
/// = 接受) and later repeats don't re-withhold (二次不扣). A flag-accepted
/// call is remembered too. At most 8 identities per session (FIFO): the
/// evicted one is withheld again on its next call (超出重新扣) — the cap is
/// what stops a repeat-withholding storm from filling the context with
/// receipts.
pub struct WithholdLedger {
    sessions: std::sync::Mutex<HashMap<SessionId, VecDeque<u64>>>,
}

/// Remembered identities per session.
pub const WITHHELD_IDS_PER_SESSION: usize = 8;

impl WithholdLedger {
    pub fn new() -> Self {
        Self {
            sessions: std::sync::Mutex::new(HashMap::new()),
        }
    }

    /// Is this call identity remembered (already withheld once, or accepted
    /// by flag)? The record is not consumed — repeats keep passing.
    pub fn accepts(&self, session: &SessionId, key: u64) -> bool {
        self.sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(session)
            .is_some_and(|keys| keys.contains(&key))
    }

    /// Remember an identity (its call was withheld, or accepted by flag).
    /// Dedupe; cap at [`WITHHELD_IDS_PER_SESSION`] with FIFO eviction.
    pub fn remember(&self, session: &SessionId, key: u64) {
        let mut sessions = self
            .sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Bound the map so abandoned sessions cannot grow it without limit.
        if sessions.len() >= 4096 && !sessions.contains_key(session) {
            sessions.clear();
        }
        let keys = sessions.entry(session.clone()).or_default();
        if let Some(position) = keys.iter().position(|seen| *seen == key) {
            keys.remove(position);
        }
        if keys.len() >= WITHHELD_IDS_PER_SESSION {
            keys.pop_front();
        }
        keys.push_back(key);
    }
}

impl Default for WithholdLedger {
    fn default() -> Self {
        Self::new()
    }
}

/// The withholding layer's knobs, shared per engine (one ledger across the
/// sessions it serves).
#[derive(Clone)]
pub struct WithholdConfig {
    /// Outputs over this many chars negotiate before entering context.
    pub threshold_chars: usize,
    pub ledger: Arc<WithholdLedger>,
}

impl WithholdConfig {
    pub fn new(threshold_chars: usize) -> Self {
        Self {
            threshold_chars,
            ledger: Arc::new(WithholdLedger::new()),
        }
    }
}

/// Leading marker of a withheld result's receipt — how the model is told to
/// recognize it, and how a consumer recognizes one in the message stream.
pub const WITHHELD_RECEIPT_MARKER: &str = "[Output Withheld]";

/// The receipt that replaces a withheld result (C 域 §3.2): its size, its
/// token cost (priced by the engine's single estimator), and the two ways
/// out. Cheap — the payload never enters it.
pub fn withheld_receipt(output_text: &str, threshold_chars: usize) -> String {
    let chars = output_text.chars().count();
    let tokens = crate::ContextWindowManager::estimate_tokens(output_text);
    format!(
        "{WITHHELD_RECEIPT_MARKER}: this result is {chars} chars (~{tokens} tokens) — over the \
         withhold threshold ({threshold_chars} chars), so it was not added to context. \
         Nothing was spent except this message.\n\
         To accept the cost, repeat this exact call (the `purpose` wording may change), \
         or add \"accept_large_output\": true to the arguments."
    )
}

#[cfg(test)]
mod negotiation {
    //! The 闸2 negotiation behaviors (C 域 §3.2 acceptance).

    use super::*;

    fn session() -> SessionId {
        SessionId::new(1)
    }

    /// protects: a withheld call is remembered — the identical repeat is
    /// the acceptance (原样重调 = 接受, no new parameter to invent) and
    /// later repeats don't re-withhold (二次不扣). fails_when=the second or
    /// third identical call gets a receipt again.
    #[test]
    fn a_remembered_identity_passes_and_keeps_passing() {
        let ledger = WithholdLedger::new();
        let key = withheld_call_key("big_read", &serde_json::json!({"path": "x"}));
        assert!(!ledger.accepts(&session(), key));
        ledger.remember(&session(), key);
        assert!(ledger.accepts(&session(), key));
        assert!(
            ledger.accepts(&session(), key),
            "the record is not consumed — 二次不扣"
        );
    }

    /// protects: the 8-per-session cap (防重复扣留风暴) — the 9th distinct
    /// identity evicts the oldest, and the evicted one is withheld again on
    /// its next call (超出重新扣). fails_when=the ledger grows past 8.
    #[test]
    fn the_ledger_caps_at_eight_and_eviction_re_arms_withholding() {
        let ledger = WithholdLedger::new();
        let mut keys = Vec::new();
        for i in 0..(WITHHELD_IDS_PER_SESSION + 1) {
            let key = withheld_call_key("t", &serde_json::json!({ "i": i }));
            keys.push(key);
            ledger.remember(&session(), key);
        }
        assert!(
            !ledger.accepts(&session(), keys[0]),
            "the oldest identity is evicted — 超出重新扣"
        );
        for key in &keys[1..] {
            assert!(ledger.accepts(&session(), *key), "the rest stay remembered");
        }
    }

    /// protects: identities are per session — one session's negotiation
    /// never releases another's call. fails_when=leakage across sessions.
    #[test]
    fn the_ledger_is_per_session() {
        let ledger = WithholdLedger::new();
        let key = withheld_call_key("t", &serde_json::json!({}));
        ledger.remember(&SessionId::new(1), key);
        assert!(ledger.accepts(&SessionId::new(1), key));
        assert!(!ledger.accepts(&SessionId::new(2), key));
    }

    /// protects: the receipt prices the output with the engine's single
    /// estimator (不自造公式) and says how to accept — and carries none of
    /// the payload. fails_when=the receipt quotes a hand-rolled token count
    /// or leaks the output.
    #[test]
    fn the_receipt_quotes_the_single_source_and_how_to_accept() {
        let output = "x".repeat(5_000);
        let receipt = withheld_receipt(&output, 1_000);
        let tokens = crate::ContextWindowManager::estimate_tokens(&output);
        assert!(
            receipt.contains(&format!("~{tokens} tokens")),
            "token cost must come from estimate_tokens: {receipt}"
        );
        assert!(
            receipt.contains("5000 chars"),
            "size must be quoted: {receipt}"
        );
        assert!(
            receipt.contains("accept_large_output"),
            "the flag must be named"
        );
        assert!(
            receipt.contains("repeat this exact call"),
            "the repeat path must be named"
        );
        assert!(
            !receipt.contains("xxxxx"),
            "the payload must not leak into the receipt"
        );
        assert!(receipt.len() < 1_000, "the receipt must be cheap");
    }

    /// protects: the receipt prices acceptance with the ONE estimator — the
    /// figure it quotes is the figure the context accounting will charge
    /// when the output is released (估价同源: 回执与记账走同一函数). Both
    /// estimator entry points are pinned: a hand-rolled formula on the
    /// receipt side, or a fork on the message-accounting side, breaks the
    /// equality.
    /// fails_when: the receipt quotes anything but `estimate_tokens`, or
    /// the message-level bill for the same payload drifts off it.
    #[test]
    fn the_receipts_token_cost_is_the_cost_acceptance_charges() {
        // Mixed script: both estimator rates are live.
        let output = "区 mix ".repeat(700);
        let receipt = withheld_receipt(&output, 1_000);
        let quoted = receipt_token_number(&receipt);
        assert_eq!(
            quoted,
            crate::ContextWindowManager::estimate_tokens(&output),
            "the receipt must quote the text-level estimator: {receipt}"
        );
        // What the released output's Tool message adds to the context bill.
        let billed =
            crate::estimate_messages_tokens(&[crate::types::ChatMessage::tool("call_1", &output)])
                - crate::estimate_messages_tokens(&[crate::types::ChatMessage::tool("call_1", "")]);
        assert_eq!(
            quoted, billed,
            "the receipt and the context accounting must bill one estimator: {receipt}"
        );
    }

    /// The `~N tokens` figure out of a receipt — parsed, not substring-
    /// matched, so a coincidental number cannot pass.
    fn receipt_token_number(receipt: &str) -> usize {
        receipt
            .split('~')
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .expect("the receipt quotes ~N tokens")
            .parse()
            .expect("the token figure is a number")
    }
}
