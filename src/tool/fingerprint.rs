//! Wire tool-set fingerprint for prompt-cache observability.
//!
//! Tool definitions render at the head of the provider's cached prompt
//! prefix: adding, removing or reordering a tool invalidates the system
//! prompt and every message after it. The runtime logs when a session's tool
//! set changes between LLM calls so an unexpected cache miss can be
//! attributed without guessing. Observability only — the request is never
//! altered.

use serde_json::Value;

/// FNV-1a 64-bit offset basis and prime.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// One observation of the wire tool set: the canonical JSON hash plus the
/// tool names in wire order (for the added/removed diff).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolDefsSnapshot {
    pub hash: u64,
    pub names: Vec<String>,
}

/// What moved between two observations. Empty vectors mean the set changed
/// in place (e.g. a description or schema edit) without a name add/remove.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolDefsChange {
    pub added: Vec<String>,
    pub removed: Vec<String>,
}

/// Hash the rendered definitions in wire order.
///
/// Serialization is canonical (serde_json's default map orders keys), so the
/// same definitions produce the same hash turn over turn. A separator byte
/// between entries keeps `[ab][c]` distinct from `[a][bc]`; order is part of
/// the hash because order is part of the prompt prefix.
pub fn snapshot(tools: &[Value]) -> ToolDefsSnapshot {
    let mut hash = FNV_OFFSET;
    let mut names = Vec::with_capacity(tools.len());
    for tool in tools {
        if let Some(name) = tool
            .pointer("/function/name")
            .and_then(Value::as_str)
            .or_else(|| tool.get("name").and_then(Value::as_str))
        {
            names.push(name.to_string());
        }
        let bytes = serde_json::to_vec(tool).unwrap_or_default();
        for b in bytes {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(FNV_PRIME);
        }
        hash ^= 0xff;
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    ToolDefsSnapshot { hash, names }
}

/// `None` when the wire tool set is byte-identical (no cache risk); otherwise
/// the added/removed names (empty both = same names, changed bytes).
pub fn diff(prev: &ToolDefsSnapshot, next: &ToolDefsSnapshot) -> Option<ToolDefsChange> {
    if prev.hash == next.hash {
        return None;
    }
    let added = next
        .names
        .iter()
        .filter(|name| !prev.names.contains(name))
        .cloned()
        .collect();
    let removed = prev
        .names
        .iter()
        .filter(|name| !next.names.contains(name))
        .cloned()
        .collect();
    Some(ToolDefsChange { added, removed })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn def(name: &str, desc: &str) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {"type": "object", "properties": {}}
            }
        })
    }

    #[test]
    fn identical_definitions_hash_identically() {
        let a = vec![def("Read", "read a file"), def("Shell", "run a command")];
        let b = vec![def("Read", "read a file"), def("Shell", "run a command")];
        let sa = snapshot(&a);
        let sb = snapshot(&b);
        assert_eq!(sa, sb);
        assert!(diff(&sa, &sb).is_none());
        assert_eq!(sa.names, vec!["Read", "Shell"]);
    }

    #[test]
    fn adding_or_removing_a_tool_changes_the_hash_and_names_it() {
        let prev = snapshot(&[def("Read", "read a file")]);
        let after_add = snapshot(&[def("Read", "read a file"), def("Agent", "spawn")]);
        let change = diff(&prev, &after_add).expect("added tool moves the hash");
        assert_eq!(change.added, vec!["Agent"]);
        assert!(change.removed.is_empty());

        let after_remove = snapshot(&[def("Read", "read a file")]);
        let change = diff(&after_add, &after_remove).expect("removed tool moves the hash");
        assert_eq!(change.removed, vec!["Agent"]);
    }

    #[test]
    fn reordering_tools_changes_the_hash() {
        // Order is part of the prompt prefix: a reorder invalidates the cache
        // exactly like an add/remove.
        let a = snapshot(&[def("Read", "r"), def("Shell", "s")]);
        let b = snapshot(&[def("Shell", "s"), def("Read", "r")]);
        let change = diff(&a, &b).expect("reorder must change the hash");
        assert!(change.added.is_empty() && change.removed.is_empty());
    }

    #[test]
    fn editing_a_description_in_place_changes_the_hash() {
        let a = snapshot(&[def("Read", "old description")]);
        let b = snapshot(&[def("Read", "new description")]);
        let change = diff(&a, &b).expect("description edit moves the hash");
        assert!(change.added.is_empty() && change.removed.is_empty());
    }
}
