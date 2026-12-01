//! Purpose declaration injection (C-domain §3.1): the single throat where a
//! tool definition gains a required `purpose` parameter.
//!
//! The kernel holds the mechanism, the product holds the classification: a
//! [`PurposePolicy`] says which tool names must declare purpose. phimint
//! builds it from its classification table (display_class), so this module
//! never learns which tools are writes.
//!
//! Injection body is deliberately bare — `{"type": "string"}`, no
//! description — and deliberately no `maxLength`: schema-keyword dialect
//! differences are a known wire hazard (unknown keyword => whole request
//! 400). Length discipline is prompt guidance + audit-side truncation.

use std::collections::HashSet;

use serde_json::Value;

/// The injected parameter name. jcode calls the same idea `intent`; ours is
/// `purpose` (D2: generic word, avoids the intent-router name clash).
pub const PURPOSE_FIELD: &str = "purpose";

/// Which tool names must declare [`PURPOSE_FIELD`].
///
/// Classification lives in the product's table; this is only the verdict
/// carrier. `default_required` is the fail-safe (a new tool is a write until
/// explicitly downgraded): phimint sets it, generic users leave the policy
/// off entirely and see no injection at all.
#[derive(Clone, Debug, Default)]
pub struct PurposePolicy {
    /// Tool names explicitly exempt (read-class / trivial queries).
    pub optional: HashSet<String>,
    /// Verdict for names not listed either way.
    pub default_required: bool,
}

impl PurposePolicy {
    /// Build from the table's two columns: names downgraded to `optional`
    /// (reads), and the fail-safe verdict for unlisted tools.
    pub fn new(
        optional: impl IntoIterator<Item = impl Into<String>>,
        default_required: bool,
    ) -> Self {
        Self {
            optional: optional.into_iter().map(Into::into).collect(),
            default_required,
        }
    }

    /// Does a call to `tool` need to declare purpose?
    pub fn requires_purpose(&self, tool: &str) -> bool {
        if self.optional.contains(tool) {
            return false;
        }
        self.default_required
    }

    /// Inject the required `purpose` property into one tool's parameter
    /// schema, honoring the exemptions:
    ///
    /// 1. non-object-shaped schemas are left alone (there is no `properties`
    ///    to extend);
    /// 2. a tool that already declares `purpose` keeps its own description —
    ///    only the `required` slot is filled;
    /// 3. names the policy exempts never see injection.
    pub fn inject(&self, tool: &str, schema: &mut Value) {
        if !self.requires_purpose(tool) {
            return;
        }
        inject_purpose_property(schema);
    }
}

/// The injected body: name says what it is; a description here would be
/// repeated on every write tool on every request.
pub fn purpose_schema_property() -> Value {
    serde_json::json!({ "type": "string" })
}

/// The schema-level injection itself (no classification): ensure
/// `properties.purpose` exists and `required` names it. Returns whether the
/// schema was object-shaped and therefore touched.
fn inject_purpose_property(schema: &mut Value) -> bool {
    let Some(object) = schema.as_object_mut() else {
        return false;
    };
    // Only touch object-shaped parameter schemas. An untyped schema is
    // object-shaped (tool arguments always arrive as an object); an explicit
    // non-"object" type is not.
    if let Some(kind) = object.get("type").and_then(Value::as_str)
        && kind != "object"
    {
        return false;
    }
    let properties = object
        .entry("properties")
        .or_insert_with(|| Value::Object(serde_json::Map::new()));
    let Some(properties) = properties.as_object_mut() else {
        return false;
    };
    // Exemption: a tool that carries its own `purpose` keeps it — the
    // injection only guarantees the required slot.
    properties
        .entry(PURPOSE_FIELD)
        .or_insert_with(purpose_schema_property);

    match object.get_mut("required") {
        Some(Value::Array(required)) => {
            if !required.iter().any(|v| v.as_str() == Some(PURPOSE_FIELD)) {
                required.push(Value::String(PURPOSE_FIELD.to_string()));
            }
        }
        _ => {
            object.insert(
                "required".to_string(),
                Value::Array(vec![Value::String(PURPOSE_FIELD.to_string())]),
            );
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object_schema() -> Value {
        serde_json::json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"]
        })
    }

    /// protects: a write-class call must declare purpose — the property body
    /// is the minimal `{"type":"string"}` and the name rides `required`, or
    /// the provider never forces the model to fill it. fails_when: the
    /// injected schema lacks the property or the required slot. why_new=the
    /// mechanism is new (C-domain §3.1). seam=definition -> provider request;
    /// no_claim=that models actually write good purposes.
    #[test]
    fn write_class_schema_gains_a_required_purpose() {
        let policy = PurposePolicy {
            default_required: true,
            ..Default::default()
        };
        let mut schema = object_schema();
        policy.inject("edit_file", &mut schema);

        assert_eq!(
            schema["properties"]["purpose"],
            serde_json::json!({ "type": "string" }),
            "injected body must be the bare type marker"
        );
        assert_eq!(
            schema["required"],
            serde_json::json!(["path", "purpose"]),
            "purpose must be appended to the existing required list"
        );
    }

    /// protects: exemption 1 — a schema that is not object-shaped has no
    /// properties to extend and is left byte-identical. fails_when: an
    /// array-shaped schema sprouts a purpose property.
    #[test]
    fn non_object_schemas_are_left_alone() {
        let policy = PurposePolicy {
            default_required: true,
            ..Default::default()
        };
        let mut schema = serde_json::json!({ "type": "array", "items": { "type": "string" } });
        let before = schema.clone();
        policy.inject("weird_tool", &mut schema);
        assert_eq!(schema, before, "non-object schema must not be touched");
    }

    /// protects: exemption 2 — a tool that already declares purpose keeps
    /// its own description; the injection only guarantees the required slot.
    /// fails_when: the tool's own purpose property is overwritten.
    #[test]
    fn a_tools_own_purpose_is_never_overwritten() {
        let policy = PurposePolicy {
            default_required: true,
            ..Default::default()
        };
        let mut schema = serde_json::json!({
            "type": "object",
            "properties": { "purpose": { "type": "string", "description": "why this call" } },
            "required": []
        });
        policy.inject("self_describing_tool", &mut schema);

        assert_eq!(
            schema["properties"]["purpose"]["description"],
            serde_json::json!("why this call"),
            "the tool's own purpose description must survive"
        );
        assert_eq!(
            schema["required"],
            serde_json::json!(["purpose"]),
            "required must still name purpose"
        );
    }

    /// protects: the classification filter — read-class tools (the table's
    /// optional column) get zero injection, and with `default_required` off
    /// unlisted tools get zero injection too. fails_when: a read tool's
    /// schema grows a purpose parameter. no_claim=which names are reads
    /// (the product table owns that).
    #[test]
    fn read_class_tools_get_no_injection() {
        let policy = PurposePolicy::new(["read_file", "search_content"], true);
        for tool in ["read_file", "search_content"] {
            let mut schema = object_schema();
            let before = schema.clone();
            policy.inject(tool, &mut schema);
            assert_eq!(schema, before, "{tool} must not gain purpose");
        }
    }

    /// protects: the policy is opt-in at the kernel — a builder that never
    /// classifies sees no injection anywhere (other products than phimint
    /// keep their wire untouched). fails_when: the default policy injects.
    #[test]
    fn an_off_policy_injects_nothing() {
        let policy = PurposePolicy::default();
        let mut schema = object_schema();
        let before = schema.clone();
        policy.inject("write_file", &mut schema);
        assert_eq!(schema, before, "default policy must not inject");
    }

    /// protects: an untyped (empty) parameter schema is object-shaped —
    /// tool arguments always arrive as an object, so a no-arg write tool
    /// still declares purpose. fails_when: `close_agent`-shaped tools lose
    /// their purpose requirement.
    #[test]
    fn an_empty_schema_still_gains_purpose() {
        let policy = PurposePolicy {
            default_required: true,
            ..Default::default()
        };
        let mut schema = serde_json::json!({});
        policy.inject("close_agent", &mut schema);
        assert_eq!(
            schema["properties"]["purpose"],
            serde_json::json!({ "type": "string" })
        );
        assert_eq!(schema["required"], serde_json::json!(["purpose"]));
    }
}

#[cfg(test)]
mod wire_red_line {
    //! DeepSeek-class strict schema validation (C 域 §3.1 wire 红线): some
    //! providers reject a whole request over an unknown schema keyword (the
    //! claurst lesson — `maxLength` and friends). The injection must add only
    //! provider-safe keywords, or every write call dies with HTTP 400.

    use super::*;
    use std::collections::HashSet;

    /// The keyword subset every strict provider is known to accept.
    const STRICT_KEYWORDS: &[&str] = &[
        "type",
        "description",
        "properties",
        "required",
        "items",
        "enum",
        "default",
        "additionalProperties",
    ];

    /// Walk a schema collecting the keywords at every schema position —
    /// property NAMES are user data, not keywords.
    fn collect_keywords(schema: &Value, out: &mut HashSet<String>) {
        let Some(map) = schema.as_object() else {
            return;
        };
        for (key, child) in map {
            out.insert(key.clone());
            match key.as_str() {
                "properties" => {
                    if let Value::Object(properties) = child {
                        for prop_schema in properties.values() {
                            collect_keywords(prop_schema, out);
                        }
                    }
                }
                "items" => collect_keywords(child, out),
                _ => {}
            }
        }
    }

    fn foreign_keywords(value: &Value) -> Vec<String> {
        let mut keys = HashSet::new();
        collect_keywords(value, &mut keys);
        keys.retain(|k| !STRICT_KEYWORDS.contains(&k.as_str()));
        let mut keys: Vec<String> = keys.into_iter().collect();
        keys.sort();
        keys
    }

    /// protects: the injected definitions carry only provider-safe schema
    /// keywords — the bare `{"type":"string"}` body and a `required` entry,
    /// never `maxLength` or other dialect-specific words. fails_when=the
    /// injection grows a keyword a strict provider might reject.
    #[test]
    fn injected_schemas_pass_strict_provider_validation() {
        let battery = [
            serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "lines": { "type": "array", "items": { "type": "integer" } },
                    "mode": { "type": "string", "enum": ["a", "b"], "description": "d" }
                },
                "required": ["path"]
            }),
            serde_json::json!({}),
            serde_json::json!({
                "type": "object",
                "properties": { "purpose": { "type": "string", "description": "mine" } },
                "required": []
            }),
        ];
        let policy = PurposePolicy {
            default_required: true,
            ..Default::default()
        };
        for mut schema in battery {
            policy.inject("edit_file", &mut schema);
            let foreign = foreign_keywords(&schema);
            assert!(
                foreign.is_empty(),
                "injected schema must stay strict-safe, found {foreign:?}: {schema}"
            );
        }
    }

    /// protects: the validator itself has teeth — the exact keyword class
    /// that killed claurst (`maxLength`) is reported. fails_when=the
    /// validator goes blind and every schema "passes".
    #[test]
    fn the_strict_validator_rejects_dialect_keywords() {
        let bad = serde_json::json!({
            "type": "object",
            "properties": { "purpose": { "type": "string", "maxLength": 200 } }
        });
        let foreign = foreign_keywords(&bad);
        assert_eq!(foreign, vec!["maxLength".to_string()]);
    }
}
