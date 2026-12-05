//! Purpose declaration injection (C-domain §3.1): the single throat where a
//! tool definition gains a `purpose` parameter.
//!
//! The kernel holds the mechanism, the product holds the classification: a
//! [`PurposePolicy`] carries the product's three verdict columns —
//! [`PurposeVerdict::Required`] (declare and demand), [`PurposeVerdict::Optional`]
//! (declare, don't demand), [`PurposeVerdict::Exempt`] (declare nothing).
//! phimint builds it from its classification table (display_class), so this
//! module never learns which tools are writes.
//!
//! Injection body is one property — `{"type": "string", "description": …}` —
//! and deliberately no `maxLength`: schema-keyword dialect differences are a
//! known wire hazard (unknown keyword => whole request 400). Length discipline
//! is prompt guidance + audit-side truncation. The one-line description is a
//! product decision (2026-12-04, B-3 案一): "required + zero explanation =
//! the model guesses"; its cost is bounded because only the classified tiers
//! see it.

use std::collections::HashSet;

use serde_json::Value;

/// The injected parameter name. jcode calls the same idea `intent`; ours is
/// `purpose` (D2: generic word, avoids the intent-router name clash).
pub const PURPOSE_FIELD: &str = "purpose";

/// The verdict for one tool's `purpose` declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PurposeVerdict {
    /// Inject `purpose` and name it in `required` — heavy calls whose intent
    /// is invisible before they run (shell, delegation, executable code, kill).
    Required,
    /// Inject `purpose` as an optional property — a voluntary intent channel
    /// for calls whose intent is already visible (the diff, the cell code,
    /// the consent dialog). A call that skips it is recorded `unstated`.
    Optional,
    /// Inject nothing — reads and trivial queries.
    Exempt,
}

/// Which tool names declare [`PURPOSE_FIELD`] and how (three columns).
///
/// Classification lives in the product's table; this is only the verdict
/// carrier. `default_required` is the fail-safe (a new tool is a write until
/// explicitly downgraded): phimint sets it, generic users leave the policy
/// off entirely and see no injection at all.
#[derive(Clone, Debug, Default)]
pub struct PurposePolicy {
    /// Tool names that must declare purpose (the required slot is filled).
    pub required: HashSet<String>,
    /// Tool names that declare purpose voluntarily (property, no demand).
    pub optional: HashSet<String>,
    /// Tool names exempt from injection (reads / trivial queries).
    pub exempt: HashSet<String>,
    /// Verdict for names not listed in any column.
    pub default_required: bool,
}

impl PurposePolicy {
    /// Build from the product's table columns; unlisted names fail safe to
    /// `Required` when `default_required` is set (a new tool is a write
    /// until explicitly downgraded in the table).
    pub fn new(
        required: &[&str],
        optional: &[&str],
        exempt: &[&str],
        default_required: bool,
    ) -> Self {
        Self {
            required: required.iter().map(|s| (*s).to_string()).collect(),
            optional: optional.iter().map(|s| (*s).to_string()).collect(),
            exempt: exempt.iter().map(|s| (*s).to_string()).collect(),
            default_required,
        }
    }

    /// The verdict for one tool name. Precedence: explicit columns first
    /// (required > optional > exempt), then the fail-safe default.
    pub fn verdict(&self, tool: &str) -> PurposeVerdict {
        if self.required.contains(tool) {
            PurposeVerdict::Required
        } else if self.optional.contains(tool) {
            PurposeVerdict::Optional
        } else if self.exempt.contains(tool) {
            PurposeVerdict::Exempt
        } else if self.default_required {
            PurposeVerdict::Required
        } else {
            PurposeVerdict::Exempt
        }
    }

    /// Does a call to `tool` have to declare purpose?
    pub fn requires_purpose(&self, tool: &str) -> bool {
        self.verdict(tool) == PurposeVerdict::Required
    }

    /// Does a call to `tool` see a `purpose` parameter at all?
    pub fn declares_purpose(&self, tool: &str) -> bool {
        self.verdict(tool) != PurposeVerdict::Exempt
    }

    /// Inject the `purpose` property into one tool's parameter schema,
    /// honoring the verdict:
    ///
    /// 1. non-object-shaped schemas are left alone (there is no `properties`
    ///    to extend);
    /// 2. a tool that already declares `purpose` keeps its own description —
    ///    only the `required` slot is filled (and only on the Required verdict);
    /// 3. Exempt names never see injection.
    pub fn inject(&self, tool: &str, schema: &mut Value) {
        match self.verdict(tool) {
            PurposeVerdict::Required => {
                inject_purpose_property(schema, true);
            }
            PurposeVerdict::Optional => {
                inject_purpose_property(schema, false);
            }
            PurposeVerdict::Exempt => {}
        }
    }
}

/// The injected body: name says what it is; the one-line description says
/// what to write (product decision 2026-12-04, B-3 — "required + zero
/// explanation = the model guesses").
pub fn purpose_schema_property() -> Value {
    serde_json::json!({
        "type": "string",
        "description": "Why this call happens, one line (3-10 words)."
    })
}

/// The schema-level injection itself (no classification): ensure
/// `properties.purpose` exists, and — only when `demand` — that `required`
/// names it. Returns whether the schema was object-shaped and therefore
/// touched.
fn inject_purpose_property(schema: &mut Value, demand: bool) -> bool {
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
    // injection only guarantees the slot(s) the verdict demands.
    properties
        .entry(PURPOSE_FIELD)
        .or_insert_with(purpose_schema_property);

    if demand {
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

    fn required_policy() -> PurposePolicy {
        PurposePolicy {
            default_required: true,
            ..Default::default()
        }
    }

    /// protects: a required-class call must declare purpose — the property
    /// body is the typed marker and the name rides `required`, or the
    /// provider never forces the model to fill it. fails_when: the injected
    /// schema lacks the property or the required slot. why_new=the verdict
    /// tiers are new (C-domain §3.1, three columns since 2026-12-04).
    /// seam=definition -> provider request; no_claim=that models actually
    /// write good purposes.
    #[test]
    fn required_class_schema_gains_a_required_purpose() {
        let policy = required_policy();
        let mut schema = object_schema();
        policy.inject("edit_file", &mut schema);

        assert_eq!(
            schema["properties"]["purpose"],
            purpose_schema_property(),
            "injected body must be the typed marker with its one-line guide"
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
        let policy = required_policy();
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
        let policy = required_policy();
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

    /// protects: the optional tier is a declaration without a demand — the
    /// property arrives (the voluntary intent channel) but `required` never
    /// names it, so a call that skips purpose is schema-legal. fails_when:
    /// the optional tier fills the required slot (it is the required tier)
    /// or drops the property (it is the exempt tier).
    #[test]
    fn optional_class_declares_without_demanding() {
        let policy = PurposePolicy::new(&[], &["write_file"], &[], true);
        let mut schema = object_schema();
        policy.inject("write_file", &mut schema);

        assert_eq!(
            schema["properties"]["purpose"],
            purpose_schema_property(),
            "the optional tier must still carry the property"
        );
        assert_eq!(
            schema["required"],
            serde_json::json!(["path"]),
            "the optional tier must not fill the required slot"
        );
        assert!(policy.declares_purpose("write_file"));
        assert!(!policy.requires_purpose("write_file"));
    }

    /// protects: verdict precedence is pinned — a name landing in several
    /// columns resolves required > optional > exempt, never by list order.
    /// fails_when: a reclassified tool's verdict depends on hash-set luck.
    #[test]
    fn verdict_precedence_is_pinned() {
        let policy = PurposePolicy::new(
            &["ambiguous"],
            &["ambiguous", "soft"],
            &["ambiguous", "soft", "quiet"],
            true,
        );
        assert_eq!(policy.verdict("ambiguous"), PurposeVerdict::Required);
        assert_eq!(policy.verdict("soft"), PurposeVerdict::Optional);
        assert_eq!(policy.verdict("quiet"), PurposeVerdict::Exempt);
    }

    /// protects: the classification filter — exempt tools (the table's read
    /// column) get zero injection, and with `default_required` off unlisted
    /// tools get zero injection too. fails_when: a read tool's schema grows
    /// a purpose parameter. no_claim=which names are reads (the product
    /// table owns that).
    #[test]
    fn exempt_class_tools_get_no_injection() {
        let policy = PurposePolicy::new(&[], &[], &["read_file", "search"], true);
        for tool in ["read_file", "search"] {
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
    /// tool arguments always arrive as an object, so a no-arg required tool
    /// still declares purpose. fails_when: `close_agent`-shaped tools lose
    /// their purpose requirement.
    #[test]
    fn an_empty_schema_still_gains_purpose() {
        let policy = required_policy();
        let mut schema = serde_json::json!({});
        policy.inject("close_agent", &mut schema);
        assert_eq!(schema["properties"]["purpose"], purpose_schema_property());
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
    /// keywords — the typed body with its one-line `description` and a
    /// `required` entry, never `maxLength` or other dialect-specific words.
    /// fails_when=the injection grows a keyword a strict provider might
    /// reject.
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
