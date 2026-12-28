//! `ToolSearch`: the model opens a tool that was named in the roster but not
//! mounted.
//!
//! One call to open, and it stays open for the session (see [`ToolActivation`]).
//! The tool hands back the full wire definition — description and schema — so
//! the next call is made against the real shape and not a guess from the name.
//!
//! **Why it reads the shared catalog instead of the registry.** Looking the
//! tool up live would mean taking the registry lock from inside a call, which
//! is the pattern that deadlocked before (`ToolEngine::tools_handle`'s docs).
//! The catalog ([`ToolRegistry::tool_defs`](super::ToolRegistry::tool_defs))
//! is filled as tools register — every name with its exposure, resident tools
//! included — so this opener can say "already mounted" for the tools the
//! model already has and never answers "not mountable" about a name that
//! exists (session 20261226_d7fc5a74: `Edit` read as missing while it was
//! mounted the whole session).

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::types::{AgentError, AgentResult};

use super::{Content, SharedToolDefs, Tool, ToolActivation, ToolContext, ToolExposure};

/// Opens one of the tools the roster names but does not mount.
pub struct ToolSearch {
    activation: ToolActivation,
    /// The registry's shared wire catalog
    /// ([`ToolRegistry::tool_defs`](super::ToolRegistry::tool_defs)): name ->
    /// (effective exposure, rendered definition).
    ///
    /// Tools can register long after this opener is built (a factory inside
    /// `build`, a plugin, a product's late mount), and resident tools are no
    /// different — the catalog fills itself as everything lands, so every name
    /// gets a truthful verdict no matter when its tool arrived. Set once after
    /// build; `None` in tests with no registry.
    defs: std::sync::OnceLock<SharedToolDefs>,
}

impl ToolSearch {
    /// The opener is wired to the registry's shared catalog after build
    /// ([`Self::set_defs`]); until then it knows no names.
    pub fn new(activation: ToolActivation) -> Arc<Self> {
        Arc::new(Self {
            activation,
            defs: std::sync::OnceLock::new(),
        })
    }

    /// Hand this opener the registry's shared wire catalog so every name —
    /// resident, deferred, or late — gets a truthful answer. Idempotent; the
    /// first call wins.
    pub fn set_defs(&self, defs: SharedToolDefs) {
        let _ = self.defs.set(defs);
    }

    /// The catalog is the one source of truth. Hand-fed candidate lists are
    /// how a resident tool once read as "not mountable" (session
    /// 20261226_d7fc5a74): they never carried resident names.
    fn lookup(&self, name: &str) -> Option<(ToolExposure, Value)> {
        let defs = self.defs.get()?;
        defs.read()
            .expect("tool-defs lock poisoned")
            .get(name)
            .cloned()
    }

    /// Every known name split by what the model can do with it, sorted;
    /// `Hidden` names stay out of the listing — internal plumbing is not in
    /// the roster.
    fn known_by_exposure(&self) -> (Vec<String>, Vec<String>) {
        let mut direct = Vec::new();
        let mut openable = Vec::new();
        if let Some(defs) = self.defs.get() {
            for (name, (exposure, _)) in defs.read().expect("tool-defs lock poisoned").iter() {
                match exposure {
                    ToolExposure::Direct => direct.push(name.clone()),
                    ToolExposure::Deferred => openable.push(name.clone()),
                    ToolExposure::Hidden => {}
                }
            }
        }
        direct.sort_unstable();
        openable.sort_unstable();
        (direct, openable)
    }
}

#[async_trait]
impl Tool for ToolSearch {
    fn name(&self) -> &'static str {
        "ToolSearch"
    }

    fn description(&self) -> &'static str {
        "Mount a tool whose schema is not loaded yet.\n\n\
         Some tools are named in the system message but their schemas are NOT loaded — until\n\
         they are, only the name is known, and calling one fails: there is no parameter\n\
         schema to call it with. This tool loads it.\n\
         Pass the tool's name exactly as the roster spells it, or pass several in `names`\n\
         to open a whole group in one call (a family like the browser set arrives together,\n\
         one round trip instead of N). The result is each tool's full description and\n\
         argument schema, and from your next turn on they are callable exactly like any\n\
         tool already in your list. Tools you opened this way drop back to the roster at\n\
         the next window rotation (a tool with an open handle keeps its slot until the\n\
         handle closes; an idle tool drops back after a while) — tools already in your\n\
         list never drop and never need reopening.\n\
         A name that is already mounted comes back saying so. A name that does not exist\n\
         comes back listing the tools that do, always-on and openable. Do not open a\n\
         capability on the chance it comes in handy: every mounted tool is sent on every\n\
         later request."
    }

    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The tool name exactly as the roster spells it."
                },
                "names": {
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Several tool names to open in one call (a group like the browser set)."
                }
            },
            "anyOf": [{ "required": ["name"] }, { "required": ["names"] }],
            "additionalProperties": false,
        })
    }

    /// Exposure is `Direct`: this one must always be on the wire, or nothing can
    /// ever be opened.
    fn exposure(&self) -> ToolExposure {
        ToolExposure::Direct
    }

    async fn call(&self, args: &Value, _ctx: &ToolContext) -> AgentResult<Vec<Content>> {
        let single = args
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let batch: Vec<&str> = args
            .get("names")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        if single.is_some() && !batch.is_empty() {
            return Err(AgentError::ToolArgsInvalid {
                name: self.name().to_string(),
                raw: "pass exactly one of `name` or `names`, not both".to_string(),
            });
        }
        let mut names: Vec<&str> = Vec::new();
        if let Some(name) = single {
            names.push(name);
        }
        for name in batch {
            if !names.contains(&name) {
                names.push(name);
            }
        }
        if names.is_empty() {
            return Err(AgentError::ToolArgsInvalid {
                name: self.name().to_string(),
                raw: "missing field `name` (one tool) or `names` (a batch) — pass tool names exactly as the roster spells them".to_string(),
            });
        }
        let sections: Vec<String> = names.iter().map(|name| self.resolve_one(name)).collect();
        Ok(vec![Content::text(sections.join("\n\n"))])
    }
}

impl ToolSearch {
    /// One name's verdict and, when mountable, its definition — the exact
    /// per-name narrative the single form always produced; the batch form is
    /// these sections joined.
    fn resolve_one(&self, name: &str) -> String {
        let Some((exposure, definition)) = self.lookup(name) else {
            let (direct, openable) = self.known_by_exposure();
            let list = |names: &[String]| {
                if names.is_empty() {
                    "(none)".to_string()
                } else {
                    names.join(", ")
                }
            };
            return format!(
                "No tool named `{name}`. Tools you can call now: {}. Tools you can open \
                 with `ToolSearch`: {}.",
                list(&direct),
                list(&openable)
            );
        };
        match exposure {
            ToolExposure::Hidden => {
                format!("`{name}` is internal and is not mountable. It is not in the roster.")
            }
            ToolExposure::Direct => format!("`{name}` is already mounted — call it directly."),
            ToolExposure::Deferred => {
                let first_open = self.activation.activate(name);
                let status = if first_open {
                    "mounted"
                } else {
                    "already mounted"
                };
                format!(
                    "`{name}` {status}. Call it from the next turn on, with these arguments:\n{}",
                    serde_json::to_string_pretty(&definition).unwrap_or_default()
                )
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use super::*;
    use crate::engine::EventBus;
    use crate::tool::{ExecClock, ToolRegistry};
    use crate::types::SessionId;
    use serde_json::json;

    fn test_context() -> ToolContext {
        let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
        ToolContext {
            session_id: SessionId::new(0),
            user_event_tx: tx,
            llm_client: None,
            session_store: None,
            language: crate::types::Language::En,
            cancel_token: tokio_util::sync::CancellationToken::new(),
            max_output_chars: None,
            exec_clock: ExecClock::default(),
            waiting_for_human: Arc::new(AtomicBool::new(false)),
            event_bus: EventBus::new(1),
        }
    }

    /// A minimal registered tool. The tests drive the real registry path
    /// (`register_arc`/`defer`) and the registry's shared catalog — hand-fed
    /// candidate lists are exactly what hid the resident-tool bug (session
    /// 20261226_d7fc5a74: `ToolSearch {"name":"Edit"}` answered "not
    /// mountable" while Edit was mounted the whole session).
    struct Stub {
        name: &'static str,
        blurb: &'static str,
        exposure: ToolExposure,
    }

    #[async_trait]
    impl Tool for Stub {
        fn name(&self) -> &'static str {
            self.name
        }
        fn description(&self) -> &'static str {
            self.blurb
        }
        fn schema(&self) -> Value {
            json!({"type": "object", "properties": {"url": {"type": "string"}}})
        }
        fn exposure(&self) -> ToolExposure {
            self.exposure.clone()
        }
        async fn call(&self, _args: &Value, _ctx: &ToolContext) -> AgentResult<Vec<Content>> {
            Ok(vec![Content::text("stub")])
        }
    }

    /// Production shape: tools land in a [`ToolRegistry`], the opener reads
    /// the registry's shared catalog, and nothing is hand-fed.
    fn registry_backed_tool() -> (ToolSearch, ToolActivation, ToolRegistry) {
        let mut registry = ToolRegistry::default();
        registry.register(Stub {
            name: "Edit",
            blurb: "Edit a file in place.",
            exposure: ToolExposure::Direct,
        });
        registry.register(Stub {
            name: "always_here",
            blurb: "Always on the wire.",
            exposure: ToolExposure::Direct,
        });
        registry.register(Stub {
            name: "browser_navigate",
            blurb: "Open a URL in the browser.",
            exposure: ToolExposure::Direct,
        });
        registry.defer("browser_navigate");
        registry.register(Stub {
            name: "internal",
            blurb: "Internal plumbing.",
            exposure: ToolExposure::Hidden,
        });
        let activation = ToolActivation::new();
        let tool = ToolSearch::new(activation.clone());
        tool.set_defs(registry.tool_defs());
        // `ToolSearch::new` returns Arc; unwrap for the tests to own the value.
        let tool = Arc::try_unwrap(tool).ok().expect("single owner in tests");
        (tool, activation, registry)
    }

    async fn call(tool: &ToolSearch, args: Value) -> String {
        let ctx = test_context();
        let out = tool.call(&args, &ctx).await.expect("call succeeds");
        out.iter()
            .map(|c| match c {
                Content::Text { text } => text.clone(),
                _ => String::new(),
            })
            .collect()
    }

    /// Value: protects=the one thing the tool exists for — an opened tool must
    /// be callable afterwards and its shape must come from us, not from the
    /// model's reading of its name; fails_when=opening changes nothing, or
    /// returns something other than the real definition. why_new=the tool is
    /// new. seam=roster -> request; no_claim=that the model will read it.
    #[tokio::test]
    async fn opening_a_tool_mounts_it_and_hands_back_its_shape() {
        let (tool, activation, _registry) = registry_backed_tool();
        let out = call(&tool, json!({"name": "browser_navigate"})).await;
        assert!(
            activation.is_active("browser_navigate"),
            "opening must stick for the session"
        );
        assert!(out.contains("mounted"), "say what happened: {out}");
        assert!(
            out.contains("\"url\""),
            "and hand back the real arguments, not just the name: {out}"
        );
    }

    /// Value: protects=the model against a confidently wrong guess — a name
    /// that is not mountable must come back with the list, because a silent
    /// success leaves it calling a tool that never arrived; fails_when=an
    /// unknown name is accepted. why_new=the tool is new. seam=roster; no_claim=
    /// that the list is the only way to discover names.
    #[tokio::test]
    async fn an_unknown_name_is_refused_with_the_real_ones() {
        let (tool, _activation, _registry) = registry_backed_tool();
        let out = call(&tool, json!({"name": "browser_nav"})).await;
        assert!(out.contains("No tool named `browser_nav`"), "{out}");
        assert!(
            out.contains("browser_navigate"),
            "the answer must name the tool it meant: {out}"
        );
        assert!(
            out.contains("always_here"),
            "and the always-on tools it can call right now: {out}"
        );
        assert!(
            !out.contains("internal"),
            "internal tools are not in the roster and must not be listed: {out}"
        );
    }

    /// Value: protects=the reason `Hidden` exists — internal plumbing must stay
    /// internal, and a roster-shaped hole must not become a way in;
    /// fails_when=an internal tool can be mounted. why_new=the tool is new.
    /// seam=exposure policy; no_claim=that no other path reaches a hidden tool.
    #[tokio::test]
    async fn an_internal_tool_cannot_be_mounted() {
        let (tool, activation, _registry) = registry_backed_tool();
        let out = call(&tool, json!({"name": "internal"})).await;
        assert!(out.contains("not mountable"), "{out}");
        assert!(!activation.is_active("internal"), "and nothing was opened");
    }

    /// Value: protects=a turn the model could have spent working — a mounted
    /// tool is already on the wire, so asking again must not read as success
    /// and cost another round; fails_when=re-opening reports a fresh mount.
    /// why_new=the tool is new. seam=session state; no_claim=about a session
    /// where the tool was unmounted by other means.
    #[tokio::test]
    async fn opening_twice_is_reported_as_already_mounted() {
        let (tool, _activation, _registry) = registry_backed_tool();
        call(&tool, json!({"name": "browser_navigate"})).await;
        let out = call(&tool, json!({"name": "browser_navigate"})).await;
        assert!(out.contains("already mounted"), "{out}");
    }

    /// Value: protects=the model's picture of its own toolset — a resident
    /// tool rides every request and never needs opening, so asking must say
    /// "already mounted", never "not mountable" (session 20261226_d7fc5a74:
    /// `ToolSearch {"name":"Edit"}` answered "not mountable" and the model,
    /// believing it had lost Edit, rewrote files through shell heredocs);
    /// fails_when=a resident name reads as missing. why_new=the verdict was
    /// unreachable in production — the old tests hand-fed Direct names the
    /// build never provides. seam=catalog -> verdict.
    #[tokio::test]
    async fn an_already_mounted_tool_is_said_to_be() {
        let (tool, activation, _registry) = registry_backed_tool();
        let out = call(&tool, json!({"name": "always_here"})).await;
        assert!(out.contains("already mounted"), "{out}");
        assert!(
            !out.contains("not mountable"),
            "a resident tool must never read as missing: {out}"
        );
        assert!(
            !activation.is_active("always_here"),
            "a Direct tool needs no activation entry"
        );
    }

    /// Value: protects=the catalog's claim to be the truth — a name that was
    /// removed (a face trim, a plugin unload) must stop being offered, or the
    /// opener sells a mount that cannot arrive; fails_when=a removed name    /// still answers with a definition. why_new=the catalog now holds every
    /// registered tool. seam=registry -> catalog.
    #[tokio::test]
    async fn a_removed_tool_is_no_longer_offered() {
        let (tool, _activation, mut registry) = registry_backed_tool();
        registry.remove("browser_navigate");
        let out = call(&tool, json!({"name": "browser_navigate"})).await;
        assert!(
            out.contains("No tool named `browser_navigate`"),
            "a removed name must read as gone: {out}"
        );
    }

    /// Value: protects=the roster's promise for tools that register late (a
    /// factory inside build, a plugin, a product's late mount) — the opener
    /// must serve them from the registry's shared catalog instead of answering
    /// "not mountable"; fails_when=a late-registered deferred tool cannot be
    /// opened. why_new=session 20261121_f984398e: `CloseAgent` came back
    /// "not mountable" because its tool registered after the candidates were
    /// built. seam=registry catalog -> opener; no_claim=about which tools
    /// should be late.
    #[tokio::test]
    async fn a_late_registered_deferred_tool_is_openable() {
        let (tool, activation, mut registry) = registry_backed_tool();
        // Same timing as the incident: the mark and the registration both
        // land after the opener was built.
        registry.defer("CloseAgent");
        registry.register(Stub {
            name: "CloseAgent",
            blurb: "Close a sub-agent.",
            exposure: ToolExposure::Direct,
        });
        let out = call(&tool, json!({"name": "CloseAgent"})).await;
        assert!(
            activation.is_active("CloseAgent"),
            "opening must stick for the session: {out}"
        );
        assert!(out.contains("mounted"), "{out}");
        assert!(
            out.contains("Close a sub-agent"),
            "hand back the real definition, not just the name: {out}"
        );
    }

    /// Value: protects=the arg contract — a call with no name is a mistake the
    /// model can correct if we say so, and an empty name is not a name;
    /// fails_when=both are accepted and quietly do nothing.
    /// why_new=the tool is new. seam=args.
    #[tokio::test]
    async fn a_missing_name_says_what_is_missing() {
        let (tool, _activation, _registry) = registry_backed_tool();
        let err = tool.call(&json!({}), &test_context()).await;
        let msg = format!("{:?}", err.expect_err("no name is an error"));
        assert!(
            msg.contains("`name`"),
            "the error must name the field: {msg}"
        );
    }

    /// Value: protects=N round trips a group would otherwise cost — a batch
    /// call opens every name in one turn and hands back every shape;
    /// fails_when=only the first name mounts or a shape is dropped.
    /// why_new=the batch form is new (D4). seam=roster -> request.
    #[tokio::test]
    async fn a_batch_of_names_opens_the_whole_group_in_one_call() {
        let (tool, activation, mut registry) = registry_backed_tool();
        registry.defer("CloseAgent");
        registry.register(Stub {
            name: "CloseAgent",
            blurb: "Close a sub-agent.",
            exposure: ToolExposure::Direct,
        });
        let out = call(&tool, json!({"names": ["browser_navigate", "CloseAgent"]})).await;
        assert!(
            activation.is_active("browser_navigate"),
            "first name mounts: {out}"
        );
        assert!(
            activation.is_active("CloseAgent"),
            "second name mounts: {out}"
        );
        assert!(
            out.contains("\"url\""),
            "first shape rides the answer: {out}"
        );
        assert!(out.contains("Close a sub-agent"), "second shape too: {out}");
    }

    /// Value: protects=the arg contract's union shape (same as
    /// `path`/`paths`) — a call carrying both fields is ambiguous and must
    /// fail loudly, never silently prefer one; an empty batch is not a
    /// batch. fails_when=both fields are accepted or `[]` does nothing
    /// quietly. why_new=the union is new.
    #[tokio::test]
    async fn name_and_names_are_exactly_one_of() {
        let (tool, _activation, _registry) = registry_backed_tool();
        let err = tool
            .call(
                &json!({"name": "browser_navigate", "names": ["CloseAgent"]}),
                &test_context(),
            )
            .await;
        let msg = format!("{:?}", err.expect_err("both fields is an error"));
        assert!(msg.contains("exactly one"), "{msg}");

        let err = tool.call(&json!({"names": []}), &test_context()).await;
        let msg = format!("{:?}", err.expect_err("an empty batch is not a batch"));
        assert!(msg.contains("`names`"), "{msg}");
    }

    /// Value: protects=the schema-layer seal — the union rides `anyOf` and
    /// stray keys are refused, matching the file tools' seals; the empty
    /// object that used to pass `required: [name]`-less shapes cannot slip
    /// through. fails_when=the seal is dropped. why_new=the union is new.
    #[test]
    fn the_schema_seals_the_name_union() {
        let (tool, _activation, _registry) = registry_backed_tool();
        let schema = tool.schema();
        assert_eq!(schema["additionalProperties"], json!(false));
        let branches = schema["anyOf"].as_array().expect("sealed with anyOf");
        assert_eq!(branches.len(), 2, "one branch per field: {schema}");
        assert_eq!(branches[0], json!({"required": ["name"]}));
        assert_eq!(branches[1], json!({"required": ["names"]}));
    }
}
