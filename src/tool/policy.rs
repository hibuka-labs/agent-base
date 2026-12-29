use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;

use super::{Content, ToolContext};
use crate::types::{AgentResult, ApprovalRequest, RiskLevel};

/// Decision returned by [`ToolPolicy::before_call`] to control tool execution.
///
/// This extends the simple Ok/Err model with the ability to modify tool
/// arguments before execution — enabling hooks that auto-inject flags,
/// rewrite paths, or sanitize inputs without blocking the call.
#[derive(Clone, Debug)]
pub enum ToolDecision {
    /// Proceed with the original arguments.
    Proceed,
    /// Block the tool call entirely. The string is surfaced to the LLM as an
    /// error message so it can correct its approach.
    Block(String),
    /// Proceed, but replace the tool's arguments with the provided value.
    /// The tool executes as if the LLM had sent `modified_args` originally.
    Modify(Value),
}

/// Policy-based control over tool execution.
///
/// Implement this trait to customise how tools are approved, monitored, and
/// validated during an agent run. The pipeline calls each hook at a specific
/// point in the tool lifecycle:
///
/// ```text
/// evaluate_approval  →  before_call  →  (tool executes)  →  after_call
/// ```
///
/// # Example: auto-approve read-only tools
///
/// ```ignore
/// struct ReadOnlyPolicy;
///
/// #[async_trait]
/// impl ToolPolicy for ReadOnlyPolicy {
///     async fn evaluate_approval(&self, tool_name: &str, _args: &Value) -> Option<ApprovalRequest> {
///         if tool_name == "read_file" || tool_name == "search" {
///             None  // auto-approve — no prompt for user
///         } else {
///             Some(ApprovalRequest { message: format!("Allow {}?", tool_name) })
///         }
///     }
/// }
/// ```
///
/// All hooks have default no-op implementations, so you only need to override
/// the ones you care about.
#[async_trait]
pub trait ToolPolicy: Send + Sync {
    /// Called **before** every tool call.
    ///
    /// Return `None` to auto-approve (skip the approval handler entirely).
    /// Return `Some(ApprovalRequest)` to defer to the configured
    /// [`ApprovalHandler`](crate::ApprovalHandler).
    ///
    /// This is the primary hook for implementing permission guards — for
    /// example, auto-approving read-only operations while prompting for
    /// destructive ones.
    async fn evaluate_approval(&self, tool_name: &str, args: &Value) -> Option<ApprovalRequest>;

    /// Called immediately **before** a tool executes, after approval has been
    /// granted (or auto-approved).
    ///
    /// Return a [`ToolDecision`] to control execution:
    /// - `ToolDecision::Proceed` — execute with the original arguments (default).
    /// - `ToolDecision::Block(msg)` — cancel the call; `msg` is sent to the LLM.
    /// - `ToolDecision::Modify(new_args)` — execute with replacement arguments.
    ///
    /// Use `Modify` for:
    /// - Auto-injecting flags (e.g. `--no-color` to shell commands).
    /// - Path normalization or sandboxing.
    /// - Sanitizing inputs before execution.
    fn before_call(
        &self,
        tool_name: &str,
        args: &Value,
        ctx: &ToolContext,
    ) -> AgentResult<ToolDecision> {
        let _ = (tool_name, args, ctx);
        Ok(ToolDecision::Proceed)
    }

    /// Called immediately **after** a tool executes, before the result is
    /// returned to the LLM.
    ///
    /// **Note:** When [`ToolDecision::Modify`] is used in `before_call`, the
    /// `args` parameter here reflects the **modified** arguments, not the
    /// original ones from the LLM.
    ///
    /// Use this for:
    /// - Output scrubbing / redaction (strip secrets from tool results).
    /// - Truncation or formatting of large outputs.
    /// - Recording metrics or audit trails.
    ///
    /// The `result` is the raw [`Vec<Content>`](Content) produced by the tool.
    /// You can inspect it but not modify it through this hook — if you need to
    /// transform the output, use a middleware instead.
    ///
    /// Return an `Err` to **reject** the result. The error message is surfaced
    /// to the LLM.
    fn after_call(
        &self,
        tool_name: &str,
        args: &Value,
        result: &[Content],
        ctx: &ToolContext,
    ) -> AgentResult<()> {
        let _ = (tool_name, args, result, ctx);
        Ok(())
    }

    /// Called right after [`Self::after_call`] on the success path; a returned
    /// line is appended to the tool result as one more text content. This is
    /// the only output-shaping right a policy gets: after_call can observe but
    /// not modify, and a harness that mounts tools on events needs to say so
    /// in-band (a silent mount is easy to miss mid-session). Keep it one line.
    fn after_call_hint(
        &self,
        _tool_name: &str,
        _args: &Value,
        _result: &[Content],
        _ctx: &ToolContext,
    ) -> Option<String> {
        None
    }
}

/// One registered policy in a [`PolicyChain`].
struct PolicyEntry {
    priority: i32,
    order: usize,
    policy: Arc<dyn ToolPolicy>,
}

/// Composes multiple [`ToolPolicy`] values into one: priority descending
/// (larger runs first), registration order breaking ties. Semantics:
///
/// - `evaluate_approval`: first `Some` wins and short-circuits.
/// - `before_call`: runs in order, feeding each `Modify`'s args into the next
///   hook; `Block` returns immediately; returns `Modify(final)` if any hook
///   modified, else `Proceed`.
/// - `after_call`: runs in order, first `Err` short-circuits.
/// - `after_call_hint`: collects every `Some` in order, joined by `"\n"`.
pub struct PolicyChain {
    entries: Vec<PolicyEntry>,
}

impl PolicyChain {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    pub fn push(mut self, priority: i32, policy: Arc<dyn ToolPolicy>) -> Self {
        let order = self.entries.len();
        self.entries.push(PolicyEntry {
            priority,
            order,
            policy,
        });
        self.entries
            .sort_by(|a, b| b.priority.cmp(&a.priority).then(a.order.cmp(&b.order)));
        self
    }
}

impl Default for PolicyChain {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl ToolPolicy for PolicyChain {
    async fn evaluate_approval(&self, tool_name: &str, args: &Value) -> Option<ApprovalRequest> {
        for entry in &self.entries {
            if let Some(request) = entry.policy.evaluate_approval(tool_name, args).await {
                return Some(request);
            }
        }
        None
    }

    fn before_call(
        &self,
        tool_name: &str,
        args: &Value,
        ctx: &ToolContext,
    ) -> AgentResult<ToolDecision> {
        let mut current = args.clone();
        let mut modified = false;
        for entry in &self.entries {
            match entry.policy.before_call(tool_name, &current, ctx)? {
                ToolDecision::Proceed => {}
                ToolDecision::Modify(next) => {
                    current = next;
                    modified = true;
                }
                ToolDecision::Block(msg) => return Ok(ToolDecision::Block(msg)),
            }
        }
        Ok(if modified {
            ToolDecision::Modify(current)
        } else {
            ToolDecision::Proceed
        })
    }

    fn after_call(
        &self,
        tool_name: &str,
        args: &Value,
        result: &[Content],
        ctx: &ToolContext,
    ) -> AgentResult<()> {
        for entry in &self.entries {
            entry.policy.after_call(tool_name, args, result, ctx)?;
        }
        Ok(())
    }

    fn after_call_hint(
        &self,
        tool_name: &str,
        args: &Value,
        result: &[Content],
        ctx: &ToolContext,
    ) -> Option<String> {
        let hints: Vec<String> = self
            .entries
            .iter()
            .filter_map(|entry| entry.policy.after_call_hint(tool_name, args, result, ctx))
            .collect();
        if hints.is_empty() {
            None
        } else {
            Some(hints.join("\n"))
        }
    }
}

/// A [`ToolPolicy`] that requires approval for every tool call.
///
/// Combined with a deny-all approval handler, this denies every tool for the
/// agent that carries it. Used by multi-agent runtimes as a fallback when a
/// child should have "no permission" but its parent has no [`ToolPolicy`] of
/// its own to inherit (so there is no notion of which tools are "dangerous").
#[derive(Debug, Clone, Default)]
pub struct DenyAllToolPolicy;

#[async_trait]
impl ToolPolicy for DenyAllToolPolicy {
    async fn evaluate_approval(&self, tool_name: &str, _args: &Value) -> Option<ApprovalRequest> {
        Some(ApprovalRequest {
            title: format!("Permission required: {tool_name}"),
            message: format!("This agent has no permission to call `{tool_name}`."),
            action_key: None,
            risk_level: RiskLevel::Destructive,
            raw: None,
            source: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Minimal policy that auto-approves everything; exercises the default
    /// no-op `before_call` / `after_call` hooks.
    struct NoopPolicy;

    #[async_trait]
    impl ToolPolicy for NoopPolicy {
        async fn evaluate_approval(
            &self,
            _tool_name: &str,
            _args: &Value,
        ) -> Option<ApprovalRequest> {
            None
        }
    }

    #[test]
    fn default_hooks_are_noop() {
        let p = NoopPolicy;
        let ctx = ToolContext::for_test();
        let args = json!({ "x": 1 });
        // before_call now returns ToolDecision::Proceed by default
        let decision = p.before_call("echo", &args, &ctx).unwrap();
        assert!(matches!(decision, ToolDecision::Proceed));
        assert!(p.after_call("echo", &args, &[], &ctx).is_ok());
    }

    #[tokio::test]
    async fn deny_all_policy_requires_approval_for_every_tool() {
        let p = DenyAllToolPolicy;
        let req = p
            .evaluate_approval("any_tool", &json!({}))
            .await
            .expect("every tool should require approval");
        assert_eq!(req.risk_level, RiskLevel::Destructive);
        assert!(req.title.contains("any_tool"));
    }

    // ── PolicyChain ─────────────────────────────────────────────────────

    /// Records every hook call in a shared log and returns scripted verdicts.
    struct ScriptedPolicy {
        name: &'static str,
        log: Arc<std::sync::Mutex<Vec<String>>>,
        approval: Option<&'static str>,
        before: Option<ToolDecision>,
        after_err: Option<&'static str>,
        hint: Option<&'static str>,
    }

    impl ScriptedPolicy {
        fn new(name: &'static str, log: Arc<std::sync::Mutex<Vec<String>>>) -> ScriptedPolicy {
            ScriptedPolicy {
                name,
                log,
                approval: None,
                before: None,
                after_err: None,
                hint: None,
            }
        }
    }

    #[async_trait]
    impl ToolPolicy for ScriptedPolicy {
        async fn evaluate_approval(
            &self,
            _tool_name: &str,
            _args: &Value,
        ) -> Option<ApprovalRequest> {
            self.log
                .lock()
                .unwrap()
                .push(format!("approval:{}", self.name));
            self.approval.map(|title| ApprovalRequest {
                title: title.to_string(),
                message: title.to_string(),
                action_key: None,
                risk_level: RiskLevel::Sensitive,
                raw: None,
                source: None,
            })
        }

        fn before_call(
            &self,
            _tool_name: &str,
            args: &Value,
            _ctx: &ToolContext,
        ) -> AgentResult<ToolDecision> {
            self.log
                .lock()
                .unwrap()
                .push(format!("before:{}:{args}", self.name));
            Ok(self.before.clone().unwrap_or(ToolDecision::Proceed))
        }

        fn after_call(
            &self,
            _tool_name: &str,
            _args: &Value,
            _result: &[Content],
            _ctx: &ToolContext,
        ) -> AgentResult<()> {
            self.log
                .lock()
                .unwrap()
                .push(format!("after:{}", self.name));
            match self.after_err {
                Some(msg) => Err(crate::types::AgentError::ToolBlocked {
                    tool: self.name.to_string(),
                    msg: msg.to_string(),
                }),
                None => Ok(()),
            }
        }

        fn after_call_hint(
            &self,
            _tool_name: &str,
            _args: &Value,
            _result: &[Content],
            _ctx: &ToolContext,
        ) -> Option<String> {
            self.hint.map(str::to_string)
        }
    }

    fn arc(policy: ScriptedPolicy) -> Arc<dyn ToolPolicy> {
        Arc::new(policy)
    }

    #[tokio::test]
    async fn chain_runs_by_priority_desc_then_registration_order() {
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut low = ScriptedPolicy::new("low", log.clone());
        low.approval = Some("low");
        let mut first = ScriptedPolicy::new("first", log.clone());
        first.approval = None;
        let mut second = ScriptedPolicy::new("second", log.clone());
        second.approval = None;
        let mut high = ScriptedPolicy::new("high", log.clone());
        high.approval = None;

        let chain = PolicyChain::new()
            .push(0, arc(low))
            .push(10, arc(first))
            .push(10, arc(second))
            .push(50, arc(high));
        let ctx = ToolContext::for_test();
        assert!(chain.before_call("t", &json!({}), &ctx).is_ok());
        assert_eq!(
            *log.lock().unwrap(),
            vec![
                "before:high:{}",
                "before:first:{}",
                "before:second:{}",
                "before:low:{}"
            ]
        );
        let req = chain.evaluate_approval("t", &json!({})).await;
        assert_eq!(req.expect("low asked").title, "low");
        assert_eq!(
            log.lock()
                .unwrap()
                .iter()
                .filter(|l| l.starts_with("approval:"))
                .count(),
            4,
            "all approvals are asked until a Some is found"
        );
    }

    #[test]
    fn chain_before_call_threads_modify_and_stops_on_block() {
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ctx = ToolContext::for_test();

        let mut add = ScriptedPolicy::new("add", log.clone());
        add.before = Some(ToolDecision::Modify(json!({"n": 1})));
        let mut bump = ScriptedPolicy::new("bump", log.clone());
        bump.before = Some(ToolDecision::Modify(json!({"n": 2})));

        let chain = PolicyChain::new().push(20, arc(add)).push(10, arc(bump));
        match chain.before_call("t", &json!({}), &ctx).unwrap() {
            ToolDecision::Modify(v) => assert_eq!(v, json!({"n": 2})),
            other => panic!("expected threaded Modify, got {other:?}"),
        }
        let entries = log.lock().unwrap().clone();
        assert_eq!(entries[0], "before:add:{}");
        assert_eq!(
            entries[1], "before:bump:{\"n\":1}",
            "the second hook sees the first hook's modified args"
        );

        let log2 = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut block = ScriptedPolicy::new("block", log2.clone());
        block.before = Some(ToolDecision::Block("no".to_string()));
        let mut never = ScriptedPolicy::new("never", log2.clone());
        never.before = Some(ToolDecision::Modify(json!({"x": 1})));
        let chain = PolicyChain::new().push(20, arc(block)).push(10, arc(never));
        match chain.before_call("t", &json!({}), &ctx).unwrap() {
            ToolDecision::Block(msg) => assert_eq!(msg, "no"),
            other => panic!("expected Block, got {other:?}"),
        }
        assert_eq!(
            *log2.lock().unwrap(),
            vec!["before:block:{}"],
            "Block short-circuits the remaining policies"
        );
    }

    #[test]
    fn chain_after_call_short_circuits_on_err_and_joins_hints_in_order() {
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let ctx = ToolContext::for_test();
        let mut first = ScriptedPolicy::new("first", log.clone());
        first.after_err = Some("first failed");
        let second = ScriptedPolicy::new("second", log.clone());
        let chain = PolicyChain::new()
            .push(20, arc(first))
            .push(10, arc(second));
        assert!(chain.after_call("t", &json!({}), &[], &ctx).is_err());
        assert_eq!(*log.lock().unwrap(), vec!["after:first"]);

        let log3 = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut a = ScriptedPolicy::new("a", log3.clone());
        a.hint = Some("hint-a");
        let b = ScriptedPolicy::new("b", log3.clone());
        let mut c = ScriptedPolicy::new("c", log3.clone());
        c.hint = Some("hint-c");
        let chain = PolicyChain::new()
            .push(30, arc(a))
            .push(20, arc(b))
            .push(10, arc(c));
        assert_eq!(
            chain.after_call_hint("t", &json!({}), &[], &ctx).as_deref(),
            Some("hint-a\nhint-c")
        );
    }

    #[tokio::test]
    async fn chain_evaluate_approval_first_some_wins_and_short_circuits() {
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut miss = ScriptedPolicy::new("miss", log.clone());
        miss.approval = None;
        let mut hit = ScriptedPolicy::new("hit", log.clone());
        hit.approval = Some("hit");
        let mut never = ScriptedPolicy::new("never", log.clone());
        never.approval = Some("never");
        let chain = PolicyChain::new()
            .push(30, arc(miss))
            .push(20, arc(hit))
            .push(10, arc(never));
        let req = chain.evaluate_approval("t", &json!({})).await;
        assert_eq!(req.expect("hit asks").title, "hit");
        assert_eq!(
            *log.lock().unwrap(),
            vec!["approval:miss", "approval:hit"],
            "the first Some wins and the rest are never asked"
        );
    }

    #[tokio::test]
    async fn empty_chain_is_neutral_on_every_hook() {
        let chain = PolicyChain::new();
        let ctx = ToolContext::for_test();
        assert!(chain.evaluate_approval("t", &json!({})).await.is_none());
        assert!(matches!(
            chain.before_call("t", &json!({}), &ctx).unwrap(),
            ToolDecision::Proceed
        ));
        assert!(chain.after_call("t", &json!({}), &[], &ctx).is_ok());
        assert!(chain.after_call_hint("t", &json!({}), &[], &ctx).is_none());
    }
}
