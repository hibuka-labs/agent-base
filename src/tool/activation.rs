//! Session-scoped tool activation: which `Deferred` tools the model has opened.
//!
//! A `Deferred` tool is named in the roster the model sees but costs no schema
//! until it is opened. Opening one is one call; keeping it open is free. See
//! `notes/tool-face-design.md` for why the roster is names-plus-a-line rather
//! than a search index.
//!
//! **Sticky for the session, removable by the harness.** The alternative —
//! closing again after each use — would charge a turn every time the model
//! reaches for it, which is exactly the cost the roster exists to avoid. The
//! harness may still close tools deliberately (a window rotation resets the
//! face; an idle sweep drops the unused) — see [`Self::deactivate`] and
//! [`Self::retain`]. Mount order is preserved throughout: the wire's tail of
//! opened tools follows open order, so a drop never reorders the survivors
//! (tool-adjustment-design §4.4 cache discipline).

use std::collections::{BTreeSet, VecDeque};
use std::sync::{Arc, RwLock};

/// Names of the `Deferred` tools the model has opened this session, in open
/// order.
///
/// Cheap to clone ([`Arc`]) so an [`crate::tool::ToolSearch`] can hold one
/// while the engine holds another.
#[derive(Clone, Default)]
pub struct ToolActivation {
    inner: Arc<RwLock<VecDeque<String>>>,
}

impl ToolActivation {
    pub fn new() -> Self {
        Self::default()
    }

    /// Open a tool for the rest of the session. Idempotent; returns whether
    /// this call is what opened it. A re-open after a harness drop lands at
    /// the back of the order again.
    pub fn activate(&self, name: &str) -> bool {
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if guard.iter().any(|n| n == name) {
            return false;
        }
        guard.push_back(name.to_string());
        true
    }

    /// Has the model opened this tool?
    pub fn is_active(&self, name: &str) -> bool {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|n| n == name)
    }

    /// Opened names in open order — what
    /// [`agent_types::ActivationContext::current_tools`] carries and what the
    /// wire's tail follows.
    pub fn snapshot(&self) -> Vec<String> {
        self.inner
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .cloned()
            .collect()
    }

    /// Close one tool again (the harness's idle sweep / face reset). Returns
    /// whether it was open. A later `activate` re-opens it at the back.
    pub fn deactivate(&self, name: &str) -> bool {
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = guard.iter().position(|n| n == name) {
            guard.remove(pos);
            true
        } else {
            false
        }
    }

    /// Keep exactly the given names, preserving the relative order of the
    /// survivors (the rotation reset's one call). Everything else drops.
    pub fn retain(&self, keep: &BTreeSet<String>) {
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        guard.retain(|n| keep.contains(n));
    }

    /// Forget everything. A new session starts closed.
    pub fn clear(&self) {
        self.inner
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Value: protects=the cost model of the whole roster — a tool opened once
    /// must stay open, or the model pays a turn each time it reaches for it and
    /// the roster saves nothing; fails_when=re-activation is required.
    /// why_new=activation is new. seam=session state; no_claim=that stickiness
    /// is right across a `/resume`, only within one running session.
    #[test]
    fn opening_a_tool_once_keeps_it_open() {
        let act = ToolActivation::new();
        assert!(
            act.activate("browser_navigate"),
            "the first open reports it"
        );
        assert!(
            !act.activate("browser_navigate"),
            "and the second is a no-op"
        );
        assert!(act.is_active("browser_navigate"), "still open");
    }

    /// Value: protects=the roster's promise that unopened tools cost nothing —
    /// a tool the model never asked for must never appear; fails_when=a closed
    /// tool reports as open. why_new=activation is new. seam=session state;
    /// no_claim=about tools activated by other means (a predicate override).
    #[test]
    fn a_tool_that_was_never_opened_stays_closed() {
        let act = ToolActivation::new();
        act.activate("a");
        assert!(!act.is_active("b"), "opening one tool opens one tool");
    }

    /// Value: protects=determinism of the tool list — the snapshot drives the
    /// wire's tail order, so it must be a stable order or the request prefix
    /// churns and prompt caching misses every turn. The order is OPEN order
    /// (tool-adjustment-design §4.4: appended at the tail, drops never reorder
    /// the survivors). fails_when=the iteration order follows the hash map or
    /// re-sorts behind the model's back. why_new=activation is new.
    /// seam=session state -> request; no_claim=that open order is required by
    /// any provider, only that it is stable and never shuffled.
    #[test]
    fn the_snapshot_is_open_order_so_the_request_prefix_is() {
        let act = ToolActivation::new();
        act.activate("zeta");
        act.activate("alpha");
        act.activate("mid");
        assert_eq!(act.snapshot(), vec!["zeta", "alpha", "mid"]);
    }

    /// Value: protects=the exit side (tool-adjustment-design §3.2) — a drop is
    /// a real drop, survivors keep their relative order, and a re-open lands
    /// at the back. fails_when=deactivate is a no-op or retain re-orders.
    /// why_new=the exit side is new.
    #[test]
    fn drops_and_order_survive_the_exit_side() {
        let act = ToolActivation::new();
        act.activate("a");
        act.activate("b");
        act.activate("c");
        assert!(act.deactivate("b"), "closing an open tool reports it");
        assert!(!act.deactivate("b"), "and closing twice is a no-op");
        assert_eq!(
            act.snapshot(),
            vec!["a".to_string(), "c".to_string()],
            "survivors keep their relative order"
        );
        act.activate("b");
        assert_eq!(
            act.snapshot(),
            vec!["a".to_string(), "c".to_string(), "b".to_string()],
            "a re-open lands at the back"
        );
        let keep: BTreeSet<String> = ["b", "never-opened"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        act.retain(&keep);
        assert_eq!(
            act.snapshot(),
            vec!["b".to_string()],
            "retain keeps exactly the given names"
        );
    }

    /// Value: protects=session boundaries — one session's openings must not
    /// leak into the next, or a tool from a past task shows up in this one;
    /// fails_when=clear leaves names behind. why_new=activation is new.
    /// seam=session state; no_claim=about process-level reuse across sessions.
    #[test]
    fn clear_forgets_every_opening() {
        let act = ToolActivation::new();
        act.activate("a");
        act.clear();
        assert!(act.snapshot().is_empty());
        assert!(!act.is_active("a"));
    }
}
