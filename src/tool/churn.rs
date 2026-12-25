//! Churn detection (空转检测 v1): spotting tool-call sequences that bring
//! neither new information nor task progress, so the user can see the agent
//! spinning instead of working.
//!
//! The detector slides a per-session window of `(tool, normalized-args
//! signature, result class)` triples. A step contributes nothing when it is
//! a 闸2 withheld receipt, a failure, or an *exact repeat* — the same call
//! identity returning the same content hash it already returned. A first-time
//! call identity always counts as progress even when its result text recycles
//! an earlier hash: write-family receipts are path-only
//! ("Successfully applied 1 edit(s) to …"), so a mechanical sweep of
//! edits to one file hashes identically while doing real work (session
//! 20261223_318193d7: the streak pattern fired twice on edit sweeps).
//! Three patterns complete a churn *episode*:
//!
//! 1. the same call repeated with no new result;
//! 2. an A-B-A swing between two calls, both legs stale;
//! 3. a streak of steps with no new result.
//!
//! At most one episode line per no-new-information stretch ("每段空转一次"):
//! an episode reports once, and progress (a new hash, or a first-time call
//! identity) re-arms detection. False-positive exemptions sit in the feed
//! contract — pagination continuations differ in args (different signatures,
//! no special case), a re-read after an edit carries a new hash (naturally
//! exempt), a first-time call identity is a new attempt by construction, and
//! the one identical repeat after a withheld receipt is the 闸2 acceptance
//! contract, never judged. `pre_resolved` calls, `replay_batch` replays and
//! results parked on `waiting_for_human` are never fed at all.
//!
//! The window lives here (engine-level, per session) because it must not ride
//! a checkpoint; the count is `RunState::churn_count` (session-lifetime).

use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::Mutex;

use serde_json::Value;

use crate::types::SessionId;

/// Source label of a churn notice — the episode text starts with the same
/// characters so the TUI's `notice_line` renders it without doubling the
/// prefix.
pub const CHURN_NOTICE_SOURCE: &str = "⚠ churn";

/// Consecutive no-new-hash steps that complete a stale streak (pattern ③).
pub const STALE_STREAK_LEN: usize = 3;

/// Sliding-window length per session. Bounded so an abandoned session cannot
/// grow its window without limit; a hash older than the window counts as new
/// again (window-scoped staleness by design).
const WINDOW_CAP: usize = 32;

/// What one tool result contributed to the task: nothing (withheld / failed),
/// or a content hash — the same hash twice is zero new information.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChurnOutcome {
    /// The 闸2 receipt replaced the output — nothing entered context.
    Withheld,
    /// The call failed.
    Error,
    /// Normal output: the hash of its text.
    Hash(u64),
}

impl ChurnOutcome {
    /// Classify a result's text: a leading withheld-receipt marker means
    /// nothing was contributed; anything else is its content hash (same text
    /// = same hash = zero new information).
    pub fn from_result_text(text: &str) -> Self {
        if text.starts_with(crate::tool::withhold::WITHHELD_RECEIPT_MARKER) {
            Self::Withheld
        } else {
            Self::Hash(hash_text(text))
        }
    }
}

/// Content hash of a result text (same hasher family as the withhold
/// identity hash).
fn hash_text(text: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

/// The churn identity of one tool call: tool + normalized-args signature.
/// Reuses `withheld_call_key` verbatim — `purpose` wording and the opt-in
/// flag are not identity, and an args string that will not parse degrades to
/// hashing the raw text (raw hashes still split identities).
pub fn call_signature(tool: &str, args_json: &str) -> u64 {
    match serde_json::from_str::<Value>(args_json) {
        Ok(value) => crate::tool::withhold::withheld_call_key(tool, &value),
        Err(_) => {
            let mut hasher = std::collections::hash_map::DefaultHasher::new();
            tool.hash(&mut hasher);
            args_json.hash(&mut hasher);
            hasher.finish()
        }
    }
}

#[derive(Clone, Debug)]
struct Step {
    signature: u64,
    tool: String,
    outcome: ChurnOutcome,
}

#[derive(Default)]
struct SessionWindow {
    /// The sliding window, oldest first; the last step is the one being judged.
    steps: VecDeque<Step>,
    /// Consecutive steps whose result was not a new hash (pattern ③'s streak).
    stale_streak: usize,
    /// An episode already fired on this stretch — suppressed until a step
    /// brings a hash the window has not seen (progress ends the segment).
    episode_open: bool,
}

impl SessionWindow {
    /// Has this call identity already returned exactly this outcome inside the
    /// window? An *exact* repeat is the only content-hash step that brings
    /// nothing new — a different call identity returning a recycled hash is a
    /// new attempt (write receipts are path-only and collide across real work).
    fn has_seen_pair(&self, signature: u64, outcome: ChurnOutcome) -> bool {
        self.steps
            .iter()
            .any(|s| s.signature == signature && s.outcome == outcome)
    }

    /// The most recent earlier step on the same call identity.
    fn prev_same_signature(&self, signature: u64) -> Option<&Step> {
        self.steps.iter().rev().find(|s| s.signature == signature)
    }

    /// Occurrences of one call identity inside the window (including the
    /// just-pushed step).
    fn count_signature(&self, signature: u64) -> usize {
        self.steps
            .iter()
            .filter(|s| s.signature == signature)
            .count()
    }
}

/// Engine-level per-session churn windows.
///
/// Mounted on `RuntimeCore`, deliberately outside [`crate::types::RunState`]:
/// the window is observation plumbing and must not ride a checkpoint. The
/// user-visible count is `RunState::churn_count` (session-lifetime,
/// `reset_for_new_run` keeps it).
pub struct ChurnDetector {
    sessions: Mutex<HashMap<SessionId, SessionWindow>>,
}

impl ChurnDetector {
    pub fn new() -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
        }
    }

    /// Feed one executed call and return the episode line (already prefixed
    /// `⚠ churn:`) when it completed a churn episode — at most one line per
    /// call, at most one per no-new-information stretch.
    ///
    /// The caller never feeds `pre_resolved` calls, `replay_batch` replays,
    /// or results parked on `waiting_for_human`; this function holds the
    /// remaining exemptions (the 闸2 acceptance contract) and the triggers.
    pub fn observe(
        &self,
        session: &SessionId,
        tool: &str,
        signature: u64,
        outcome: ChurnOutcome,
    ) -> Option<String> {
        let mut sessions = self
            .sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // Bound the map so abandoned sessions cannot grow it without limit.
        if sessions.len() >= 4096 && !sessions.contains_key(session) {
            sessions.clear();
        }
        let window = sessions.entry(session.clone()).or_default();

        // Progress signal and prior identity computed before the step joins
        // the window — the step must never judge itself. A content hash is
        // progress unless this exact call already returned it; receipts and
        // failures never are. (Result text alone is a poor "nothing new"
        // proxy: write-family receipts are path-only, so three applied edits
        // to one file hash identically while doing real work — session
        // 20261223_318193d7, two false streaks on edit sweeps.)
        let informative =
            matches!(outcome, ChurnOutcome::Hash(_)) && !window.has_seen_pair(signature, outcome);
        let prev_same_outcome = window.prev_same_signature(signature).map(|s| s.outcome);

        // 闸2 contract: the first identical repeat after a withheld receipt is
        // the acceptance — recorded, never judged (a receipt re-arms it, so a
        // re-withheld repeat hands the next call the same contract).
        let contract_repeat = prev_same_outcome == Some(ChurnOutcome::Withheld);

        // Bookkeeping happens for every fed step, judged or not.
        if informative {
            window.stale_streak = 0;
            window.episode_open = false;
        } else {
            window.stale_streak += 1;
        }
        window.steps.push_back(Step {
            signature,
            tool: tool.to_string(),
            outcome,
        });
        if window.steps.len() > WINDOW_CAP {
            window.steps.pop_front();
        }

        if contract_repeat || window.episode_open {
            return None;
        }
        let episode = evaluate_triggers(window, signature, prev_same_outcome, informative)?;
        window.episode_open = true;
        Some(episode)
    }

    /// Drop the session's sliding window at a run boundary. The churn count
    /// lives in `RunState` and is not touched here.
    pub fn reset_window(&self, session: &SessionId) {
        self.sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(session);
    }
}

impl Default for ChurnDetector {
    fn default() -> Self {
        Self::new()
    }
}

/// The three episode patterns, most specific first: an A-B-A swing names both
/// calls, a repeat names the one call, a stale streak is generic.
///
/// `window` already contains the step being judged (its last element).
/// `prev_same_outcome` is the same call's previous result (`None` = first
/// occurrence) and `informative` says the step brought a hash the window had
/// not seen — both computed before the step joined the window.
fn evaluate_triggers(
    window: &SessionWindow,
    signature: u64,
    prev_same_outcome: Option<ChurnOutcome>,
    informative: bool,
) -> Option<String> {
    let steps = &window.steps;
    let count = steps.len();
    let current = steps.back()?;

    // ② A-B-A swing: this call two steps ago, a different call in between,
    // and the return leg brought nothing new (a re-read after an edit carries
    // a new hash and is exempt).
    if count >= 3 {
        let a = &steps[count - 3];
        let b = &steps[count - 2];
        if a.signature == signature && b.signature != signature && !informative {
            return Some(format!(
                "{CHURN_NOTICE_SOURCE}: {} / {} swung back and forth with no new result — \
                 pick one path and follow through",
                current.tool, b.tool
            ));
        }
    }

    // ① the same call repeated: the latest result is a receipt or a failure,
    // or exactly the content this call already returned.
    let repeat_brought_nothing = prev_same_outcome.is_some_and(|previous| {
        matches!(
            current.outcome,
            ChurnOutcome::Withheld | ChurnOutcome::Error
        ) || previous == current.outcome
    });
    if repeat_brought_nothing {
        let spun = window.count_signature(signature);
        return Some(format!(
            "{CHURN_NOTICE_SOURCE}: {} spun {spun}× with no new result — \
             act on what you have instead of repeating it",
            current.tool
        ));
    }

    // ③ a streak of steps with no new result (failures, receipts, exact
    // repeats — a first-time call identity is a new attempt and resets it).
    if window.stale_streak >= STALE_STREAK_LEN {
        return Some(format!(
            "{CHURN_NOTICE_SOURCE}: {} calls in a row returned nothing new — \
             change approach instead of retrying",
            window.stale_streak
        ));
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session() -> SessionId {
        SessionId::new(1)
    }

    /// Feed one call built from raw JSON args and a result text.
    fn feed(detector: &ChurnDetector, tool: &str, args: &str, result: &str) -> Option<String> {
        let signature = call_signature(tool, args);
        detector.observe(
            &session(),
            tool,
            signature,
            ChurnOutcome::from_result_text(result),
        )
    }

    /// protects: repeating the identical call with the identical result is
    /// churn from the second occurrence on — the user sees one episode line
    /// naming the call and the spin count. fails_when=a stale repeat is
    /// silently accepted, or the line drops the call/count.
    #[test]
    fn the_same_call_with_the_same_result_is_a_spin_episode() {
        let detector = ChurnDetector::new();
        assert_eq!(
            feed(&detector, "read_file", r#"{"path":"a.rs"}"#, "fn main() {}"),
            None
        );
        let episode = feed(&detector, "read_file", r#"{"path":"a.rs"}"#, "fn main() {}")
            .expect("the second identical stale repeat is an episode");
        assert!(
            episode.starts_with("⚠ churn:"),
            "the line is pre-prefixed: {episode}"
        );
        assert!(
            episode.contains("read_file"),
            "the line names the call: {episode}"
        );
        assert!(
            episode.contains("spun 2×"),
            "the line counts the spin: {episode}"
        );
        assert!(
            episode.contains("no new result"),
            "the line says why: {episode}"
        );
    }

    /// protects: a repeated failing call is churn — retrying the identical
    /// error changes nothing. fails_when=identical error retries pass quiet.
    #[test]
    fn repeating_an_error_is_a_spin_episode() {
        let detector = ChurnDetector::new();
        let signature = call_signature("exec", r#"{"cmd":"ls"}"#);
        assert_eq!(
            detector.observe(&session(), "exec", signature, ChurnOutcome::Error),
            None
        );
        let episode = detector
            .observe(&session(), "exec", signature, ChurnOutcome::Error)
            .expect("the second identical failure is an episode");
        assert!(
            episode.contains("exec"),
            "the line names the call: {episode}"
        );
    }

    /// protects: the 闸2 contract — the first identical repeat after a
    /// withheld receipt is the acceptance (回执后原样重调 = 契约) and is
    /// never judged even when the repeat lands on a failure; the repeat
    /// after that is the spin (第二次才是), counted over all three
    /// occurrences. fails_when=the acceptance repeat is flagged, or the
    /// second repeat stays quiet.
    #[test]
    fn the_repeat_after_a_withheld_receipt_is_the_contract_not_churn() {
        let detector = ChurnDetector::new();
        let receipt = crate::tool::withhold::WITHHELD_RECEIPT_MARKER;
        assert_eq!(
            feed(&detector, "read_file", r#"{"path":"big"}"#, receipt),
            None
        );
        assert_eq!(
            feed(
                &detector,
                "read_file",
                r#"{"path":"big"}"#,
                "the accepted output"
            ),
            None,
            "the acceptance repeat is the contract, not churn"
        );
        let episode = feed(
            &detector,
            "read_file",
            r#"{"path":"big"}"#,
            "the accepted output",
        )
        .expect("the repeat after the acceptance is churn");
        assert!(
            episode.contains("spun 3×"),
            "the count covers all three: {episode}"
        );

        // The contract rides the repeat, not its luck: a failed acceptance
        // attempt is still the contract — without the exemption this step
        // would be flagged as a repeated error.
        let detector = ChurnDetector::new();
        let signature = call_signature("fetch", r#"{"url":"big"}"#);
        assert_eq!(
            detector.observe(&session(), "fetch", signature, ChurnOutcome::Withheld),
            None
        );
        assert_eq!(
            detector.observe(&session(), "fetch", signature, ChurnOutcome::Error),
            None,
            "the first repeat after the receipt is the contract even on failure"
        );
        let episode = detector
            .observe(&session(), "fetch", signature, ChurnOutcome::Error)
            .expect("the second repeat is the spin");
        assert!(
            episode.contains("spun 3×"),
            "the count covers all three: {episode}"
        );
    }

    /// protects: the re-read after an edit exemption (编辑后重读) — same
    /// call, but the content changed, so the step brought real news.
    /// fails_when=a changed re-read is flagged as churn.
    #[test]
    fn a_re_read_after_an_edit_with_new_content_is_not_churn() {
        let detector = ChurnDetector::new();
        assert_eq!(
            feed(&detector, "read_file", r#"{"path":"a.rs"}"#, "before"),
            None
        );
        assert_eq!(
            feed(
                &detector,
                "read_file",
                r#"{"path":"a.rs"}"#,
                "after the edit"
            ),
            None,
            "new content is progress, not churn"
        );
    }

    /// protects: pagination continuations (分页续读) need no special case —
    /// changing offset/limit args changes the signature, and each page is
    /// new content, so the sequence is quiet by construction.
    /// fails_when=paged reads are flagged, which would force arg heuristics.
    #[test]
    fn paged_continuation_reads_are_not_churn() {
        let detector = ChurnDetector::new();
        for (offset, body) in [(0, "page one"), (100, "page two"), (200, "page three")] {
            let args = format!(r#"{{"path":"log","offset":{offset},"limit":100}}"#);
            assert_eq!(
                feed(&detector, "read_file", &args, body),
                None,
                "offset {offset} is a different call with new content"
            );
        }
    }

    /// protects: the A-B-A swing — alternating between two calls whose
    /// return legs bring nothing new is churn, and the line names both calls
    /// so the user sees which steps spun. fails_when=the swing passes quiet
    /// or the line names only one side.
    #[test]
    fn an_aba_swing_with_stale_legs_is_churn() {
        let detector = ChurnDetector::new();
        assert_eq!(
            feed(&detector, "read_file", r#"{"path":"a.rs"}"#, "content a"),
            None
        );
        assert_eq!(
            feed(&detector, "list_dir", r#"{"path":"."}"#, "listing"),
            None
        );
        let episode = feed(&detector, "read_file", r#"{"path":"a.rs"}"#, "content a")
            .expect("the stale return leg completes the swing");
        assert!(
            episode.contains("swung"),
            "the line names the pattern: {episode}"
        );
        assert!(
            episode.contains("read_file"),
            "the line names one side: {episode}"
        );
        assert!(
            episode.contains("list_dir"),
            "the line names the other side: {episode}"
        );
    }

    /// protects: the swing shape must not flag the read-after-edit round
    /// trip — read → edit → read is A-B-A by shape, but the return leg
    /// carries the edited content. fails_when=legitimate verify-a-change
    /// round trips are flagged.
    #[test]
    fn reading_back_after_an_edit_round_trip_is_not_churn() {
        let detector = ChurnDetector::new();
        assert_eq!(
            feed(&detector, "read_file", r#"{"path":"a.rs"}"#, "before"),
            None
        );
        assert_eq!(
            feed(
                &detector,
                "edit_file",
                r#"{"path":"a.rs","old":"x","new":"y"}"#,
                "edited"
            ),
            None
        );
        assert_eq!(
            feed(&detector, "read_file", r#"{"path":"a.rs"}"#, "after"),
            None,
            "the round trip proves the edit landed"
        );
    }

    /// protects: the stale streak — three steps in a row with no new result is
    /// a flailing episode even when every step is a different call (failing
    /// probes bring no content at all). fails_when=failing flurries pass
    /// quiet because no single call repeated.
    #[test]
    fn three_stale_steps_with_no_new_result_is_a_streak_episode() {
        let detector = ChurnDetector::new();
        for (tool, args) in [
            ("exec_b", r#"{"cmd":"ls"}"#),
            ("exec_c", r#"{"cmd":"pwd"}"#),
        ] {
            let signature = call_signature(tool, args);
            assert_eq!(
                detector.observe(&session(), tool, signature, ChurnOutcome::Error),
                None
            );
        }
        let signature = call_signature("exec_d", r#"{"cmd":"whoami"}"#);
        let episode = detector
            .observe(&session(), "exec_d", signature, ChurnOutcome::Error)
            .expect("the third failing step completes a streak of three");
        assert!(
            episode.contains("3 calls in a row"),
            "the line counts the streak: {episode}"
        );
    }

    /// protects: a mechanical write sweep is real work, not a spin — applied
    /// edits to one file return byte-identical path-only receipts while the
    /// patch args differ (session 20261223_318193d7: the streak pattern fired
    /// twice on edit sweeps and read as "the agent is stuck"). fails_when=a
    /// sweep of distinct edits is flagged because their receipts recycle one
    /// hash.
    #[test]
    fn same_file_edits_with_identical_receipts_are_not_a_streak() {
        let detector = ChurnDetector::new();
        let receipt = "Successfully applied 1 edit(s) to src/external/state.rs.";
        for (old, new) in [("a", "b"), ("c", "d"), ("e", "f"), ("g", "h")] {
            let args = format!(
                r#"{{"path":"src/external/state.rs","old_string":"{old}","new_string":"{new}"}}"#
            );
            assert_eq!(
                feed(&detector, "Edit", &args, receipt),
                None,
                "an applied edit with fresh args is progress ({old} -> {new})"
            );
        }
    }

    /// protects: a first-time call identity is a new attempt — three probes
    /// that happen to return the same content are quiet by construction (the
    /// streak pattern only counts failures, receipts and exact repeats).
    /// fails_when=recycled content across novel calls re-arms a false streak.
    #[test]
    fn novel_calls_with_recycled_content_are_new_attempts() {
        let detector = ChurnDetector::new();
        for (path, tool) in [
            ("a.rs", "read_a"),
            ("b.rs", "read_b"),
            ("c.rs", "read_c"),
            ("d.rs", "read_d"),
        ] {
            let args = format!(r#"{{"path":"{path}"}}"#);
            assert_eq!(
                feed(&detector, tool, &args, "same old"),
                None,
                "{path} is a call the window has not seen"
            );
        }
    }

    /// protects: one episode per segment (每段空转一次) — a longer spin stays
    /// one line until real progress arrives; progress re-arms detection for
    /// the next segment. fails_when=every spin step repaints the episode, or
    /// suppression outlives the progress that ended the segment.
    #[test]
    fn a_churn_segment_prints_once_until_progress_re_arms() {
        let detector = ChurnDetector::new();
        let mut episodes = Vec::new();
        for _ in 0..5 {
            if let Some(episode) = feed(&detector, "read_file", r#"{"path":"a.rs"}"#, "same") {
                episodes.push(episode);
            }
        }
        assert_eq!(
            episodes.len(),
            1,
            "one line for the whole segment: {episodes:?}"
        );

        // Progress: a different call brings a new hash — the segment ends.
        assert_eq!(
            feed(&detector, "list_dir", r#"{"path":"."}"#, "fresh listing"),
            None
        );

        for _ in 0..2 {
            if let Some(episode) = feed(&detector, "read_file", r#"{"path":"a.rs"}"#, "same") {
                episodes.push(episode);
            }
        }
        assert_eq!(
            episodes.len(),
            2,
            "progress re-armed the detector: {episodes:?}"
        );
    }

    /// protects: run-boundary window reset — a fresh run starts a fresh
    /// window (the count lives in RunState and is untouched here), so old
    /// spin history neither flags nor suppresses the new run.
    /// fails_when=reset leaves history behind.
    #[test]
    fn a_run_boundary_resets_the_window() {
        let detector = ChurnDetector::new();
        assert_eq!(
            feed(&detector, "read_file", r#"{"path":"a.rs"}"#, "same"),
            None
        );
        assert!(feed(&detector, "read_file", r#"{"path":"a.rs"}"#, "same").is_some());
        detector.reset_window(&session());
        // The next occurrence is the window's first again: quiet until the
        // second, and not suppressed by the old episode.
        assert_eq!(
            feed(&detector, "read_file", r#"{"path":"a.rs"}"#, "same"),
            None
        );
        assert!(
            feed(&detector, "read_file", r#"{"path":"a.rs"}"#, "same").is_some(),
            "the fresh window judges afresh"
        );
    }

    /// protects: call identity normalizes away `purpose` wording (改措辞仍
    /// 算同一次调用) and an unparseable args string degrades to a raw hash
    /// that still splits identities. fails_when=reworded purpose splits a
    /// spin, or raw fallback collides across different args.
    #[test]
    fn signatures_normalize_purpose_and_degrade_to_the_raw_text() {
        let plain = call_signature("read_file", r#"{"path":"a.rs"}"#);
        let reworded = call_signature("read_file", r#"{"path":"a.rs","purpose":"peek"}"#);
        assert_eq!(plain, reworded, "purpose is not identity");

        let broken_a = call_signature("read_file", r#"{"path":"a.rs""#);
        let broken_b = call_signature("read_file", r#"{"path":"b.rs""#);
        assert_ne!(broken_a, broken_b, "raw fallback still splits identities");
        assert_eq!(broken_a, call_signature("read_file", r#"{"path":"a.rs""#));
    }

    /// protects: result classification — a withheld receipt marker means
    /// nothing entered context, identical text hashes equal, and different
    /// text hashes differ. fails_when=a receipt is treated as content, or
    /// equal text hashes apart.
    #[test]
    fn result_classes_are_receipt_error_or_content_hash() {
        let receipt = crate::tool::withhold::WITHHELD_RECEIPT_MARKER;
        assert_eq!(
            ChurnOutcome::from_result_text(&format!("{receipt}: 90000 chars")),
            ChurnOutcome::Withheld
        );
        assert_eq!(
            ChurnOutcome::from_result_text("payload"),
            ChurnOutcome::from_result_text("payload"),
            "same text, same hash"
        );
        assert_ne!(
            ChurnOutcome::from_result_text("payload"),
            ChurnOutcome::from_result_text("other"),
            "different text, different hash"
        );
    }
}
