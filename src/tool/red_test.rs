//! Red-test guard: a machine-written line appended when a shell command's
//! result reports failing tests.
//!
//! 2026-12-20 G1 probe (fastlane): the agent ran the repo's spec, read
//! "9 examples, 6 failures", reasoned about it, and finished anyway on a
//! hidden-test bet. The engine saw the red — the transcript carried no
//! verdict of its own. This policy states the fact in-band: when a
//! test-runner command's output carries failure markers, one line is
//! appended to the tool result — tests are red, the task is not done.
//!
//! Detection is conservative: a test-runner command AND an explicit failure
//! marker in the output. A bare non-zero exit is not enough (a missing tool
//! or a load error is not a red test).

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;

use super::policy::{ToolDecision, ToolPolicy};
use super::{Content, ToolContext, content_text};
use crate::types::{AgentResult, ApprovalRequest};

/// Tools whose `command` argument can run a test suite.
const EXEC_TOOLS: &[&str] = &["Shell", "terminal"];

/// First words of read-only exploration commands — a runner keyword appearing
/// in `grep -rn pytest src` is not a test run.
const NON_RUNNERS: &[&str] = &[
    "grep", "rg", "find", "cat", "ls", "which", "type", "head", "tail",
];

/// Scan the command line for a test runner. Returns the runner label.
pub fn detect_runner(command: &str) -> Option<&'static str> {
    let c = command.to_lowercase();
    if c.contains("pytest") || c.contains("py.test") {
        return Some("pytest");
    }
    if c.contains("ruby") && c.contains("-itest") {
        return Some("minitest");
    }
    if c.contains("runtests.py") {
        return Some("django-tests");
    }
    if c.contains("rspec") {
        return Some("rspec");
    }
    if c.contains("ctest") {
        return Some("ctest");
    }
    if c.contains("jest") {
        return Some("jest");
    }
    if c.contains("vitest") {
        return Some("vitest");
    }
    if c.contains("mocha") {
        return Some("mocha");
    }
    if c.contains("phpunit") {
        return Some("phpunit");
    }
    if c.contains("npm test")
        || c.contains("npm run test")
        || c.contains("yarn test")
        || c.contains("pnpm test")
    {
        return Some("node-test");
    }
    if c.contains("make test") || c.contains("make check") {
        return Some("make");
    }
    if c.contains("go test") {
        return Some("go-test");
    }
    if c.contains("cargo test") {
        return Some("cargo-test");
    }
    if c.contains("dotnet test") {
        return Some("dotnet-test");
    }
    if c.contains("-m unittest") || c.contains("unittest discover") {
        return Some("unittest");
    }
    None
}

/// The number immediately before `word` on `line` (e.g. "6" in
/// "9 examples, 6 failures").
fn count_before(line: &str, word: &str) -> Option<usize> {
    let idx = line.find(word)?;
    let before = line[..idx].trim_end();
    let digits: String = before
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    digits.parse().ok()
}

/// The number right after `label:` on `line`, case-insensitively (e.g. "1"
/// in "Tests: 82, Assertions: 5766, Errors: 1."). PHPUnit puts the count after
/// the label, unlike minitest/rspec summaries.
fn count_after_label(line: &str, label: &str) -> Option<usize> {
    let lower = line.to_ascii_lowercase();
    let idx = lower.find(label)?;
    let rest = line.get(idx + label.len()..)?.trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

/// Does the test output carry an explicit failure marker?
pub fn output_is_red(text: &str) -> bool {
    if text.contains("[  FAILED  ]")
        || text.contains("The following tests FAILED")
        || text.contains("tests failed out of")
        || text.contains("Failed examples:")
        || text.contains("test result: FAILED")
        || text.contains("--- FAIL")
        || text.contains("FAIL\t")
    {
        return true;
    }
    for line in text.lines() {
        let t = line.trim_start();
        if t.starts_with("FAILED ") {
            return true;
        }
        if t.starts_with("ERRORS!") || t.starts_with("FAILURES!") {
            return true;
        }
        if t.starts_with('=') && count_before(t, "failed").is_some_and(|n| n > 0) {
            return true;
        }
        if t.contains("examples,") && count_before(t, "failure").is_some_and(|n| n > 0) {
            return true;
        }
        if t.contains("assertions,") {
            if count_before(t, "failure").is_some_and(|n| n > 0) {
                return true;
            }
            if count_before(t, "error").is_some_and(|n| n > 0) {
                return true;
            }
        }
        if (t.starts_with("Tests:") || t.starts_with("Test Suites:"))
            && (count_before(t, "failed").is_some_and(|n| n > 0)
                || count_after_label(t, "failures").is_some_and(|n| n > 0)
                || count_after_label(t, "errors").is_some_and(|n| n > 0))
        {
            return true;
        }
    }
    false
}

/// One appended line when `tool_name` is an exec tool whose command ran a
/// test suite and the output is red. `None` otherwise.
///
/// Two ways in: a recognized runner command, or a strong framework marker in
/// the output (`[  FAILED  ]`, `The following tests FAILED`, `Failed
/// examples:`) even from a bare test binary like `./build/bin/format-test`.
/// Read-only exploration commands (`grep`/`rg`/`find` …) never fire.
pub fn red_test_hint(tool_name: &str, args: &Value, result: &[Content]) -> Option<String> {
    if !EXEC_TOOLS.contains(&tool_name) {
        return None;
    }
    let command = args.get("command").and_then(Value::as_str)?;
    let first = command
        .split_whitespace()
        .next()
        .unwrap_or("")
        .to_lowercase();
    if NON_RUNNERS.contains(&first.as_str()) {
        return None;
    }
    let text = content_text(result);
    let strong_marker = text.contains("[  FAILED  ]")
        || text.contains("The following tests FAILED")
        || text.contains("Failed examples:");
    let runner = match detect_runner(command) {
        Some(r) => r,
        None if strong_marker => "tests",
        None => return None,
    };
    if !output_is_red(&text) {
        return None;
    }
    Some(format!(
        "⚠ [{runner}] tests are RED — the task is not done: fix the failing tests, or make the \
         change compatible with those assertions, before finishing."
    ))
}

/// Policy wrapper: delegates every hook to `inner`, and adds the red-test
/// line in [`ToolPolicy::after_call_hint`]. Hint only — never blocks a call.
pub struct RedTestGuardPolicy {
    inner: Option<Arc<dyn ToolPolicy>>,
}

impl RedTestGuardPolicy {
    pub fn new(inner: Option<Arc<dyn ToolPolicy>>) -> Self {
        Self { inner }
    }
}

#[async_trait]
impl ToolPolicy for RedTestGuardPolicy {
    async fn evaluate_approval(&self, tool_name: &str, args: &Value) -> Option<ApprovalRequest> {
        match &self.inner {
            Some(inner) => inner.evaluate_approval(tool_name, args).await,
            None => None,
        }
    }

    fn before_call(
        &self,
        tool_name: &str,
        args: &Value,
        ctx: &ToolContext,
    ) -> AgentResult<ToolDecision> {
        match &self.inner {
            Some(inner) => inner.before_call(tool_name, args, ctx),
            None => Ok(ToolDecision::Proceed),
        }
    }

    fn after_call(
        &self,
        tool_name: &str,
        args: &Value,
        result: &[Content],
        ctx: &ToolContext,
    ) -> AgentResult<()> {
        match &self.inner {
            Some(inner) => inner.after_call(tool_name, args, result, ctx),
            None => Ok(()),
        }
    }

    fn after_call_hint(
        &self,
        tool_name: &str,
        args: &Value,
        result: &[Content],
        ctx: &ToolContext,
    ) -> Option<String> {
        let inner_hint = self
            .inner
            .as_ref()
            .and_then(|inner| inner.after_call_hint(tool_name, args, result, ctx));
        match (inner_hint, red_test_hint(tool_name, args, result)) {
            (Some(a), Some(b)) => Some(format!("{a}\n{b}")),
            (Some(a), None) => Some(a),
            (None, b) => b,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn contents(s: &str) -> Vec<Content> {
        vec![Content::text(s)]
    }

    #[test]
    fn rspec_failures_fire_the_hint() {
        let args = json!({"command": "bundle exec rspec fastlane/spec/actions_specs/zip_spec.rb"});
        let out = contents("9 examples, 6 failures\nFailed examples:\nrspec ./x_spec.rb:12");
        assert!(red_test_hint("Shell", &args, &out).is_some());
    }

    #[test]
    fn rspec_green_stays_quiet() {
        let args = json!({"command": "bundle exec rspec spec/zip_spec.rb"});
        let out = contents("10 examples, 0 failures");
        assert!(red_test_hint("Shell", &args, &out).is_none());
    }

    #[test]
    fn ctest_and_gtest_failures_fire() {
        let ctest = json!({"command": "ctest --test-dir build -R format-test"});
        assert!(
            red_test_hint(
                "Shell",
                &ctest,
                &contents("The following tests FAILED:\n  7 - format-test")
            )
            .is_some()
        );
        let gtest = json!({"command": "./build/bin/format-test"});
        assert!(
            red_test_hint(
                "Shell",
                &gtest,
                &contents("[  FAILED  ] format_test.format_nan")
            )
            .is_some()
        );
    }

    #[test]
    fn jest_and_minitest_failures_fire() {
        let jest = json!({"command": "yarn jest packages/docusaurus-plugin-content-docs"});
        assert!(
            red_test_hint(
                "Shell",
                &jest,
                &contents("Tests:       3 failed, 10 passed, 13 total")
            )
            .is_some()
        );
        let minitest = json!({"command": "bundle exec ruby -Itest test/test_site.rb"});
        assert!(
            red_test_hint(
                "Shell",
                &minitest,
                &contents("5 tests, 11 assertions, 1 failures, 0 errors, 0 skips")
            )
            .is_some()
        );
    }

    #[test]
    fn cargo_failures_fire_and_green_stays_quiet() {
        let args =
            json!({"command": "cd /testbed && cargo test -p ruff_linter --lib stringdotformat"});
        let red = contents(
            "test result: FAILED. 3 passed; 2 failed; 0 ignored; 0 measured; 2214 filtered out\n\
             error: test failed, to rerun pass `-p ruff_linter --lib`",
        );
        assert!(red_test_hint("Shell", &args, &red).is_some());
        let green = contents("test result: ok. 5 passed; 0 failed; 0 ignored; 0 measured");
        assert!(red_test_hint("Shell", &args, &green).is_none());
    }

    #[test]
    fn phpunit_errors_and_failures_fire() {
        let args = json!({"command": "php vendor/bin/phpunit tests/Fixer/Import/FooTest.php"});
        let errors = contents(
            "There was 1 error:\n\n1) FooTest::testBar\n\nERRORS!\n\
             Tests: 82, Assertions: 5766, Errors: 1, PHPUnit Deprecations: 1.",
        );
        assert!(red_test_hint("Shell", &args, &errors).is_some());
        let failures = contents("FAILURES!\nTests: 5, Assertions: 10, Failures: 2.");
        assert!(red_test_hint("Shell", &args, &failures).is_some());
        // "issues" with zero failures/errors is not a red test.
        let ok_with_issues = contents(
            "OK, but there were issues!\n\
             Tests: 423, Assertions: 1615, PHPUnit Deprecations: 3, Skipped: 4.",
        );
        assert!(red_test_hint("Shell", &args, &ok_with_issues).is_none());
        let clean = contents("OK (10 tests, 12 assertions)");
        assert!(red_test_hint("Shell", &args, &clean).is_none());
    }

    #[test]
    fn non_test_commands_never_fire() {
        // A grep that merely mentions a runner and prints a failure marker.
        let grep = json!({"command": "grep -rn pytest tests/ && echo '[  FAILED  ]'"});
        assert!(
            red_test_hint(
                "Shell",
                &grep,
                &contents("[  FAILED  ] format_test.format_nan")
            )
            .is_none()
        );
        // A load error (0 examples, 1 error outside examples) is not a red test.
        let args = json!({"command": "bundle exec rspec spec/zip_spec.rb"});
        let out = contents("0 examples, 0 failures, 1 error occurred outside of examples");
        assert!(red_test_hint("Shell", &args, &out).is_none());
        // Non-shell tools are out of scope.
        let read = json!({"path": "x"});
        assert!(red_test_hint("Read", &read, &contents("9 examples, 6 failures")).is_none());
    }

    #[tokio::test]
    async fn wrapper_delegates_and_appends_the_red_line() {
        let inner = Arc::new(crate::tool::policy::DenyAllToolPolicy);
        let guard = RedTestGuardPolicy::new(Some(inner));
        let args = json!({"command": "bundle exec rspec spec/zip_spec.rb"});
        let out = contents("9 examples, 6 failures");
        let ctx = ToolContext::for_test();
        // Approval still delegates to the inner policy.
        assert!(guard.evaluate_approval("Shell", &args).await.is_some());
        // The hint rides alongside the inner (none here).
        let hint = guard.after_call_hint("Shell", &args, &out, &ctx).unwrap();
        assert!(hint.contains("tests are RED"), "{hint}");
        // Green output: no hint.
        assert!(
            guard
                .after_call_hint("Shell", &args, &contents("10 examples, 0 failures"), &ctx)
                .is_none()
        );
    }
}
