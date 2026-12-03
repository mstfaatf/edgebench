// `edgebench suite`: runs a suite plan (suite_config.hpp) and keeps its manifest.
//
// Every planned run is a child process of the same executable (`edgebench run`
// with the hidden --suite-* options): a fresh process gives every run a real cold
// start, keeps the QNN compatibility query before the first QNN session of the
// process, and isolates ONNX Runtime teardown. Before the first run the suite
// runs its pre-flight gate (an ordered list of checks); then, per run, it idles
// for the configuration's cooldown, launches the run with its output in its own
// directory and its stdout and stderr in a log file, records the exit code, and
// validates the result with scripts/validate_results.py.
//
// The suite directory holds suite-manifest.json (schemas/suite-manifest.v1.0.0),
// rewritten atomically after every change of state, so an interrupted suite can
// be resumed: finished runs whose result still validates are kept, everything
// else runs again.
//
//   <suite dir>/suite-manifest.json
//   <suite dir>/suite-config.json          the configuration file as it was read
//   <suite dir>/preflight/doctor-<n>.json  one doctor report per pre-flight attempt
//   <suite dir>/runs/<short id>/           output directory of a run (results, run.log)
//   <suite dir>/runs/<short id>/cache_build/  the cache-building run of init "cached"
//   <suite dir>/qnn-context/               the suite's EP context cache
//   <suite dir>/discarded/<short id>-<n>/  output of an interrupted or failed attempt
#pragma once

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "edgebench/result.hpp"
#include "edgebench/suite_config.hpp"
#include "edgebench/suite_gate.hpp"

namespace edgebench::suite {

inline constexpr std::string_view kManifestVersion = "1.0.0";
inline constexpr std::string_view kManifestFileName = "suite-manifest.json";
inline constexpr std::string_view kConfigCopyName = "suite-config.json";

enum class RunStatus { pending, running, done, failed, skipped };
std::string_view to_string(RunStatus status);
std::optional<RunStatus> parse_run_status(std::string_view text);

// ------------------------------------------------------------------- pre-flight

/// What a pre-flight check may use.
struct PreflightContext {
    std::filesystem::path exe;        // edgebench.exe
    std::filesystem::path suite_dir;  // where reports go
    int attempt = 1;                  // 1-based: the n-th pre-flight of this suite
    const SuitePlan* plan = nullptr;  // thresholds, sustained-load legs
    double estimate_s = 0;            // the suite's estimated duration
    /// Set by thermal_baseline for thermal_recovery to read (0 if the baseline
    /// check did not run or failed): the two checks share one probe spec, so the
    /// recovery check compares against the baseline this same attempt measured.
    double* thermal_baseline_p50_ms = nullptr;
};

/// One check of the pre-flight gate. Checks run in order; any fail stops the suite
/// before its first run (and a warn too with preflight.fail_on_warn).
class PreflightCheck {
public:
    virtual ~PreflightCheck() = default;
    virtual std::string name() const = 0;
    virtual GateResult run(const PreflightContext& context) = 0;
};

/// `edgebench doctor --json --quick` as a child process; the report is saved as
/// preflight/doctor-<attempt>.json. fail: doctor exited non-zero or printed no
/// report; warn: doctor passed with warnings; details hold the per-check statuses
/// and the versions doctor reported.
std::unique_ptr<PreflightCheck> make_doctor_check();

/// The checks named in the configuration, in order (unknown names: none; the
/// configuration loader only accepts known names): power, sleep, npu_users,
/// idle, doctor, sustained_load.
std::vector<std::unique_ptr<PreflightCheck>> make_preflight_checks(
    const std::vector<std::string>& names);

/// The checks a suite must pass for its results to be publishable: every check
/// of gate_check_names(), each with status pass.
const std::vector<std::string>& publish_gate_checks();

/// The gate's verdict over its checks: fail if any check failed, or warned with
/// `fail_on_warn`.
bool gate_passed(const std::vector<GateResult>& results, bool fail_on_warn);

// -------------------------------------------------------------------- estimate

/// Timing facts of one configuration, from an earlier result or a heuristic.
struct TimingBasis {
    double iteration_ms = 0;   // mean latency of one inference
    double cold_init_s = 0;    // session creation from the model
    double cached_init_s = 0;  // session creation from an EP context (NPU)
    double build_init_s = 0;   // session creation that writes an EP context (NPU)
    bool from_prior = false;   // measured (a matching earlier result) or heuristic
    std::string source;        // the result file, or "heuristic"
};

/// Earlier results to estimate from: every successful result document under
/// `roots`, keyed by model SHA256, provider, compute precision and batch size.
class PriorResults {
public:
    static PriorResults scan(const std::vector<std::filesystem::path>& roots);
    void add(const nlohmann::json& result, const std::string& source);
    std::optional<TimingBasis> find(const ResolvedConfiguration& c) const;
    std::size_t size() const { return entries_.size(); }

private:
    struct Entry {
        std::string key;
        TimingBasis basis;
    };
    std::vector<Entry> entries_;
};

/// A conservative guess when no earlier result matches (docs/suite.md).
TimingBasis heuristic_basis(const ResolvedConfiguration& c);

/// Seconds one run of `c` takes, cooldown before it included, given `basis`
/// (with a margin; it errs toward too long).
double estimate_run_s(const ResolvedConfiguration& c, const TimingBasis& basis);

/// Fixed costs of a run's process (start, ONNX Runtime load, model hash, placement
/// session bookkeeping) and of validating its result.
/// Measured on suite runs of the autoencoder: 0.16 s per CPU run and 0.6 s per NPU
/// run outside the measured iterations, idle periods and session creations, and
/// 0.3 s per validation; the constants keep a wide margin above that.
inline constexpr double kProcessOverheadS = 1.0;
inline constexpr double kNpuProcessOverheadS = 1.5;
inline constexpr double kValidationS = 1.0;
inline constexpr double kPreflightS = 5.0;
/// Every estimate is multiplied by this.
inline constexpr double kEstimateMargin = 1.25;

struct SuiteEstimate {
    double total_s = 0;
    double gate_s = 0;          // the pre-flight gate (included in total_s)
    std::vector<double> run_s;  // per planned run, in order
    int from_prior = 0;         // configurations estimated from earlier results
    int from_heuristic = 0;
};

SuiteEstimate estimate_suite(const SuitePlan& plan, const PriorResults& prior);

// --------------------------------------------------------------------- manifest

/// One planned run in the manifest.
struct RunRecord {
    std::string run_id;
    std::string configuration_id;
    std::string label;
    int order_index = 0;
    int repetition = 0;
    nlohmann::ordered_json configuration;  // ResolvedConfiguration::resolved
    RunStatus status = RunStatus::pending;
    int attempts = 0;
    std::optional<int> exit_code;
    std::optional<std::string> exit_code_name;
    std::optional<std::string> started_utc, ended_utc;
    std::optional<double> duration_s;
    std::optional<double> cooldown_s_before;
    double estimate_s = 0;
    std::optional<std::string> output_dir;   // relative to the suite directory
    std::optional<std::string> result_file;  // relative to the suite directory
    std::optional<std::string> result_sha256;
    std::optional<std::string> log_file;  // relative to the suite directory
    std::optional<std::string> failure;   // why it failed or was skipped
    /// validate_results.py: passed | failed | null (not validated).
    std::optional<std::string> validation;
    std::vector<std::string> validation_issues;
    std::vector<std::string> warnings;  // codes of the result's warnings (no value_unavailable)
    nlohmann::ordered_json cache_build = nullptr;  // init "cached": the build run
    std::vector<std::string> discarded;            // output of earlier attempts, moved aside
    /// The check before the latest attempt: power, load samples, waits.
    nlohmann::ordered_json in_flight = nullptr;
    /// Earlier attempts: {attempt, status, exit_code, warnings, result_file, reason, ...}.
    nlohmann::ordered_json history = nlohmann::ordered_json::array();
    int retries = 0;  // attempts started by retry_flagged
    /// An in-suite thermal probe before this run was out of tolerance and did not
    /// recover before it started: not publishable, and retry-worthy like a
    /// background-load or trial-spread warning.
    bool thermally_unverified = false;
    /// Why retry_flagged left this retry-worthy run as it is instead of running it
    /// again (the machine had not recovered to the thermal baseline); cleared when
    /// a later retry runs it.
    std::optional<std::string> retry_skipped;
};

struct PreflightAttempt {
    std::string started_utc;
    bool skipped = false;
    bool passed = false;  // no check failed (the suite may run)
    std::vector<GateResult> checks;
    nlohmann::ordered_json settings = nullptr;  // the effective thresholds
};

struct Invocation {
    std::string started_utc;
    std::optional<std::string> ended_utc;
    bool resumed = false;
    bool fail_fast = false;
    bool skip_preflight = false;
    std::optional<int> exit_code;
};

struct SuiteManifest {
    std::string suite_name;
    std::string config_file;  // absolute path as given at the start
    std::string config_sha256;
    nlohmann::json config;
    std::string created_utc;
    std::string updated_utc;
    std::string status = "planned";  // planned | running | interrupted | completed | aborted
    nlohmann::ordered_json tool;     // name, version, git_commit, git_dirty, build_type
    nlohmann::ordered_json versions = nullptr;  // from the latest doctor report
    std::string rotation;
    int repetitions = 1;
    std::string python;  // interpreter that runs the validator
    std::string validator;
    std::vector<PreflightAttempt> preflight;
    bool preflight_ever_skipped = false;
    std::vector<Invocation> invocations;
    SuiteEstimate estimate;
    std::vector<RunRecord> runs;
    double in_flight_wait_s = 0;  // waiting for power or load before runs, all invocations
    /// The power state was lost during a run of the suite and not restored in time.
    std::optional<std::string> gate_lost;
    /// The thermal_baseline check's probe: {p50_ms, iterations, failure, log_file,
    /// result_file}; null if it never ran.
    nlohmann::ordered_json thermal_baseline = nullptr;
    /// Every in-suite probe (periodic, a recovery retry, or the final one), in
    /// order: {at_utc, trigger, before_run_order_index, attempt, p50_ms,
    /// drift_ratio, within_tolerance, failure}.
    nlohmann::ordered_json thermal_probes = nlohmann::ordered_json::array();
    /// Total time spent waiting for in-suite thermal recovery (separate from
    /// in_flight_wait_s, which is about power and background load).
    double thermal_wait_s = 0;

    /// Every gate check of the latest (not skipped) pre-flight passed.
    bool gate_passed() const;

    /// Why no result of this suite is publishable, whatever the run: the gate did
    /// not pass (or lacked a check), the pre-flight was skipped, the gate was lost,
    /// or the build was dirty. Empty if the suite-wide conditions hold.
    std::vector<std::string> suite_not_publishable_reasons() const;
    /// Why one run's result is not publishable: the suite-wide reasons, or the run
    /// did not finish, or it is thermally unverified. Empty if it is publishable.
    std::vector<std::string> run_not_publishable_reasons(const RunRecord& run) const;
    bool run_publishable(const RunRecord& run) const;
    /// Number of runs whose result is publishable.
    int publishable_run_count() const;
    /// The whole suite: the suite-wide conditions hold and every run is publishable.
    bool publishable() const;
    /// The suite-wide reasons, then one line per run-level cause naming how many
    /// runs it affects and which (by 1-based order).
    std::vector<std::string> not_publishable_reasons() const;
};

nlohmann::ordered_json to_json(const SuiteManifest& m);
/// Reads a manifest back; usage_error naming the problem if it is not one.
Result<SuiteManifest> manifest_from_json(const nlohmann::json& j);

/// What --resume does with each run of a manifest.
enum class ResumeAction {
    keep,     // done and its result still validates
    run,      // pending or skipped: run it
    rerun,    // failed, or done but its result is missing or no longer validates
    discard,  // running: interrupted mid-run; its partial output is set aside, then run
};

/// The decision for one run. `result_valid` says whether a done run's result file
/// exists and validates (only asked for done runs).
ResumeAction resume_action(const RunRecord& run,
                           const std::function<bool(const RunRecord&)>& result_valid);

/// Warnings, or a thermally unverified run, that make retry_flagged run a
/// finished run again.
bool retry_worthy(const RunRecord& run);

/// Whether a retry may run now, as the thermal check before it decided.
struct RetryReadiness {
    bool ready = true;
    std::string reason;  // why not, when not ready
};

struct RetryPassOutcome {
    int retried = 0;         // runs run again
    int skipped = 0;         // retry-worthy runs left as they are (retry_skipped set)
    bool not_ready = false;  // `ready` said no: no further pass may run
    bool stopped = false;    // `rerun` asked to stop (interrupted or gate lost)
};

/// One pass of retry_flagged over `runs`, in order. For every retry-worthy run
/// with retries left (fewer than `retry_flagged`), `ready` is asked first; it may
/// wait for the machine to recover. Once it says the machine is not ready, nothing
/// more is retried: that run and every later retry-worthy one keep their latest
/// attempt and get `retry_skipped` set to the reason (a retry now would run on an
/// unrecovered machine, be thermally unverified itself, and replace an attempt that
/// may have been better). Otherwise `rerun` runs the run again (its retry_skipped
/// is cleared first); it returns false to stop the pass.
RetryPassOutcome retry_flagged_pass(std::vector<RunRecord>& runs, int retry_flagged,
                                    const std::function<RetryReadiness(const RunRecord&)>& ready,
                                    const std::function<bool(RunRecord&)>& rerun);

/// 1-based run numbers as compact ranges: {1, 2, 3, 7} -> "1-3, 7".
std::string format_run_numbers(std::vector<int> numbers);

// ----------------------------------------------------------------------- running

struct SuiteOptions {
    std::filesystem::path exe;  // edgebench.exe to launch runs and doctor with
    std::optional<std::filesystem::path> config;
    std::optional<std::filesystem::path> resume;
    std::optional<std::filesystem::path> output_dir;
    std::optional<std::filesystem::path> python;
    bool dry_run = false;
    bool fail_fast = false;
    bool skip_preflight = false;
};

/// Test hooks, called on the suite's thread.
struct SuiteHooks {
    /// After a run's child process has started.
    std::function<void(const RunRecord&)> run_started;
    /// After a run has finished and the manifest was written (the record may be
    /// changed, e.g. to flag it).
    std::function<void(RunRecord&)> run_finished;
};

/// The plan as a table plus the estimate (what --dry-run prints).
std::string format_plan(const SuitePlan& plan, const SuiteEstimate& estimate);

/// The summary printed when the suite ends.
std::string format_summary(const SuiteManifest& manifest, double wall_s);

/// The repository directory that holds scripts/validate_results.py: searched
/// upwards from each of `starts` (the suite uses the configuration file's
/// directory, the working directory and the executable's directory); nullopt if none.
std::optional<std::filesystem::path> find_repository(
    const std::vector<std::filesystem::path>& starts);

/// Runs `edgebench suite`. Returns the exit code: 0 every run done; 1 a run failed
/// or the pre-flight gate failed; 2 usage or configuration errors (also a resume
/// whose configuration changed); 6 the suite directory or manifest could not be
/// written; 130 interrupted.
int run_suite(const SuiteOptions& options, const SuiteHooks& hooks = {});

}  // namespace edgebench::suite
