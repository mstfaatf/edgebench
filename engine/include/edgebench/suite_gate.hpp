// The publish gate of `edgebench suite` (docs/suite.md, "Pre-flight gate"):
// what each check reads from the machine, and how it judges a reading.
//
// Every judgement is a pure function of a reading (evaluate_*), so it can be
// tested with any machine state; the query_* / read_* / scan_* functions read
// the real machine and never change a setting.
#pragma once

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "edgebench/system_info.hpp"

namespace edgebench::suite {

enum class GateStatus { pass, warn, fail };
std::string_view to_string(GateStatus status);

/// The outcome of one pre-flight check.
struct GateResult {
    std::string name;
    GateStatus status = GateStatus::fail;
    std::string summary;
    nlohmann::ordered_json details = nlohmann::ordered_json::object();
};

// ------------------------------------------------------------------- power

/// pass: on AC, the effective power mode overlay is Best performance, battery
/// saver off. fail otherwise (also when a value cannot be read).
GateResult evaluate_power(const PowerState& power);

/// The same condition, for the check before every run.
bool power_ready(const PowerState& power);

// ------------------------------------------------------------------- sleep

/// AC timeouts of the active power scheme, in seconds; 0 means never.
struct SleepSettings {
    std::optional<std::uint32_t> standby_ac_s;    // sleep after
    std::optional<std::uint32_t> hibernate_ac_s;  // hibernate after
};

SleepSettings query_sleep_settings();

/// pass: neither timeout can end the suite (never, or longer than `required_s`:
/// the estimate plus the margin). fail otherwise, naming the powercfg command
/// that changes it.
GateResult evaluate_sleep(const SleepSettings& settings, double required_s);

// -------------------------------------------------------------------- idle

/// One process's share of all CPU time during an idle sample.
struct ProcessActivity {
    std::uint32_t pid = 0;
    std::string name;
    double share = 0;
};

struct IdleReading {
    std::optional<double> cpu_ratio;  // other processes' load (own process excluded); null: unread
    double window_s = 0;
    std::vector<ProcessActivity> processes;  // every other process seen, largest share first
    double unattributed_share = 0;           // busy time no process accounts for
    /// Services of interest that are running, with their host process id.
    std::map<std::string, std::uint32_t> running_services;
};

/// Samples the load of other processes for `window` (this process's CPU time is
/// excluded, like the run's own samples).
IdleReading read_idle(std::chrono::milliseconds window);

/// A process (or service) known to add load (docs/suite.md, "Known offenders").
struct Offender {
    std::string_view name;    // image name, or service name for kind "service"
    std::string_view group;   // windows_update, servicing, antivirus, indexer, interactive
    bool service = false;     // `name` is a service (judged on its host process)
    double active_share = 0;  // at or above this share it is busy
    GateStatus when_active = GateStatus::fail;
    GateStatus when_present = GateStatus::pass;  // present but below active_share
    std::string_view why;
};

/// The list, in one place.
std::span<const Offender> known_offenders();

/// fail: the load is above `max_cpu_ratio` (or unknown), or an offender is busy
/// (see known_offenders()); warn: an offender is present but idle, or an
/// interactive application is open; pass otherwise. Details hold the load, the
/// top processes and every offender found.
GateResult evaluate_idle(const IdleReading& reading, double max_cpu_ratio);

// --------------------------------------------------------------- NPU users

struct NpuUser {
    std::uint32_t pid = 0;
    std::string name;
    std::vector<std::string> modules;  // the QNN modules it has loaded
};

struct NpuUserScan {
    std::vector<NpuUser> users;
    int scanned = 0;       // processes whose modules could be listed
    int inaccessible = 0;  // processes this user may not inspect
};

/// Other processes that have QnnHtp.dll or onnxruntime_providers_qnn.dll loaded
/// (best effort: processes that cannot be opened are counted, not inspected).
NpuUserScan scan_npu_users();

/// warn if another process has the QNN backend or EP loaded; pass otherwise.
/// Never fail: the scan cannot see every process, and a loaded DLL does not
/// mean the NPU is busy.
GateResult evaluate_npu_users(const NpuUserScan& scan);

// ---------------------------------------------------------- sustained load

/// The p50 of consecutive windows of `window_ms` of measured time (the running
/// sum of the latencies); a last partial window is dropped.
std::vector<double> windowed_p50(std::span<const double> latencies_ms, double window_ms);

/// last / first - 1 of a series (positive: slower at the end); nullopt with
/// fewer than 2 windows.
std::optional<double> drift_ratio(std::span<const double> series);

/// Whether sustained_load runs its legs at all. Burst latency (what the suite
/// publishes) is measured from a cool, recovered machine; sustained drift is a
/// characterization result about the device, recorded for its own sake, and
/// never a reason to fail the gate (see evaluate_sustained()).
enum class SustainedLoadMode { characterize, off };
std::string_view to_string(SustainedLoadMode mode);

/// One continuous run of the sustained-load check.
struct SustainedLeg {
    std::string label;
    double duration_s = 0;
    std::optional<std::string> failure;  // the run could not be done
    std::vector<double> p50_series_ms;   // windowed_p50()
    nlohmann::ordered_json details = nlohmann::ordered_json::object();
};

/// Reports every leg's drift as information, never as a gate failure: `off`
/// passes without running anything; otherwise `fail` only if a leg's own run
/// failed, or no legs are configured. A leg whose run succeeded but produced
/// fewer than two windows (too little data to compute a drift ratio) is
/// recorded as insufficient_data, not a failure.
GateResult evaluate_sustained(SustainedLoadMode mode, const std::vector<SustainedLeg>& legs,
                              double window_s);

// --------------------------------------------------------- thermal baseline

/// One run of the thermal probe: a short, fixed workload (default: ResNet-18
/// CPU FP32 batch 1) sized by --duration-s, never by a fixed iteration count,
/// so it is never thrown off by an unrepresentative calibration sample.
struct ThermalProbeReading {
    std::optional<std::string> failure;  // the probe's run could not be done
    double p50_ms = 0;
    int iterations = 0;
};

/// A probe with fewer than this many iterations is too little data to trust:
/// it never counts as "within tolerance" (bursts more measured time is sized
/// to the probe's duration_s; this only guards an unexpectedly slow model).
inline constexpr int kMinProbeIterations = 2;

/// probe.p50_ms / baseline_p50_ms - 1; nullopt if the probe failed or there is
/// no usable baseline.
std::optional<double> thermal_drift_ratio(const ThermalProbeReading& probe, double baseline_p50_ms);

/// Whether `probe` counts as recovered: it did not fail, has at least
/// kMinProbeIterations, and is no more than `tolerance_ratio` SLOWER than the
/// baseline. One-sided: a probe faster than the baseline is recovered however
/// much faster (a hot machine is slower; a faster one means the baseline itself
/// was taken warm, which thermal_faster_than_baseline reports as information).
/// A probe with too little data is never within tolerance (docs/suite.md,
/// "Thermal baseline and recovery").
bool thermal_within_tolerance(const ThermalProbeReading& probe, double baseline_p50_ms,
                              double tolerance_ratio);

/// A usable probe more than `tolerance_ratio` FASTER than the baseline: not a
/// failure, but a sign the baseline was taken on a machine that was not cool.
bool thermal_faster_than_baseline(const ThermalProbeReading& probe, double baseline_p50_ms,
                                  double tolerance_ratio);

/// pass: the baseline probe ran and produced at least kMinProbeIterations;
/// fail otherwise (a run failure, or too little data to trust as a reference).
GateResult evaluate_thermal_baseline(const ThermalProbeReading& probe);

/// One attempt of the recovery loop: how long was waited since the previous
/// attempt (or since sustained_load/the baseline ended), and the probe taken
/// after that wait.
struct ThermalRecoveryAttempt {
    double waited_s = 0;
    ThermalProbeReading probe;
};

/// pass: some attempt's probe is within tolerance of the baseline (recovered).
/// fail: there is no baseline, a probe's own run failed, or none of the
/// attempts recovered (whether because of genuine drift or because every
/// probe had too little data, which counts as not recovered, never as
/// passed). Records every attempt, the time to recovery, and the thresholds
/// used.
GateResult evaluate_thermal_recovery(double baseline_p50_ms, double tolerance_ratio,
                                     double max_wait_s,
                                     const std::vector<ThermalRecoveryAttempt>& attempts);

/// Whether an in-suite periodic probe is due: `elapsed_s` since the last probe
/// (of any kind) is at least `interval_min` minutes.
bool thermal_probe_due(double elapsed_s, double interval_min);

// ---------------------------------------------------------------- in flight

/// Waits between load samples when the load before a run is too high: 30 s,
/// then doubling, cut so that the waits add up to at most `max_wait_s`.
std::vector<double> backoff_schedule(double max_wait_s);

}  // namespace edgebench::suite
