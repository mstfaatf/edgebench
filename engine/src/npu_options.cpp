#include "edgebench/npu_options.hpp"

#include <algorithm>

#include "edgebench/ep_context_cache.hpp"
#include "edgebench/ort_loader.hpp"

namespace edgebench {

bool is_htp_performance_mode(std::string_view mode) {
    return std::find(kHtpPerformanceModes.begin(), kHtpPerformanceModes.end(), mode) !=
           kHtpPerformanceModes.end();
}

std::string htp_performance_modes_list() {
    std::string out;
    for (std::string_view mode : kHtpPerformanceModes) {
        if (!out.empty())
            out += ", ";
        out += mode;
    }
    return out;
}

bool is_htp_graph_finalization_mode(std::string_view mode) {
    return std::find(kHtpGraphFinalizationModes.begin(), kHtpGraphFinalizationModes.end(),
                     mode) != kHtpGraphFinalizationModes.end();
}

Error with_vtcm_failure_hint(Error error, const RunConfig& config) {
    if (!config.htp_vtcm_mb || error.kind != "session_creation_failed")
        return error;
    error.message += " NPU session creation failed with --htp-vtcm-mb " +
                     std::to_string(*config.htp_vtcm_mb) +
                     "; the value may exceed this device's VTCM size (8 MB on HTP v73 Snapdragon "
                     "X). Try a smaller value or omit the flag.";
    return error;
}

std::string htp_graph_finalization_modes_list() {
    std::string out;
    for (std::string_view mode : kHtpGraphFinalizationModes) {
        if (!out.empty())
            out += ", ";
        out += mode;
    }
    return out;
}

std::map<std::string, std::string> compile_relevant_ep_options(
    const std::map<std::string, std::string>& ep_options) {
    std::map<std::string, std::string> out;
    for (const auto& [key, value] : ep_options) {
        if (key != "backend_path" && key != "htp_performance_mode" &&
            key != "enable_htp_fp16_precision")
            out.emplace(key, value);
    }
    return out;
}

std::string effective_htp_performance_mode(const RunConfig& config) {
    return config.htp_performance_mode.value_or(std::string(kDefaultHtpPerformanceMode));
}

std::map<std::string, std::string> qnn_ep_options(const RunConfig& config,
                                                  const std::filesystem::path& backend_path) {
    std::map<std::string, std::string> options = {
        {"backend_path", path_to_utf8(backend_path)},
        {"htp_performance_mode", effective_htp_performance_mode(config)},
    };
    if (config.npu_fp16)
        options["enable_htp_fp16_precision"] = "1";
    if (config.htp_graph_finalization_mode)
        options[std::string(kHtpGraphFinalizationOption)] = *config.htp_graph_finalization_mode;
    if (config.htp_vtcm_mb)
        options[std::string(kHtpVtcmOption)] = std::to_string(*config.htp_vtcm_mb);
    return options;
}

std::map<std::string, std::string> qnn_session_config(const RunConfig& config) {
    std::map<std::string, std::string> entries = {
        {"session.disable_cpu_ep_fallback", config.strict ? "1" : "0"},
        {std::string(kEpContextEnableKey), "0"},
    };
    if (config.uses_ep_context())
        entries.emplace(kEpContextEmbedModeKey, kEpContextEmbedMode);
    return entries;
}

std::map<std::string, std::string> qnn_context_build_config(
    const RunConfig& config, const std::filesystem::path& context_model) {
    std::map<std::string, std::string> entries = qnn_session_config(config);
    entries[std::string(kEpContextEnableKey)] = "1";
    entries[std::string(kEpContextFilePathKey)] = path_to_utf8(context_model);
    entries[std::string(kEpContextEmbedModeKey)] = std::string(kEpContextEmbedMode);
    return entries;
}

Result<std::optional<std::string>> requested_compute_precision(const RunConfig& config,
                                                               const ModelPrecision& stored) {
    if (config.provider != ProviderKind::npu)
        return std::optional<std::string>();
    const std::string file = path_to_utf8(config.model.filename());
    const bool int8_qdq = stored.stored_precision == "int8" &&
                          stored.quantization_method == "static" &&
                          stored.quantization_format == "qdq";
    const bool fp32 = stored.stored_precision == "fp32" && stored.quantization_method == "none";
    if (int8_qdq) {
        if (config.npu_fp16) {
            return Error{ExitCode::usage_error, "npu_fp16_needs_fp32_model",
                         "--npu-fp16 applies to FP32 models only; " + file +
                             " is an INT8 QDQ model and runs on the NPU as INT8"};
        }
        return std::optional<std::string>("int8");
    }
    if (fp32) {
        if (!config.npu_fp16) {
            return Error{ExitCode::usage_error, "npu_fp32_needs_fp16",
                         "the NPU has no FP32 compute: " + file +
                             " is an FP32 model; pass --npu-fp16 to run it with FP16 compute "
                             "(recorded as compute precision fp16)"};
        }
        return std::optional<std::string>("fp16");
    }
    std::string what = "stored precision " + stored.stored_precision;
    if (stored.quantization_method != "none") {
        what += ", " + stored.quantization_method + " quantization";
        if (stored.quantization_format)
            what += " (" + *stored.quantization_format + ")";
    }
    return Error{ExitCode::usage_error, "npu_precision_unsupported",
                 file + " (" + what +
                     ") cannot run on the NPU: supported are INT8 QDQ models with static "
                     "quantization, and FP32 models with --npu-fp16"};
}

std::optional<std::string> precision_notes(const ModelPrecision& stored,
                                           const std::optional<std::string>& compute_precision) {
    if (compute_precision == "fp16" && stored.stored_precision == "fp32") {
        return "Stored as FP32; the QNN HTP backend computes in FP16 "
               "(enable_htp_fp16_precision = 1). The NPU has no FP32 compute.";
    }
    return std::nullopt;
}

std::optional<EffectivePrecision> effective_precision(
    ProviderKind provider, const ModelPrecision& stored,
    const std::optional<std::string>& compute_precision) {
    const std::string& s = stored.stored_precision;
    if (provider == ProviderKind::cpu) {
        if (s != "fp32" && s != "fp16" && s != "int8")
            return std::nullopt;
        return EffectivePrecision{s, s, "model"};
    }
    if (!compute_precision)
        return std::nullopt;
    const bool fp16_of_fp32 = *compute_precision == "fp16" && s == "fp32";
    return EffectivePrecision{s, *compute_precision,
                              fp16_of_fp32 ? "enable_htp_fp16_precision" : "model"};
}

}  // namespace edgebench
