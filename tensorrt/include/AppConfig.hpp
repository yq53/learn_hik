#pragma once

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>

namespace hik {

// 相机配置
struct CameraConfig {
    bool triggerMode = false;
    bool latestFrame = true;

    std::optional<float> exposureUs;
    std::optional<float> gain;
};

// 推理配置
struct InferenceConfig {
    std::filesystem::path enginePath;

    float confidenceThreshold = 0.25f;
    float nmsThreshold = 0.45f;

    std::size_t maxDetections = 300;
};

// 显示配置
struct DisplayConfig {
    std::string windowName = "Live YOLO Detection";

    bool showLabels = true;
    bool showFps = true;

    int waitKeyDelayMs = 1;
};

// 应用程序总配置
class AppConfig {
public:
    CameraConfig camera;
    InferenceConfig inference;
    DisplayConfig display;

    // 读取 YAML 配置文件
    static AppConfig
    load(const std::filesystem::path& configPath, const std::filesystem::path& projectRoot) {
        YAML::Node root = YAML::LoadFile(configPath.string());

        if (!root.IsMap())
            throw std::runtime_error("Invalid configuration root");

        AppConfig config;

        // ========== 模型路径 ==========

        const YAML::Node model = root["model"];

        if (!model || !model["engine_path"])
            throw std::runtime_error("Missing model.engine_path");

        std::filesystem::path enginePath = model["engine_path"].as<std::string>();

        if (enginePath.empty())
            throw std::runtime_error("Empty engine path");

        // 所有相对路径统一以项目根目录为基准
        if (enginePath.is_relative())
            enginePath = projectRoot / enginePath;

        config.inference.enginePath = std::filesystem::absolute(enginePath).lexically_normal();

        if (!std::filesystem::is_regular_file(config.inference.enginePath))
            throw std::runtime_error(
                "Engine file not found: " + config.inference.enginePath.string()
            );

        // ========== 推理参数 ==========

        const YAML::Node inference = root["inference"];

        config.inference.confidenceThreshold =
            readOr<float>(inference, "confidence_threshold", 0.25f);

        config.inference.nmsThreshold = readOr<float>(inference, "nms_threshold", 0.45f);

        config.inference.maxDetections = readOr<std::size_t>(inference, "max_detections", 300);

        // ========== 相机参数 ==========

        const YAML::Node camera = root["camera"];

        config.camera.triggerMode = readOr<bool>(camera, "trigger_mode", false);

        config.camera.latestFrame = readOr<bool>(camera, "latest_frame", true);

        const YAML::Node exposure = camera["exposure_us"];

        if (exposure && !exposure.IsNull())
            config.camera.exposureUs = exposure.as<float>();

        const YAML::Node gain = camera["gain"];

        if (gain && !gain.IsNull())
            config.camera.gain = gain.as<float>();

        // ========== 显示参数 ==========

        const YAML::Node display = root["display"];

        config.display.windowName =
            readOr<std::string>(display, "window_name", "Live YOLO Detection");

        config.display.showLabels = readOr<bool>(display, "show_labels", true);

        config.display.showFps = readOr<bool>(display, "show_fps", true);

        config.display.waitKeyDelayMs = readOr<int>(display, "wait_key_delay_ms", 1);

        // ========== 参数检查 ==========

        if (!std::isfinite(config.inference.confidenceThreshold)
            || config.inference.confidenceThreshold < 0.0f
            || config.inference.confidenceThreshold > 1.0f)
        {
            throw std::invalid_argument("Invalid confidence threshold");
        }

        if (!std::isfinite(config.inference.nmsThreshold) || config.inference.nmsThreshold < 0.0f
            || config.inference.nmsThreshold > 1.0f)
        {
            throw std::invalid_argument("Invalid NMS threshold");
        }

        if (config.inference.maxDetections == 0)
            throw std::invalid_argument("Invalid max detections");

        if (config.display.windowName.empty() || config.display.waitKeyDelayMs <= 0) {
            throw std::invalid_argument("Invalid display configuration");
        }

        if (config.camera.exposureUs
            && (!std::isfinite(*config.camera.exposureUs) || *config.camera.exposureUs <= 0.0f))
        {
            throw std::invalid_argument("Invalid camera exposure");
        }

        if (config.camera.gain
            && (!std::isfinite(*config.camera.gain) || *config.camera.gain < 0.0f)) {
            throw std::invalid_argument("Invalid camera gain");
        }

        return config;
    }

private:
    // 读取配置项；不存在时使用默认值
    template<typename T>
    static T readOr(const YAML::Node& node, const char* key, T defaultValue) {
        const YAML::Node value = node[key];

        if (!value)
            return defaultValue;

        return value.as<T>();
    }
};

} // namespace hik
