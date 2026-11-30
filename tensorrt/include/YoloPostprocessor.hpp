#pragma once

#include "ImagePreprocessor.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace hik {

// 保存最终检测结果
struct Detection {
    float x1;
    float y1;
    float x2;
    float y2;

    float confidence;
    int classId;
};

// YOLO 后处理器
class YoloPostprocessor {
public:
    // 构造函数
    explicit YoloPostprocessor(
        float confThreshold = 0.25f,
        float nmsThreshold = 0.45f,
        std::size_t maxDetections = 300
    ):
        confThreshold_(confThreshold),
        nmsThreshold_(nmsThreshold),
        maxDetections_(maxDetections) {
        if (confThreshold_ < 0.0f || confThreshold_ > 1.0f || nmsThreshold_ < 0.0f
            || nmsThreshold_ > 1.0f || maxDetections_ == 0)
        {
            throw std::invalid_argument("Invalid postprocessor parameters");
        }
    }

    // 执行完整后处理
    std::vector<Detection> process(
        const std::vector<float>& output,
        int outputChannels,
        int numCandidates,
        const LetterboxInfo& letterbox
    ) const {
        // 1. 检查模型输出尺寸
        if (outputChannels <= 4 || numCandidates <= 0)
            throw std::invalid_argument("Invalid YOLO output shape");

        const std::size_t expectedSize = static_cast<std::size_t>(outputChannels) * numCandidates;

        if (output.size() != expectedSize)
            throw std::invalid_argument("YOLO output size mismatch");

        // 2. 检查坐标变换信息
        if (letterbox.originalWidth <= 0 || letterbox.originalHeight <= 0
            || !std::isfinite(letterbox.scale) || letterbox.scale <= 0.0f)
        {
            throw std::invalid_argument("Invalid letterbox information");
        }

        const int numClasses = outputChannels - 4;

        // 3. 解码候选框
        std::vector<Candidate> candidates;
        candidates.reserve(numCandidates);

        for (int i = 0; i < numCandidates; ++i) {
            // 提取中心坐标和宽高
            const float cx = output[0 * numCandidates + i];
            const float cy = output[1 * numCandidates + i];
            const float w = output[2 * numCandidates + i];
            const float h = output[3 * numCandidates + i];

            // 排除无效坐标
            if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(w) || !std::isfinite(h)
                || w <= 0.0f || h <= 0.0f)
            {
                continue;
            }

            // 寻找置信度最高的类别
            float bestScore = -1.0f;
            int bestClass = -1;

            for (int c = 0; c < numClasses; ++c) {
                const float score = output[(4 + c) * numCandidates + i];

                if (std::isfinite(score) && score > bestScore) {
                    bestScore = score;
                    bestClass = c;
                }
            }

            // 置信度过滤
            if (bestClass < 0 || bestScore < confThreshold_)
                continue;

            // xywh 转换为 xyxy
            Candidate candidate;

            candidate.x1 = cx - w / 2.0f;
            candidate.y1 = cy - h / 2.0f;
            candidate.x2 = cx + w / 2.0f;
            candidate.y2 = cy + h / 2.0f;

            candidate.confidence = bestScore;
            candidate.classId = bestClass;

            candidates.push_back(candidate);
        }

        // 4. 按置信度从高到低排序
        std::stable_sort(
            candidates.begin(),
            candidates.end(),
            [](const Candidate& a, const Candidate& b) { return a.confidence > b.confidence; }
        );

        // 5. NMS
        std::vector<bool> suppressed(candidates.size(), false);

        std::vector<Candidate> selected;
        selected.reserve(std::min(maxDetections_, candidates.size()));

        for (std::size_t i = 0; i < candidates.size(); ++i) {
            if (suppressed[i])
                continue;

            // 保留当前置信度最高的候选框
            selected.push_back(candidates[i]);

            if (selected.size() >= maxDetections_)
                break;

            // 与后续候选框比较
            for (std::size_t j = i + 1; j < candidates.size(); ++j) {
                if (suppressed[j])
                    continue;

                // 不同类别不进行抑制
                if (candidates[i].classId != candidates[j].classId)
                    continue;

                // 计算 IoU
                const float iou = calculateIoU(candidates[i], candidates[j]);

                // 超过阈值则抑制
                if (iou > nmsThreshold_)
                    suppressed[j] = true;
            }
        }

        // 6. 坐标恢复并生成最终检测结果
        std::vector<Detection> detections;
        detections.reserve(selected.size());

        for (const auto& candidate: selected) {
            Detection det;

            // 模型输入坐标 -> 原始图片坐标
            det.x1 = (candidate.x1 - letterbox.padLeft) / letterbox.scale;

            det.y1 = (candidate.y1 - letterbox.padTop) / letterbox.scale;

            det.x2 = (candidate.x2 - letterbox.padLeft) / letterbox.scale;

            det.y2 = (candidate.y2 - letterbox.padTop) / letterbox.scale;

            // 限制在原始图片范围内
            det.x1 = std::clamp(det.x1, 0.0f, static_cast<float>(letterbox.originalWidth - 1));

            det.y1 = std::clamp(det.y1, 0.0f, static_cast<float>(letterbox.originalHeight - 1));

            det.x2 = std::clamp(det.x2, 0.0f, static_cast<float>(letterbox.originalWidth - 1));

            det.y2 = std::clamp(det.y2, 0.0f, static_cast<float>(letterbox.originalHeight - 1));

            // 排除裁剪后无效的检测框
            if (det.x2 <= det.x1 || det.y2 <= det.y1)
                continue;

            det.confidence = candidate.confidence;
            det.classId = candidate.classId;

            detections.push_back(det);
        }

        return detections;
    }

private:
    // 内部候选框，坐标仍处于模型输入坐标系
    struct Candidate {
        float x1;
        float y1;
        float x2;
        float y2;

        float confidence;
        int classId;
    };

    // 计算两个候选框的 IoU
    static float calculateIoU(const Candidate& a, const Candidate& b) {
        const float x1 = std::max(a.x1, b.x1);
        const float y1 = std::max(a.y1, b.y1);

        const float x2 = std::min(a.x2, b.x2);
        const float y2 = std::min(a.y2, b.y2);

        const float intersectionWidth = std::max(0.0f, x2 - x1);

        const float intersectionHeight = std::max(0.0f, y2 - y1);

        const float intersectionArea = intersectionWidth * intersectionHeight;

        const float areaA = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);

        const float areaB = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);

        const float unionArea = areaA + areaB - intersectionArea;

        if (unionArea <= 0.0f)
            return 0.0f;

        return intersectionArea / unionArea;
    }

    float confThreshold_;
    float nmsThreshold_;
    std::size_t maxDetections_;
};

} // namespace hik
