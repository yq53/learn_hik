#include "YOLO.hpp"

#include <opencv2/opencv.hpp>

#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

int main() {
    try {
        // ========== 1. 配置路径 ==========
        const std::string enginePath = "models/engine/yolo11m.engine";
        const std::string imagePath = "samples/test/imgs/test01.jpg";
        const std::string outputPath = "results/imgs/yolo_result.jpg";

        // ========== 2. 读取图片 ==========
        cv::Mat image = cv::imread(imagePath);
        if (image.empty())
            throw std::runtime_error("Failed to load image");

        std::cout << "Original image: " << image.cols << " x " << image.rows << '\n';

        // ========== 3. 初始化 YOLO ==========
        hik::YOLO model(enginePath, 0.25f, 0.45f, 300);
        std::cout << "Model input: " << model.getInputWidth() << " x " << model.getInputHeight()
                  << '\n';

        // ========== 4. 执行检测 ==========
        auto detections = model.detect(image);
        std::cout << "\n========== Detection Results ==========\n";
        std::cout << "Total detections: " << detections.size() << '\n';

        // ========== 5. 绘制检测结果 ==========
        cv::Mat resultImage = image.clone();
        for (const auto& det: detections) {
            cv::Point topLeft(
                static_cast<int>(std::round(det.x1)),
                static_cast<int>(std::round(det.y1))
            );

            cv::Point bottomRight(
                static_cast<int>(std::round(det.x2)),
                static_cast<int>(std::round(det.y2))
            );

            cv::rectangle(resultImage, topLeft, bottomRight, cv::Scalar(0, 255, 0), 2);

            std::string label =
                "ID " + std::to_string(det.classId) + " " + cv::format("%.2f", det.confidence);

            cv::putText(
                resultImage,
                label,
                cv::Point(topLeft.x, std::max(15, topLeft.y - 8)),
                cv::FONT_HERSHEY_SIMPLEX,
                0.6,
                cv::Scalar(0, 255, 0),
                2
            );

            std::cout << "Class: " << det.classId << " Confidence: " << det.confidence << '\n';
        }

        // ========== 6. 保存结果 ==========
        std::filesystem::create_directories("results/imgs");
        if (!cv::imwrite(outputPath, resultImage))
            throw std::runtime_error("Failed to save image");

        std::cout << "\n[OK] Result saved: " << outputPath << '\n';

        // ========== 7. 显示结果 ==========
        cv::imshow("YOLO Detection", resultImage);
        cv::waitKey(0);
        cv::destroyAllWindows();

    } catch (const std::exception& e) {
        std::cerr << "\n[ERROR] " << e.what() << '\n';
        return 1;
    }

    return 0;
}
