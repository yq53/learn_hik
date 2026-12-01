#include "Camera.hpp"
#include "CocoLabels.hpp"
#include "YOLO.hpp"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace {

using Clock = std::chrono::steady_clock;

// 相机采集的图像
struct FramePacket {
    cv::Mat image;
    std::uint64_t sequence = 0;
};

// YOLO 推理结果
struct ResultPacket {
    cv::Mat image;
    std::vector<hik::Detection> detections;

    std::uint64_t sequence = 0;
    double inferenceMs = 0.0;
};

// 线程间共享状态
struct SharedState {
    // 最新图像缓冲区
    std::mutex frameMutex;
    std::condition_variable frameCv;

    FramePacket latestFrame;
    bool hasFrame = false;
    bool captureFinished = false;

    // 最新检测结果
    std::mutex resultMutex;

    ResultPacket latestResult;
    bool hasResult = false;

    // 线程控制
    std::atomic<bool> stopRequested { false };
    std::atomic<bool> inferenceFinished { false };

    // 性能统计
    std::atomic<double> captureFps { 0.0 };
    std::atomic<double> inferenceFps { 0.0 };
    std::atomic<double> lastInferenceMs { 0.0 };

    std::atomic<std::uint64_t> capturedFrames { 0 };
    std::atomic<std::uint64_t> processedFrames { 0 };
    std::atomic<std::uint64_t> droppedFrames { 0 };
    std::atomic<std::uint64_t> overwrittenResults { 0 };
};

// ==================================================
// 线程 1：相机采集
void captureWorker(Camera& camera, SharedState& state) {
    cv::Mat frame;

    std::uint64_t sequence = 0;
    std::uint64_t windowFrames = 0;

    int failedCount = 0;

    auto windowStart = Clock::now();

    try {
        while (!state.stopRequested.load()) {
            // 获取一帧图像
            if (!camera.read(frame)) {
                ++failedCount;

                if (failedCount >= 5) {
                    std::cerr << "[ERROR] Too many read failures\n";
                    break;
                }

                continue;
            }

            failedCount = 0;

            ++sequence;
            ++windowFrames;

            state.capturedFrames.store(sequence);

            // 更新最新帧
            {
                std::lock_guard<std::mutex> lock(state.frameMutex);

                // 如果上一帧还没被推理线程取走，就覆盖它
                if (state.hasFrame)
                    state.droppedFrames.fetch_add(1);

                // 移交 cv::Mat 所有权，不需要额外复制图像
                state.latestFrame.image = std::move(frame);
                state.latestFrame.sequence = sequence;

                state.hasFrame = true;
            }

            state.frameCv.notify_one();

            // 统计采集 FPS
            auto now = Clock::now();

            std::chrono::duration<double> elapsed = now - windowStart;

            if (elapsed.count() >= 1.0) {
                state.captureFps.store(windowFrames / elapsed.count());

                windowFrames = 0;
                windowStart = now;
            }
        }

    } catch (const std::exception& e) {
        std::cerr << "[Capture ERROR] " << e.what() << '\n';
        state.stopRequested.store(true);
    }

    // 通知推理线程：采集已经结束
    {
        std::lock_guard<std::mutex> lock(state.frameMutex);
        state.captureFinished = true;
    }

    state.frameCv.notify_one();

    std::cout << "[Capture] Thread finished\n";
}

// ==================================================
// 线程 2：YOLO 推理
void inferenceWorker(const std::string& enginePath, SharedState& state) {
    try {
        // 在推理线程内部初始化模型
        // 保证该线程独占 YOLO 和 Execution Context
        hik::YOLO model(enginePath);

        std::uint64_t windowFrames = 0;
        auto windowStart = Clock::now();

        while (true) {
            FramePacket packet;

            // 等待新图像
            {
                std::unique_lock<std::mutex> lock(state.frameMutex);

                state.frameCv.wait(lock, [&] { return state.hasFrame || state.captureFinished; });

                // 采集结束且没有剩余图像
                if (!state.hasFrame && state.captureFinished)
                    break;

                // 取走最新图像
                packet = std::move(state.latestFrame);

                state.hasFrame = false;
            }

            // 执行 YOLO 推理
            auto start = Clock::now();
            auto detections = model.detect(packet.image);
            auto end = Clock::now();
            
            double inferenceMs = std::chrono::duration<double, std::milli>(end - start).count();
            state.lastInferenceMs.store(inferenceMs);

            ++windowFrames;
            state.processedFrames.fetch_add(1);

            // 统计推理 FPS
            std::chrono::duration<double> elapsed = end - windowStart;
            if (elapsed.count() >= 1.0) {
                state.inferenceFps.store(windowFrames / elapsed.count());

                windowFrames = 0;
                windowStart = end;
            }

            // 整理推理结果
            ResultPacket result;

            result.image = std::move(packet.image);
            result.detections = std::move(detections);
            result.sequence = packet.sequence;
            result.inferenceMs = inferenceMs;

            // 发布最新检测结果
            {
                std::lock_guard<std::mutex> lock(state.resultMutex);

                if (state.hasResult)
                    state.overwrittenResults.fetch_add(1);

                state.latestResult = std::move(result);
                state.hasResult = true;
            }
        }

    } catch (const std::exception& e) {
        std::cerr << "[Inference ERROR] " << e.what() << '\n';
        state.stopRequested.store(true);
    }

    state.inferenceFinished.store(true);

    std::cout << "[Inference] Thread finished\n";
}

// ==================================================
// 绘制检测结果
void drawResult(ResultPacket& result, const SharedState& state) {
    cv::Mat& image = result.image;

    // 绘制检测框
    for (const auto& det: result.detections) {
        cv::Point topLeft(
            static_cast<int>(std::lround(det.x1)),
            static_cast<int>(std::lround(det.y1))
        );

        cv::Point bottomRight(
            static_cast<int>(std::lround(det.x2)),
            static_cast<int>(std::lround(det.y2))
        );

        cv::rectangle(image, topLeft, bottomRight, cv::Scalar(0, 255, 0), 2);

        std::string label = std::string(hik::getCocoClassName(det.classId)) + " ("
            + std::to_string(det.classId) + ") " + cv::format("%.2f", det.confidence);

        cv::putText(
            image,
            label,
            cv::Point(topLeft.x, std::max(20, topLeft.y - 8)),
            cv::FONT_HERSHEY_SIMPLEX,
            0.6,
            cv::Scalar(0, 255, 0),
            2
        );
    }

    // 绘制性能信息
    std::string status = cv::format(
        "CAP: %.1f FPS | INF: %.1f FPS | %.1f ms",
        state.captureFps.load(),
        state.inferenceFps.load(),
        result.inferenceMs
    );

    cv::putText(
        image,
        status,
        cv::Point(20, 40),
        cv::FONT_HERSHEY_SIMPLEX,
        0.8,
        cv::Scalar(0, 255, 255),
        2
    );
}

} // namespace

int main() {
    try {
        // ========== 1. 枚举相机 ==========
        MV_CC_DEVICE_INFO_LIST deviceList {};
        int ret = MV_CC_EnumDevices(MV_USB_DEVICE, &deviceList);
        if (ret != MV_OK || deviceList.nDeviceNum == 0) {
            std::cerr << "[ERROR] No camera found\n";
            return 1;
        }

        // ========== 2. 初始化相机 ==========
        Camera camera(deviceList.pDeviceInfo[0]);
        if (!camera.setTriggerMode(false))
            throw std::runtime_error("Set trigger mode failed");

        if (!camera.setLatestFrame())
            throw std::runtime_error("Set grab strategy failed");

        // ========== 3. 创建共享状态 ==========
        SharedState state;
        const std::string enginePath = "models/engine/yolo11m.engine";

        // ========== 4. 启动相机 ==========
        if (!camera.startGrabbing())
            throw std::runtime_error("Start camera failed");

        cv::namedWindow("Live YOLO Detection", cv::WINDOW_NORMAL);

        // ========== 5. 启动工作线程 ==========
        std::thread captureThread;
        std::thread inferenceThread;

        try {
            captureThread = std::thread(captureWorker, std::ref(camera), std::ref(state));
            inferenceThread = std::thread(inferenceWorker, enginePath, std::ref(state));

            // ========== 6. 主线程负责显示 ==========
            ResultPacket displayPacket;

            while (true) {
                bool newResult = false;
                bool resultPending = false;

                // 获取最新检测结果
                {
                    std::lock_guard<std::mutex> lock(state.resultMutex);

                    if (state.hasResult) {
                        displayPacket = std::move(state.latestResult);

                        state.hasResult = false;

                        newResult = true;
                    }

                    resultPending = state.hasResult;
                }

                // 只有新结果到达时才重新绘制
                if (newResult && !displayPacket.image.empty()) {
                    drawResult(displayPacket, state);

                    cv::imshow("Live YOLO Detection", displayPacket.image);
                }

                // 处理窗口事件
                int key = cv::waitKey(1) & 0xFF;

                if (key == 'q' || key == 'Q' || key == 27) {
                    state.stopRequested.store(true);
                    state.frameCv.notify_all();

                    break;
                }

                if (state.stopRequested.load())
                    break;

                // 所有工作完成后退出
                if (state.inferenceFinished.load() && !resultPending)
                    break;
            }

        } catch (...) {
            state.stopRequested.store(true);
            state.frameCv.notify_all();

            if (captureThread.joinable())
                captureThread.join();

            if (inferenceThread.joinable())
                inferenceThread.join();

            camera.stopGrabbing();
            cv::destroyAllWindows();

            throw;
        }

        // ========== 7. 关闭线程与设备 ==========
        state.stopRequested.store(true);
        state.frameCv.notify_all();

        if (captureThread.joinable())
            captureThread.join();

        camera.stopGrabbing();

        if (inferenceThread.joinable())
            inferenceThread.join();

        cv::destroyAllWindows();

        // ========== 8. 输出统计信息 ==========
        std::cout << "\n========== Performance Summary ==========\n";
        std::cout << "Captured frames: " << state.capturedFrames.load() << '\n';
        std::cout << "Processed frames: " << state.processedFrames.load() << '\n';
        std::cout << "Overwritten pending frames: " << state.droppedFrames.load() << '\n';
        std::cout << "Overwritten display results: " << state.overwrittenResults.load() << '\n';
        std::cout << "\n[OK] Live detection stopped\n";

    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << '\n';
        return 1;
    }

    return 0;
}
