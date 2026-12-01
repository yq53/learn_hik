#include "Camera.hpp"

#include <chrono>
#include <cstdio>
#include <exception>
#include <iostream>

int main() {
    try {
        // ========== 1. 枚举相机 ==========
        MV_CC_DEVICE_INFO_LIST deviceList {};
        int ret = MV_CC_EnumDevices(MV_USB_DEVICE, &deviceList);
        if (ret != MV_OK) {
            std::cerr << "Enum devices failed: 0x" << std::hex << ret << std::dec << '\n';
            return 1;
        }

        if (deviceList.nDeviceNum == 0) {
            std::cerr << "No camera found\n";
            return 1;
        }

        std::cout << "Found " << deviceList.nDeviceNum << " camera(s)\n";

        // ========== 2. 初始化相机 ==========
        Camera camera(deviceList.pDeviceInfo[0]);
        if (!camera.setTriggerMode(false))
            return 1;

        if (!camera.setLatestFrame())
            return 1;

        if (!camera.startGrabbing())
            return 1;

        std::cout << "[OK] Camera started\n";

        // ========== 3. 创建显示窗口 ==========
        const std::string windowName = "Hikrobot Camera";
        cv::namedWindow(windowName, cv::WINDOW_NORMAL);
        cv::Mat frame;

        // ========== 4. FPS 统计 ==========
        using Clock = std::chrono::steady_clock;
        auto fpsStart = Clock::now();
        int frameCount = 0;
        double fps = 0.0;

        // 连续读取失败次数
        int failedCount = 0;
        constexpr int maxFailedCount = 5;

        // ========== 5. 实时采集与显示 ==========
        std::cout << "[OK] Start camera streaming\n";
        std::cout << "Press ESC or Q to exit\n";

        while (true) {
            // 获取一帧图像
            if (!camera.read(frame)) {
                ++failedCount;
                if (failedCount >= maxFailedCount) {
                    std::cerr << "Too many consecutive read failures\n";
                    break;
                }
                continue;
            }

            failedCount = 0;

            // 更新 FPS
            ++frameCount;
            auto now = Clock::now();
            std::chrono::duration<double> elapsed = now - fpsStart;
            if (elapsed.count() >= 1.0) {
                fps = frameCount / elapsed.count();
                frameCount = 0;
                fpsStart = now;
            }

            // 绘制 FPS
            cv::putText(
                frame,
                cv::format("Loop FPS: %.1f", fps),
                cv::Point(20, 40),
                cv::FONT_HERSHEY_SIMPLEX,
                1.0,
                cv::Scalar(0, 255, 0),
                2,
                cv::LINE_AA
            );

            // 显示图像
            cv::imshow(windowName, frame);

            // 检查退出按键
            int key = cv::waitKey(1) & 0xFF;

            if (key == 'q' || key == 'Q' || key == 27)
                break;
        }

        // ========== 6. 释放资源 ==========
        cv::destroyAllWindows();
        camera.stopGrabbing();
        std::cout << "[OK] Camera stopped\n";

    } catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << '\n';
        return 1;
    }

    return 0;
}
