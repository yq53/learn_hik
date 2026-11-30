#include "Camera.hpp"

int main() {
    try {
        // 1. 枚举 USB 相机
        MV_CC_DEVICE_INFO_LIST deviceList{};

        int ret = MV_CC_EnumDevices(
            MV_USB_DEVICE, &deviceList
        );

        if (ret != MV_OK || deviceList.nDeviceNum == 0) {
            std::fprintf(stderr, "No camera found\n");
            return 1;
        }

        // 2. 创建相机
        Camera camera(deviceList.pDeviceInfo[0]);

        // 3. 配置相机
        if (!camera.setTriggerMode(false))
            return 1;

        if (!camera.setLatestFrame())
            return 1;

        // 4. 开始采集
        if (!camera.startGrabbing())
            return 1;

        cv::namedWindow("Camera", cv::WINDOW_NORMAL);

        cv::Mat image;

        // 5. 循环读取图像
        while (camera.read(image)) {
            cv::imshow("Camera", image);

            if (cv::waitKey(1) == 'q')
                break;
        }

        cv::destroyAllWindows();

    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }

    return 0;
}