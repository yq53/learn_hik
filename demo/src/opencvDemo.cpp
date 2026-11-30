#include <MvCameraControl.h>
#include <iostream>
#include <opencv2/opencv.hpp>

// RAII 相机类
class Camera {
public:
    explicit Camera(MV_CC_DEVICE_INFO* device) {
        // 1. 创建句柄
        int ret = MV_CC_CreateHandle(&handle_, device);
        if (ret != MV_OK)
            throw std::runtime_error("Create handle failed");

        // 2. 启动设备
        ret = MV_CC_OpenDevice(handle_);
        if (ret != MV_OK) {
            MV_CC_DestroyHandle(handle_);
            handle_ = nullptr;

            throw std::runtime_error("Open device failed");
        }
    }

    // 自动关闭设备 并 销毁句柄
    ~Camera() {
        if (handle_ != nullptr) {
            MV_CC_CloseDevice(handle_);
            MV_CC_DestroyHandle(handle_);
        }
    }

    // 禁止复制
    Camera(const Camera&) = delete;
    Camera& operator=(const Camera&) = delete;

    // 获取相机句柄
    void* getHandle() const {
        return handle_;
    }

private:
    void* handle_ = nullptr;
};

int main() {
    // 1. 枚举相机
    MV_CC_DEVICE_INFO_LIST deviceList {};
    int ret = MV_CC_EnumDevices(MV_USB_DEVICE, &deviceList);
    if (ret != MV_OK || deviceList.nDeviceNum == 0)
        return 1;

    // 2. 创建相机对象
    Camera camera0(deviceList.pDeviceInfo[0]);

    // 3. 关闭触发模式
    ret = MV_CC_SetEnumValue(camera0.getHandle(), "TriggerMode", 0);
    if (ret != MV_OK) {
        std::cerr << "Set trigger mode failed.\n";
        return 1;
    }

    // 4. 开始采集
    ret = MV_CC_SetGrabStrategy(camera0.getHandle(), MV_GrabStrategy_LatestImagesOnly);
    if (ret != MV_OK) {
        std::cerr << "Set grab strategy failed.\n";
        return 1;
    }

    ret = MV_CC_StartGrabbing(camera0.getHandle());
    if (ret != MV_OK) {
        std::cerr << "Start grabbing failed: 0x" << std::hex << ret << '\n';

        return 1;
    }
    std::cout << "Start grabbing.\n";

    // 5. 创建显示窗口
    cv::namedWindow("Camera", cv::WINDOW_NORMAL);

    cv::Mat bgr;

    // 6. 循环获取图像
    while (true) {
        MV_FRAME_OUT frame {};
        ret = MV_CC_GetImageBuffer(camera0.getHandle(), &frame, 1000);
        if (ret != MV_OK) {
            std::cerr << "Get image failed: 0x" << std::hex << ret << '\n';
            break;
        }

        const auto& info = frame.stFrameInfo;

        // 检查像素格式
        if (info.enPixelType != PixelType_Gvsp_BayerRG8) {
            MV_CC_FreeImageBuffer(camera0.getHandle(), &frame);
            std::cerr << "Unsupported pixel format.\n";
            break;
        }

        // 引用原始图像数据
        cv::Mat raw(info.nHeight, info.nWidth, CV_8UC1, frame.pBufAddr);

        // BayerRG8 -> BGR8
        cv::cvtColor(raw, bgr, cv::COLOR_BayerBG2BGR);

        // 归还 SDK 缓冲区
        MV_CC_FreeImageBuffer(camera0.getHandle(), &frame);

        // 显示当前图像
        cv::imshow("Camera", bgr);

        // 按 ESC 退出循环
        if (cv::waitKey(1) == 'q')
            break;
    }

    // 7. 停止采集
    MV_CC_StopGrabbing(camera0.getHandle());

    // 8. 销毁显示窗口
    cv::destroyAllWindows();

} // 自动调用 Camera 的析构函数