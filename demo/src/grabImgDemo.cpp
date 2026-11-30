#include <MvCameraControl.h>
#include <chrono>
#include <iostream>
#include <thread>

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

    // 5. 获取帧
    using Clock = std::chrono::steady_clock;

    int64_t lastTimestamp = 0;
    auto lastTime = Clock::now();
    bool firstFrame = true;

    // 获取 100 帧图像
    for (int i = 0; i < 100; ++i) {
        MV_FRAME_OUT frame {};
        ret = MV_CC_GetImageBuffer(camera0.getHandle(), &frame, 1000);
        if (ret != MV_OK) {
            std::cerr << "Get image failed: 0x" << std::hex << ret << std::dec << '\n';
            continue;
        }

        auto now = Clock::now();

        const auto& info = frame.stFrameInfo;

        // SDK 时间戳的差值，暂时不假定单位
        auto deltaTime = firstFrame ? 0 : info.nHostTimeStamp - lastTimestamp;

        // 程序获取相邻两帧的时间间隔，单位 ms
        double intervalMs =
            firstFrame ? 0.0 : std::chrono::duration<double, std::milli>(now - lastTime).count();

        std::cout << "Frame: " << info.nFrameNum << " | Timestamp: " << info.nHostTimeStamp
                  << " | Delta: " << deltaTime << " | Interval: " << intervalMs << " ms"
                  << " | Address: " << static_cast<const void*>(frame.pBufAddr) << '\n';

        std::cout << "Width: " << info.nWidth << '\n';
        std::cout << "Height: " << info.nHeight << '\n';
        std::cout << "Data length: " << info.nFrameLen << '\n';
        std::cout << "Pixel type: 0x" << std::hex << info.enPixelType << std::dec << '\n';
        std::cout << "----------------------------\n";

        lastTimestamp = info.nHostTimeStamp;
        lastTime = now;
        firstFrame = false;

        MV_CC_FreeImageBuffer(camera0.getHandle(), &frame);
    }

    // 8. 停止采集
    MV_CC_StopGrabbing(camera0.getHandle());

} // 自动调用 Camera 的析构函数