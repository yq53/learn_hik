#include <MvCameraControl.h>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <cstdint>
#include <cstdio>
#include <stdexcept>

// RAII 相机类
class Camera {
public:
    // ========== 相机生命周期管理 ==========
    explicit Camera(MV_CC_DEVICE_INFO* device) {
        // 1. 创建句柄
        int ret = MV_CC_CreateHandle(&handle_, device);
        if (ret != MV_OK) {
            printError("Create handle failed", ret);
            throw std::runtime_error("Create handle failed");
        }

        // 2. 启动设备
        ret = MV_CC_OpenDevice(handle_);
        if (ret != MV_OK) {
            printError("Open device failed", ret);
            MV_CC_DestroyHandle(handle_);
            handle_ = nullptr;

            throw std::runtime_error("Open device failed");
        }
    }

    ~Camera() noexcept {
        if (handle_ != nullptr) {
            stopGrabbing(); // 停止采集

            int ret = MV_CC_CloseDevice(handle_);   // 关闭设备
            if (ret != MV_OK)
                printError("Close device failed", ret);

            ret = MV_CC_DestroyHandle(handle_);     // 摧毁句柄
            if (ret != MV_OK)
                printError("Destroy handle failed", ret);
        }
    }

    // 禁止复制
    Camera(const Camera&) = delete;
    Camera& operator=(const Camera&) = delete;

    // ========== 采集状态管理 ==========

    // 开始采集
    bool startGrabbing() {
        if (grabbing_)
            return true;

        int ret = MV_CC_StartGrabbing(handle_);
        if (ret != MV_OK) {
            printError("Start grabbing failed", ret);
            return false;
        }

        grabbing_ = true;
        return true;
    }

    // 停止采集
    bool stopGrabbing() noexcept {
        if (!grabbing_)
            return true;

        int ret = MV_CC_StopGrabbing(handle_);
        if (ret != MV_OK) {
            printError("Stop grabbing failed", ret);
            return false;
        }

        grabbing_ = false;
        return true;
    }

    // 是否正在采集
    bool isGrabbing() const {
        return grabbing_;
    }

    // ========== 相机参数设置 ==========

    // 触发模式开关
    bool setTriggerMode(bool enable) {
        int ret = MV_CC_SetEnumValue(handle_, "TriggerMode", enable ? 1 : 0);
        if (ret != MV_OK) {
            printError("Set trigger mode failed", ret);
            return false;
        }

        return true;
    }

    // 设置为采集最新图像
    bool setLatestFrame() {
        int ret = MV_CC_SetGrabStrategy(handle_, MV_GrabStrategy_LatestImagesOnly);
        if (ret != MV_OK) {
            printError("Set grab strategy failed", ret);
            return false;
        }

        return true;
    }

    // 设置曝光时间
    bool setExposure(float exposure) {
        int ret = MV_CC_SetFloatValue(handle_, "ExposureTime", exposure);
        if (ret != MV_OK) {
            printError("Set exposure failed", ret);
            return false;
        }

        return true;
    }

    // 设置信号增益
    bool setGain(float gain) {
        int ret = MV_CC_SetFloatValue(handle_, "Gain", gain);
        if (ret != MV_OK) {
            printError("Set gain failed", ret);
            return false;
        }

        return true;
    }

    // ========== 图像获取 ==========

    bool read(cv::Mat& image, std::int64_t* timestamp = nullptr) {
        if (!grabbing_)
            return false;

        // 获取 SDK 缓冲区
        FrameBuffer buffer(handle_);
        if (!buffer.valid())
            return false;

        const auto& frame = buffer.get();
        const auto& info = frame.stFrameInfo;

        // 暂时只支持当前相机使用的 BayerRG8
        if (info.enPixelType != PixelType_Gvsp_BayerRG8) {
            std::fprintf(stderr, "Unsupported pixel format\n");
            return false;
        }

        // 检查图像数据是否符合紧密排列的 Bayer8 格式
        if (frame.pBufAddr == nullptr || info.nWidth == 0 || info.nHeight == 0
            || info.nFrameLen != static_cast<std::uint64_t>(info.nWidth) * info.nHeight)
        {
            std::fprintf(stderr, "Invalid image data\n");
            return false;
        }

        // 引用 SDK 原始图像内存
        cv::Mat raw(info.nHeight, info.nWidth, CV_8UC1, frame.pBufAddr);

        // 转换为独立的 BGR 图像
        cv::cvtColor(raw, image, cv::COLOR_BayerBG2BGR);

        // 可选：向调用者传递图像时间戳
        if (timestamp != nullptr)
            *timestamp = info.nHostTimeStamp;

        return true;

        // buffer 自动析构，归还 SDK 缓冲区
    }

private:
    void* handle_ = nullptr;
    bool grabbing_ = false;

    // 统一打印 SDK 错误信息
    static void printError(const char* msg, int ret) noexcept {
        std::fprintf(stderr, "%s: 0x%x\n", msg, static_cast<unsigned int>(ret));
    }

    // SDK 图像缓冲区 RAII 管理类
    class FrameBuffer {
    public:
        explicit FrameBuffer(void* handle, unsigned int timeout = 1000): handle_(handle) {
            // 获取缓冲区
            int ret = MV_CC_GetImageBuffer(handle_, &frame_, timeout);
            if (ret != MV_OK) {
                printError("Get image failed", ret);
                return;
            }

            acquired_ = true;
        }

        ~FrameBuffer() noexcept {
            if (acquired_) {
                // 释放缓冲区
                int ret = MV_CC_FreeImageBuffer(handle_, &frame_);
                if (ret != MV_OK)
                    printError("Free image buffer failed", ret);
            }
        }

        // 禁止复制
        FrameBuffer(const FrameBuffer&) = delete;
        FrameBuffer& operator=(const FrameBuffer&) = delete;

        // 判断是否成功获取图像
        bool valid() const {
            return acquired_;
        }

        // 获取帧信息
        const MV_FRAME_OUT& get() const {
            return frame_;
        }

    private:
        void* handle_;
        MV_FRAME_OUT frame_ {};
        bool acquired_ = false;
    };
};

int main() {
    try {
        // 1. 枚举 USB 相机
        MV_CC_DEVICE_INFO_LIST deviceList {};

        int ret = MV_CC_EnumDevices(MV_USB_DEVICE, &deviceList);
        if (ret != MV_OK || deviceList.nDeviceNum == 0) {
            std::fprintf(stderr, "No camera found\n");
            return 1;
        }

        // 2. 创建相机
        Camera camera(deviceList.pDeviceInfo[0]);

        // 3. 配置相机
        if (!camera.setTriggerMode(false))  // 触发模式
            return 1;

        if (!camera.setLatestFrame())   // 采集方式
            return 1;

        // 4. 开始采集
        if (!camera.startGrabbing())
            return 1;

        // 创建显示窗口
        cv::namedWindow("Camera", cv::WINDOW_NORMAL);

        cv::Mat image;

        // 5. 循环读取图像
        while (camera.read(image)) {
            cv::imshow("Camera", image);
            if (cv::waitKey(1) == 'q')
                break;
        }

        cv::destroyAllWindows();

        // 不需要手动停止采集、关闭相机、销毁句柄

    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }

    return 0;
}