#include <MvCameraControl.h>
#include <iostream>

int main() {
    // 获取设备列表信息
    MV_CC_DEVICE_INFO_LIST deviceList {};   // 结构体
    int ret = MV_CC_EnumDevices(MV_USB_DEVICE, &deviceList);
    if (ret != MV_OK) {
        std::cerr << "Enum devices failed: 0x" << std::hex << ret << '\n';
        return 1;
    }
    std::cout << "Camera count: " << deviceList.nDeviceNum << '\n';

    for (unsigned int i = 0; i < deviceList.nDeviceNum; ++i) {
        auto* device = deviceList.pDeviceInfo[i];   // 设备信息

        if (device == nullptr)
            continue;

        // 输出相机编号 i 以及 相机型号
        std::cout << "[Camera " << i << "]: " << device->SpecialInfo.stUsb3VInfo.chModelName << '\n';
    }

    return 0;
}