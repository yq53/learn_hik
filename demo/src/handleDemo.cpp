#include <MvCameraControl.h>
#include <iostream>

int main() {
    // 1. 枚举相机
    MV_CC_DEVICE_INFO_LIST deviceList {};
    int ret = MV_CC_EnumDevices(MV_USB_DEVICE, &deviceList);
    if (ret != MV_OK || deviceList.nDeviceNum == 0) {
        std::cerr << "No available camera.\n";
        return 1;
    }

    // 2. 创建相机句柄
    void* handle = nullptr;
    ret = MV_CC_CreateHandle(&handle, deviceList.pDeviceInfo[0]);
    if (ret != MV_OK) {
        std::cerr << "Create handle failed: 0x" << std::hex << ret << '\n';
        return 1;
    }

    // 3. 打开相机
    ret = MV_CC_OpenDevice(handle);
    if (ret != MV_OK) {
        std::cerr << "Open device failed: 0x" << std::hex << ret << '\n';

        MV_CC_DestroyHandle(handle);
        return 1;
    }
    std::cout << "Camera opened successfully.\n";

    // 4. 关闭触发模式(检测到 xxx 才采集)
    ret = MV_CC_SetEnumValue(handle, "TriggerMode", 0);
    if (ret != MV_OK) {
        std::cerr << "Set trigger mode failed: 0x" << std::hex << ret << '\n';

        MV_CC_CloseDevice(handle);
        MV_CC_DestroyHandle(handle);
        return 1;
    }

    std::cout << "Trigger mode disabled.\n";

    // 5. 关闭相机
    MV_CC_CloseDevice(handle);

    // 6. 销毁句柄
    MV_CC_DestroyHandle(handle);
    handle = nullptr;

    std::cout << "Camera released.\n";

    return 0;
}