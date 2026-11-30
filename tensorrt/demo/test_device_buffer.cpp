#include "DeviceBuffer.hpp"

#include <iostream>
#include <stdexcept>
#include <vector>

// 检查 CUDA API 是否执行成功
void checkCuda(cudaError_t ret, const char* operation) {
    if (ret != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(ret));
    }
}

int main() {
    try {
        // CPU 端准备数据
        std::vector<float> hostInput { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f }; // 发送数据包
        std::vector<float> hostOutput(hostInput.size()); // 接收返回
        const std::size_t bytes = hostInput.size() * sizeof(float); // 数据包大小

        // 分配 GPU 显存
        DeviceBuffer deviceBuffer(bytes);

        std::cout << "GPU memory allocated.\n";
        std::cout << "Address: " << deviceBuffer.data() << '\n';
        std::cout << "Size: " << deviceBuffer.size() << " bytes\n";

        // CPU -> GPU
        checkCuda(
            cudaMemcpy(deviceBuffer.data(), hostInput.data(), bytes, cudaMemcpyHostToDevice),
            "Host to Device"
        );

        // GPU -> CPU
        checkCuda(
            cudaMemcpy(hostOutput.data(), deviceBuffer.data(), bytes, cudaMemcpyDeviceToHost),
            "Device to Host"
        );

        // 检查结果
        std::cout << "\nResults:\n";

        for (float value: hostOutput)
            std::cout << value << ' ';

        std::cout << "\n\nTest completed.\n";

    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }

    // DeviceBuffer 自动析构，释放 GPU 显存
    return 0;
}
