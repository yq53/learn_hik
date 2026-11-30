#include "CudaStream.hpp"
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
        // CPU 准备数据
        std::vector<float> hostInput { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f };
        std::vector<float> hostOutput(hostInput.size());
        const std::size_t bytes = hostInput.size() * sizeof(float);

        // 分配 GPU 显存
        // 注意：先声明显存，再声明 Stream
        DeviceBuffer deviceBuffer(bytes);

        // 创建 CUDA Stream
        CudaStream stream;
        std::cout << "CUDA Stream created.\n";

        // CPU -> GPU：提交数据传输任务
        checkCuda(
            cudaMemcpyAsync(
                deviceBuffer.data(),
                hostInput.data(),
                bytes,
                cudaMemcpyHostToDevice,
                stream.get()
            ),
            "Host to Device"
        );
        std::cout << "H2D transfer submitted.\n";

        // GPU -> CPU：提交数据传输任务
        checkCuda(
            cudaMemcpyAsync(
                hostOutput.data(),
                deviceBuffer.data(),
                bytes,
                cudaMemcpyDeviceToHost,
                stream.get()
            ),
            "Device to Host"
        );
        std::cout << "D2H transfer submitted.\n";

        // 等待 Stream 中的任务全部完成
        stream.synchronize();
        std::cout << "Stream synchronized.\n";

        // 检查结果
        std::cout << "\nResults:\n";
        for (float value: hostOutput)
            std::cout << value << ' ';

        std::cout << "\n\nTest completed.\n";

    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }

    return 0;
}
