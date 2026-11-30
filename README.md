# Hikvision Camera & YOLO11 TensorRT

一个基于 **Hikrobot 工业相机 + OpenCV + YOLO11 + TensorRT + CUDA** 的 C++ 视觉项目。

由 GPT 辅助完成。

项目主要用于学习和搭建 RoboMaster 视觉系统的基础技术链路，逐步实现：

- 工业相机图像采集
- OpenCV 图像处理
- YOLO 目标检测
- TensorRT 模型推理加速
- 相机标定与 PnP 位姿解算
- EKF 目标跟踪与运动预测

---

## 1. 项目结构

```text
hik/
│
├── demo/                       # 海康相机基础 API 学习与测试
│   ├── include/
│   ├── src/
│   └── CMakeLists.txt
│
├── hik_camera/                 # 海康工业相机驱动封装
│   ├── include/
│   │   └── Camera.hpp
│   └── CMakeLists.txt
│
├── tensorrt/                   # TensorRT 推理模块
│   ├── include/
│   │   ├── DeviceBuffer.hpp
│   │   ├── CudaStream.hpp
│   │   ├── TensorRTModel.hpp
│   │   ├── ImagePreprocessor.hpp
│   │   ├── YoloPostprocessor.hpp
│   │   └── YOLO.hpp
│   │
│   ├── demo/                   # 各模块的独立测试程序
│   ├── inference/               # 推理模块预留目录
│   ├── models/                  # TensorRT 子模块预留目录
│   ├── build/                   # CMake 构建产物（不上传）
│   └── CMakeLists.txt
│
├── models/                     # 模型文件统一存放位置
│   ├── pt/                     # PyTorch 模型权重
│   │   └── yolo11m.pt
│   ├── onnx/                   # ONNX 模型（可重新导出）
│   └── engine/                 # TensorRT Engine（可重新构建）
│
├── scripts/                    # Python 模型转换及环境检查脚本
│   ├── check_export_env.py
│   ├── export_onnx.py
│   └── build_engine.py
│
├── samples/                    # 测试输入素材
│   └── test/
│       ├── imgs/
│       └── videos/
│
├── results/                    # 程序输出结果
│   ├── imgs/
│   └── videos/
│
├── logs/                       # 构建及运行日志
│
├── .gitignore
└── README.md
```

注意：`demo/` 和 `hik_camera/` 是相机相关的独立模块；`tensorrt/` 是神经网络推理相关的独立模块。目前各模块分别使用自己的 CMakeLists.txt。

---

## 2. 相机驱动模块：hik_camera

### Camera.hpp

位置：

`hik_camera/include/Camera.hpp`

作用：对海康 MVS SDK 进行 RAII 封装，提供统一的相机操作接口。

主要负责：

- 创建相机句柄
- 打开与关闭设备
- 开始与停止图像采集
- 设置相机参数
- 获取图像数据
- 转换为 OpenCV `cv::Mat`

核心 API：

| 接口 | 作用 |
|---|---|
| `Camera(device)` | 创建句柄并打开设备 |
| `startGrabbing()` | 开始采集 |
| `stopGrabbing()` | 停止采集 |
| `isGrabbing()` | 查询采集状态 |
| `setTriggerMode()` | 设置触发模式 |
| `setLatestFrame()` | 设置最新帧采集策略 |
| `setExposure()` | 设置曝光时间 |
| `setGain()` | 设置增益 |
| `read()` | 获取并转换图像 |
| `~Camera()` | 自动释放相机资源 |

内部还封装了 `FrameBuffer`，负责管理 SDK 图像缓冲区，确保获取的图像缓冲区能够在使用结束后归还。

当前图像转换暂时针对 BayerRG8 格式实现。

---

## 3. TensorRT 推理模块：tensorrt

这是项目中负责神经网络推理的核心模块。

整体采用模块化设计，将 CUDA 资源管理、TensorRT 模型管理、图像预处理、模型推理和后处理分开。

### 3.1 DeviceBuffer.hpp

作用：GPU 显存缓冲区的 RAII 封装。

主要职责：

- CUDA 显存分配
- GPU 地址管理
- 显存释放
- 避免资源泄漏

它解决的是 GPU 内存资源的生命周期问题。

### 3.2 CudaStream.hpp

作用：CUDA Stream 的 RAII 封装。

主要职责：

- 创建 CUDA Stream
- 获取 Stream 句柄
- 同步 GPU 任务
- 销毁 Stream

CUDA Stream 可以理解为 GPU 任务的有序执行队列。

例如：

```text
Host -> Device
     -> TensorRT Inference
     -> Device -> Host
```

这些任务可以提交到同一个 Stream 中，保证执行顺序。

### 3.3 TensorRTModel.hpp

作用：TensorRT 模型运行时管理。

主要职责：

- 创建 TensorRT Runtime
- 加载 Engine
- 创建 Execution Context
- 查询模型输入输出 Tensor 信息
- 分配 GPU I/O Buffer
- 绑定 Tensor 地址
- 提供模型推理所需的接口

核心对象之间的关系：

```text
IRuntime
   │
   ▼
ICudaEngine
   │
   ▼
IExecutionContext
   │
   ▼
GPU Input / Output Buffer
```

其中：

- Runtime 负责反序列化 Engine。
- Engine 保存模型及其推理计划。
- Execution Context 负责实际执行推理。
- GPU Buffer 用于存放模型输入输出数据。

### 3.4 ImagePreprocessor.hpp

作用：YOLO 图像预处理。

当前处理流程：

```text
OpenCV cv::Mat
      │
      ▼
   Letterbox
      │
      ▼
   Resize + Padding
      │
      ▼
   BGR -> RGB
      │
      ▼
   HWC -> CHW
      │
      ▼
   Normalize
      │
      ▼
std::vector<float>
```

最终得到符合 YOLO 输入要求的 Tensor：

```text
[1, 3, 640, 640]
```

同时保存 Letterbox 的缩放比例和 Padding 信息，供后处理恢复原图坐标。

### 3.5 YoloPostprocessor.hpp

作用：YOLO 模型输出解码及后处理。

当前主要负责：

1. 解析模型输出。
2. 提取边界框坐标。
3. 根据类别置信度进行筛选。
4. 执行 NMS（非极大值抑制）。
5. 根据 Letterbox 信息恢复原图坐标。
6. 输出最终检测结果。

主要输出结构：

```cpp
struct Detection {
    int classId;
    float confidence;

    float x1;
    float y1;
    float x2;
    float y2;
};
```

最终返回：

```cpp
std::vector<Detection>
```

### 3.6 YOLO.hpp

作用：统一推理接口，也是上层程序与 TensorRT 模块之间的接口。

它组合前面几个模块，负责协调完整推理流程。

内部逻辑：

```text
YOLO
 │
 ├── ImagePreprocessor
 │
 ├── TensorRTModel
 │
 ├── CudaStream
 │
 └── YoloPostprocessor
```

外部只需要调用：

```cpp
hik::YOLO model("models/engine/yolo11m.engine");

auto detections = model.detect(image);
```

不需要关心显存分配、Tensor 绑定、CUDA Stream 或 NMS 的内部实现。

**设计原则：** 上层调用简单，底层模块职责独立。

---

## 4. 整体推理流程

目前已经打通的单张图片推理链路：

```mermaid
flowchart TD
    A["输入图片 cv::Mat"] --> B["ImagePreprocessor"]
    B --> C["Letterbox / NCHW / Normalize"]
    C --> D["Host Input Buffer"]
    D --> E["CUDA H2D"]
    E --> F["TensorRT Inference"]
    F --> G["CUDA D2H"]
    G --> H["Host Output Buffer"]
    H --> I["YoloPostprocessor"]
    I --> J["Decode / Confidence / NMS"]
    J --> K["恢复原图坐标"]
    K --> L["Detection Results"]
    L --> M["OpenCV 绘制与显示"]
```

CPU 与 GPU 的任务分工：

| 环节 | 主要执行设备 |
|---|---|
| 相机图像采集 | CPU / 相机硬件 |
| OpenCV 图像处理 | CPU |
| Letterbox | CPU |
| NCHW 转换 | CPU |
| Normalize | CPU |
| Host → Device | CUDA |
| TensorRT 推理 | GPU |
| Device → Host | CUDA |
| YOLO Decode | CPU |
| Confidence Filtering | CPU |
| NMS | CPU |
| 坐标恢复 | CPU |
| 绘制及显示 | CPU |

后续可以根据性能需求，将部分预处理和后处理迁移到 GPU。

---

## 5. 模型及格式转换

当前使用的模型：

**YOLO11m COCO 预训练权重**

```text
models/
├── pt/
│   └── yolo11m.pt
├── onnx/
│   └── yolo11m.onnx
└── engine/
    └── yolo11m.engine
```

模型转换流程：

```text
yolo11m.pt
    │
    ▼
PyTorch / Ultralytics
    │
    ▼
yolo11m.onnx
    │
    ▼
TensorRT Builder / trtexec
    │
    ▼
yolo11m.engine
    │
    ▼
TensorRT Runtime
```

Python 脚本：

| 文件 | 作用 |
|---|---|
| `check_export_env.py` | 检查 Python、PyTorch、Ultralytics、ONNX、CUDA 等环境 |
| `export_onnx.py` | 将 PT 模型导出为 ONNX，并进行基本验证 |
| `build_engine.py` | 使用 TensorRT 构建 Engine |

注意：

- PT 是原始模型权重。
- ONNX 是模型交换格式。
- Engine 是 TensorRT 序列化后的推理计划。
- Engine 与 TensorRT 版本、GPU 等环境有关，不应直接假定可以跨设备复用。

目前 `.gitignore` 忽略 ONNX 和 Engine，但保留 PT 权重。

### 当前模型信息

| 项目 | 参数 |
|---|---|
| 模型 | YOLO11m |
| 输入尺寸 | 640 × 640 |
| Batch Size | 1 |
| 输入格式 | NCHW |
| 输入数据类型 | FP32 |
| 输出形状 | `[1, 84, 8400]` |
| 类别数量 | 80（COCO） |

当前模型仅用于验证推理链路，不具备针对 RM 装甲板或弹丸的专用识别能力。

---

## 6. Demo 与测试程序

`tensorrt/demo/` 中的程序主要用于独立验证各个模块。

| 程序 | 测试内容 |
|---|---|
| `inspect_engine.cpp` | 检查 Engine、输入输出 Tensor 信息 |
| `test_device_buffer.cpp` | 测试 GPU 显存分配与释放 |
| `test_cuda_stream.cpp` | 测试 CUDA Stream 与数据传输 |
| `test_trt_model.cpp` | 测试 TensorRT 模型初始化和 Tensor 绑定 |
| `test_inference.cpp` | 测试基本推理链路 |
| `test_preprocess.cpp` | 测试图像预处理 |
| `test_image_inference.cpp` | 测试真实图片输入与推理 |
| `test_image_postpreprocessor.cpp` | 测试完整的图片推理及后处理 |
| `test_yolo.cpp` | 测试统一 YOLO 接口 |

`demo/` 则主要保留早期海康相机 SDK 的学习程序。

---

## 7. 编译与运行

当前 TensorRT 子项目独立使用 CMake + Ninja。

在项目根目录执行：

```bash
# 配置项目
cmake -S tensorrt -B tensorrt/build -G Ninja

# 编译统一 YOLO 测试程序
cmake --build tensorrt/build --target test_yolo -j$(nproc)

# 运行
./tensorrt/build/test_yolo
```

注意：部分程序使用相对于项目根目录的模型、图片和结果路径，因此建议从项目根目录运行。

---

## 8. 当前开发环境

以下是当前开发机器上的环境记录，并非所有版本都是项目的严格最低要求。

| 组件 | 当前版本 |
|---|---|
| OS | Ubuntu 22.04 |
| C++ | C++20 |
| Compiler | GCC 11.4 |
| CMake | 3.27+ |
| Generator | Ninja |
| OpenCV | 4.5.4 |
| Hikrobot MVS | 5.1.1 |
| CUDA Toolkit | 13.4 |
| TensorRT | 11.5.0.63 |
| Python | 3.11.17 |
| PyTorch | 2.14.1+cu132 |
| Ultralytics | 8.4.220 |
| ONNX | 1.17.0 |
| ONNX Runtime | 1.31.0 |

Python 模型转换环境使用 Conda 环境 `hik-yolo`。

---

## 9. 当前学习进度

### 已完成

- [x] 海康相机 SDK 安装与设备枚举
- [x] 相机句柄生命周期管理
- [x] Camera RAII 封装
- [x] 相机图像获取与 OpenCV 转换
- [x] YOLO11m PT 权重准备
- [x] PT → ONNX
- [x] ONNX 验证
- [x] ONNX → TensorRT Engine
- [x] Engine 加载与检查
- [x] DeviceBuffer RAII 封装
- [x] CudaStream RAII 封装
- [x] TensorRTModel 封装
- [x] 图像预处理封装
- [x] YOLO 后处理封装
- [x] YOLO 统一推理接口
- [x] 单张图片完整推理测试

### 后续规划

- [ ] Camera + YOLO 实时检测
- [ ] 实时 FPS 统计与性能分析
- [ ] TensorRT FP16 推理
- [ ] RM开源模型加载与测试
- [ ] 传统 OpenCV 视觉算法实践
- [ ] 相机内外参标定
- [ ] PnP 位姿解算
- [ ] EKF 状态估计
- [ ] 目标跟踪与运动预测
- [ ] 飞镖系统