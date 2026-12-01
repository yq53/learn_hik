# Hikrobot Camera & YOLO11 TensorRT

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
learn_hik/
│
├── config/                      # 程序配置文件
│   └── config.yaml              # 模型、相机、推理及显示参数
│
├── demo/                        # 海康相机 SDK 基础学习与测试
│   ├── src/                     # 各种相机 API 测试程序
│   └── CMakeLists.txt
│
├── hik_camera/                  # 海康相机驱动封装
│   ├── include/
│   │   └── Camera.hpp           # Camera 类，封装相机操作与图像采集
│   └── CMakeLists.txt
│
├── logs/                        # 构建日志
│
├── models/                      # 模型文件
│   ├── pt/                      # PyTorch 权重
│   ├── onnx/                    # ONNX 模型
│   └── engine/                  # TensorRT Engine
│
├── results/                     # 程序输出结果
│   ├── imgs/                    # 检测结果图片
│   └── videos/                  # 检测结果视频
│
├── samples/                     # 测试输入素材
│   └── test/
│       └── imgs/
│
├── scripts/                     # Python 模型转换脚本
│   ├── check_export_env.py      # 检查模型导出环境
│   ├── export_onnx.py           # PT 转 ONNX
│   └── build_engine.py          # ONNX 转 TensorRT Engine
│
├── tensorrt/                    # TensorRT 推理模块
│   ├── include/
│   │   ├── AppConfig.hpp        # YAML 配置管理
│   │   ├── CocoLabels.hpp       # COCO 类别名称映射
│   │   ├── CudaStream.hpp       # CUDA Stream 封装
│   │   ├── DeviceBuffer.hpp     # GPU 显存管理
│   │   ├── TensorRTModel.hpp    # TensorRT 模型管理
│   │   ├── ImagePreprocessor.hpp # 图像预处理
│   │   ├── YoloPostprocessor.hpp # YOLO 后处理
│   │   └── YOLO.hpp             # YOLO 统一推理接口
│   │
│   ├── demo/                    # 模块测试及演示程序
│   │   ├── test_*.cpp           # 各模块独立测试
│   │   ├── inspect_engine.cpp   # 检查 Engine 信息
│   │   └── live_yolo_demo.cpp   # 相机实时 YOLO 检测
│   │
│   └── CMakeLists.txt           # 推理模块构建配置
│
├── .gitignore
└── README.md
```

### 模块关系

- `demo/`：学习和测试海康相机 SDK。
- `hik_camera/`：封装相机驱动，提供统一的图像采集接口。
- `tensorrt/`：封装 CUDA、TensorRT 和 YOLO 推理流程。
- `config/`：集中管理程序运行参数。
- `scripts/`：负责模型格式转换和环境检查。
- `models/`：存放模型文件。
- `samples/`：存放测试输入。
- `results/`：存放程序输出。
- `logs/`：存放构建及运行日志。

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

### 3.7 AppConfig.hpp

位置：

`tensorrt/include/AppConfig.hpp`

作用：统一管理程序配置，负责 YAML 文件读取、参数解析和合法性检查。

使用 `yaml-cpp` 解析配置文件，并将不同类型的参数组织成独立的配置结构体。

主要包含：

| 配置结构 | 作用 |
|---|---|
| `CameraConfig` | 相机触发模式、采集策略、曝光时间和增益 |
| `InferenceConfig` | Engine 路径、置信度阈值、NMS 阈值和最大检测数量 |
| `DisplayConfig` | 窗口名称、类别文字显示、FPS 显示和窗口事件处理延迟 |
| `AppConfig` | 统一管理上述配置 |

主要职责：

- 加载 YAML 配置文件。
- 将配置项转换为对应的 C++ 类型。
- 为未提供的配置项提供默认值。
- 检查模型文件是否存在。
- 检查数值参数是否合法。
- 统一处理相对路径。

其中，所有相对路径均以项目根目录为基准，而不是以终端当前工作目录为基准。

通过这种方式，可以将常用参数集中在 YAML 文件中管理，避免为了修改模型路径、推理阈值或相机参数而重新修改和编译 C++ 程序。

### 3.8 CocoLabels.hpp

位置：

`tensorrt/include/CocoLabels.hpp`

作用：COCO 数据集类别 ID 与类别名称之间的映射。

YOLO 模型输出的 `classId` 是整数编号，例如：

- 0：person
- 2：car
- 15：cat
- 16：dog

通过 `getCocoClassName()` 可以将类别 ID 转换为对应的类别名称。

主要用于检测结果的可视化，方便观察模型实际识别到了什么目标。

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

### 4.2 相机实时检测

实时检测程序：

`tensorrt/demo/live_yolo_demo.cpp`

在单张图片推理链路的基础上，进一步接入 Hikrobot 工业相机，实现连续图像采集、实时推理和结果显示。

程序采用两个独立工作线程加主线程的结构：

```mermaid
flowchart TD
    A["Hikrobot Camera"]
    B["采集线程 captureWorker"]
    C["最新帧缓冲区"]
    D["推理线程 inferenceWorker"]
    E["YOLO::detect"]
    F["最新检测结果缓冲区"]
    G["主线程"]
    H["OpenCV 绘制与显示"]

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
```

#### 线程职责

| 线程 | 主要工作 |
|---|---|
| 采集线程 | 调用 `Camera::read()` 获取相机图像，更新最新帧 |
| 推理线程 | 等待新图像，调用 `YOLO::detect()` 执行推理 |
| 主线程 | 获取最新检测结果、绘制检测框、显示画面和处理退出事件 |

#### 线程间数据传递

程序使用共享状态结构 `SharedState` 管理线程间的数据传递。

主要包含：

- `frameMutex`：保护最新图像缓冲区。
- `frameCv`：通知推理线程有新图像到达。
- `resultMutex`：保护最新检测结果。
- `hasFrame`：标记是否存在尚未处理的图像。
- `hasResult`：标记是否存在尚未显示的检测结果。
- `workerFailed`：通知其他线程发生运行错误。
- `inferenceFinished`：标记推理线程已经结束。

图像和检测结果通过 `std::move()` 在缓冲区之间移交，减少不必要的数据复制。

#### 最新帧覆盖策略

这里没有使用传统的 FIFO 队列，而是采用单帧缓冲区。

具体逻辑：

1. 采集线程获取新图像。
2. 如果推理线程尚未取走上一帧，则直接覆盖旧帧。
3. 推理线程取走当前最新帧并执行推理。
4. 如果主线程尚未取走上一份检测结果，则新结果覆盖旧结果。

这样可以避免推理速度低于采集速度时，图像队列不断积压。

程序优先保证图像的实时性，而不是保证每一帧都参与推理。

#### 性能统计

目前实现了以下统计：

| 指标 | 含义 |
|---|---|
| Capture FPS | 相机图像采集帧率 |
| Inference FPS | 模型推理帧率 |
| Inference Time | 单帧推理耗时 |
| Captured Frames | 累计采集帧数 |
| Processed Frames | 累计完成推理的帧数 |
| Overwritten Pending Frames | 被新图像覆盖的待处理帧数 |
| Overwritten Display Results | 被新结果覆盖的待显示结果数 |

实时画面可以显示采集 FPS、推理 FPS 和推理耗时。

程序退出时会输出累计性能统计信息。

#### 线程退出与资源管理

工作线程使用 C++20 `std::jthread`。

退出时：

1. 调用 `request_stop()` 请求工作线程停止。
2. 通知条件变量，唤醒可能正在等待图像的推理线程。
3. 等待采集线程退出。
4. 停止相机采集。
5. 等待推理线程退出。
6. 释放 OpenCV 窗口及相关资源。

程序可以通过窗口中的 `Q`、`q` 或 `Esc` 按键退出。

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

项目中的 Demo 主要用于独立验证不同模块的功能。

### 6.1 相机基础 Demo

位置：

`demo/src/`

主要用于学习和测试海康 MVS SDK 的基础 API。

| 程序 | 作用 |
|---|---|
| `enumDeviceDemo.cpp` | 枚举相机设备 |
| `handleDemo.cpp` | 相机句柄管理 |
| `driverDemo.cpp` | 驱动相关测试 |
| `grabImgDemo.cpp` | 图像采集测试 |
| `opencvDemo.cpp` | 相机图像与 OpenCV 转换 |
| `classDemo.cpp` | 相机类封装测试 |
| `cameraStreamDemo.cpp` | 相机连续取流测试 |

### 6.2 TensorRT 测试程序

位置：

`tensorrt/demo/`

| 程序 | 测试内容 |
|---|---|
| `inspect_engine.cpp` | 检查 Engine 及输入输出 Tensor 信息 |
| `test_device_buffer.cpp` | 测试 GPU 显存分配与释放 |
| `test_cuda_stream.cpp` | 测试 CUDA Stream 与数据传输 |
| `test_trt_model.cpp` | 测试 TensorRT 模型初始化和 Tensor 绑定 |
| `test_inference.cpp` | 测试基本推理链路 |
| `test_preprocess.cpp` | 测试基础图像预处理 |
| `test_image_preprocessor.cpp` | 测试图像预处理封装 |
| `test_image_inference.cpp` | 测试真实图片输入与推理 |
| `test_image_postpreprocessor.cpp` | 测试图片推理及后处理 |
| `test_yolo.cpp` | 测试统一 YOLO 推理接口 |
| `live_yolo_demo.cpp` | 相机实时采集、YOLO 推理和结果显示 |

这些测试程序按照开发过程逐步建立，方便独立定位不同模块的问题。

---

## 7. 实时检测配置

实时检测程序通过项目根目录下的 `config/config.yaml` 管理运行参数。

### 7.1 配置项说明

| 配置项 | 含义 | 说明 |
|---|---|---|
| `model.engine_path` | 模型路径 | TensorRT Engine 文件位置 |
| `confidence_threshold` | 置信度阈值 | 范围 0～1 |
| `nms_threshold` | NMS 阈值 | 范围 0～1 |
| `max_detections` | 最大检测数量 | 必须大于 0 |
| `camera.trigger_mode` | 触发模式 | `false` 为连续采集模式 |
| `camera.latest_frame` | 最新帧策略 | 是否设置 MVS 最新图像采集策略 |
| `camera.exposure_us` | 曝光时间 | 单位为微秒 |
| `camera.gain` | 相机增益 | `null` 表示不修改 |
| `display.window_name` | 窗口名称 | OpenCV 显示窗口名称 |
| `display.show_labels` | 类别文字显示 | 控制类别名称和置信度文字 |
| `display.show_fps` | 性能信息显示 | 控制 FPS 和推理耗时显示 |
| `display.wait_key_delay_ms` | 窗口事件处理延迟 | 对应 `cv::waitKey()` 参数 |

### 7.2 补充说明

- `exposure_us` 和 `gain` 为 `null` 时，不主动修改相机当前参数。
- `latest_frame: true` 时，程序调用 `setLatestFrame()`，设置 MVS 的 `MV_GrabStrategy_LatestImagesOnly` 策略。
- `latest_frame: false` 时，程序不主动修改 SDK 当前采集策略。
- MVS 采集策略与程序内部的单帧缓冲区覆盖策略属于两个不同层次。
- `show_labels` 只控制类别名称和置信度文字，不影响检测框绘制。
- `show_fps` 控制实时性能信息显示。
- 所有相对路径均以项目根目录为基准，而不是终端当前工作目录。

修改 YAML 后重新启动程序即可应用配置，不需要重新编译 C++ 程序。

---

## 8. 编译与运行

当前 TensorRT 子项目使用 CMake + Ninja 构建。

### 8.1 环境依赖

| 组件 | 当前开发环境 |
|---|---|
| OS | Ubuntu 22.04 |
| C++ | C++20 |
| Compiler | GCC 11.4 |
| CMake | 3.27+ |
| Generator | Ninja |
| OpenCV | 4.5.4 |
| Hikrobot MVS | 5.1.1 |
| CUDA Toolkit | 13.4 |
| TensorRT | 11.5 |
| yaml-cpp | 需要安装开发库 |

Python 模型转换环境：

| 组件 | 当前版本 |
|---|---|
| Python | 3.11.17 |
| PyTorch | 2.14.1+cu132 |
| Ultralytics | 8.4.220 |
| ONNX | 1.17.0 |
| ONNX Runtime | 1.31.0 |

Python 环境使用 Conda 环境 `hik-yolo`。

### 8.2 CMake 配置

在项目根目录执行：

```bash
cmake -S tensorrt -B tensorrt/build -G Ninja
```

CMake 会自动查找以下依赖：

- TensorRT
- CUDA Toolkit
- OpenCV
- Threads
- yaml-cpp

同时会通过 `add_subdirectory()` 引入 `hik_camera` 相机驱动模块。

注意：当前 MVS SDK 默认安装在 `/opt/MVS`，如果安装位置不同，需要修改 `hik_camera/CMakeLists.txt` 中的相关路径。

### 8.3 编译单张图片测试程序

```bash
cmake --build tensorrt/build --target test_yolo -j"$(nproc)"
```

运行：

```bash
./tensorrt/build/test_yolo
```

### 8.4 编译实时检测程序

```bash
cmake --build tensorrt/build --target live_yolo_demo -j"$(nproc)"
```

### 8.5 运行实时检测程序

运行前确认：

1. Hikrobot 工业相机已经连接。
2. MVS SDK 能够正常识别相机。
3. `config/config.yaml` 中的 Engine 路径正确。
4. 对应 TensorRT Engine 已经生成。
5. 当前用户具有相机设备访问权限。

在项目根目录执行：

```bash
./tensorrt/build/live_yolo_demo
```

也可以指定配置文件：

```bash
./tensorrt/build/live_yolo_demo config/config.yaml
```

程序默认读取：

`config/config.yaml`

启动后会枚举 USB 相机，并使用枚举结果中的第一个设备。

实时窗口显示检测框、类别信息和性能数据。

按 `Q`、`q` 或 `Esc` 可以退出程序。

注意：建议始终从项目根目录启动程序，因为配置文件和其他资源路径均以项目根目录为基准。

---

## 9. 当前开发环境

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

## 10. 当前学习进度

### 已完成

#### 相机采集

- [x] 海康 MVS SDK 安装与设备枚举
- [x] 相机句柄生命周期管理
- [x] Camera RAII 封装
- [x] 相机图像获取与 OpenCV 转换
- [x] 相机连续取流测试

#### TensorRT 推理

- [x] YOLO11m PT 权重准备
- [x] PT → ONNX
- [x] ONNX 模型验证
- [x] ONNX → TensorRT Engine
- [x] Engine 加载与检查
- [x] DeviceBuffer RAII 封装
- [x] CudaStream RAII 封装
- [x] TensorRTModel 封装
- [x] 图像预处理封装
- [x] YOLO 后处理封装
- [x] YOLO 统一推理接口
- [x] 单张图片完整推理测试

#### 实时检测

- [x] 相机实时检测程序
- [x] 相机采集、模型推理和图像显示分离
- [x] 多线程数据传递与同步
- [x] 最新帧与最新结果缓冲区
- [x] C++20 std::jthread
- [x] 线程停止请求与资源清理
- [x] Capture FPS 和 Inference FPS 统计
- [x] 推理耗时统计
- [x] COCO 类别名称映射
- [x] 实时检测结果可视化

#### 配置管理

- [x] yaml-cpp 集成
- [x] YAML 配置文件
- [x] AppConfig 配置封装
- [x] 配置参数合法性检查
- [x] 项目根目录相对路径管理

### 后续规划

#### 推理优化

- [ ] TensorRT FP16 推理
- [ ] 进一步优化图像预处理与后处理
- [ ] 实时推理性能测试与瓶颈分析
- [ ] 性能数据 CSV 导出与 Python 分析

#### 模型应用

- [ ] RM 开源模型加载与测试
- [ ] 根据实际需求选择或训练专用模型

#### 视觉算法

- [ ] 相机内参标定
- [ ] 相机外参标定
- [ ] PnP 位姿解算
- [ ] EKF 状态估计
- [ ] 目标跟踪与运动预测

#### 工程应用

- [ ] 面向实际部署设备的性能优化
- [ ] 飞镖系统视觉与目标预测