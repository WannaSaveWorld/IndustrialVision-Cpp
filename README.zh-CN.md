# IndustrialVision Cpp

[English](README.md) | 简体中文

基于YOLO26的工业表面缺陷检测工程，包含C++17双后端推理、CUDA融合预处理、
有界异步流水线、训练集校准INT8及完整精度/性能验证。

这是公开数据上的算法工程项目，未接入真实产线，也不宣称原创检测网络。

## 项目贡献

- 数据校验、内容哈希去重检查、固定划分及可追溯清单。
- C++ ONNX Runtime / TensorRT推理、坐标还原、异常处理及资源管理。
- CUDA融合resize/letterbox、通道转换、归一化和布局变换。
- 独立执行上下文、缓冲区及CUDA Stream组成双槽位流水线；有界队列支持关闭和排空。
- 显式Q/DQ量化、训练集校准、分类别AP及阶段耗时分析。

## 实验边界

数据使用第三方NEU-DET-corrected的1,797张图像，重新按70/15/15划分，
不是原始1,800张版本或其他论文的统一测试协议。全部划分、哈希与参数写入清单。
模型训练验证与导出统一采用无NMS端到端分支，测试集不参与训练、校准或选模。

本机为RTX 5060；原生ORT使用CPU SDK，Python ORT CUDA用作额外参照。
CUDA与OpenCV插值量化可能相差一个灰度级，精度影响需要单独测量。
异步流水线是否加速、INT8精度是否下降均以实测为准。

## 使用

完整环境、CMake参数、训练、导出和原生推理命令见[英文说明](README.md)。
项目目录下的`artifacts`、`data`、`.tools`、`.venv`为本机生成文件，不上传Git。
阅读[中文实测结果](docs/results.zh-CN.md)、[完整结果报告](docs/results.md)及[第三方来源](THIRD_PARTY_NOTICES.md)。
