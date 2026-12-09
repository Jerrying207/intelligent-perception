# intelligent-perception

基于目标检测与多模态大模型复核的智能感知系统。

## 项目简介

本项目使用 YOLO 目标检测模型和视觉多模态大模型，
实现图像及视频目标检测、检测结果复核和证据记录。

## 技术栈

- Python 3.12
- PyTorch
- Ultralytics YOLO11n
- OpenCV
- 多模态视觉大模型（开发中）

## 当前进度

- [x] 开发环境搭建
- [x] YOLO11n 模型部署
- [x] 图片目标检测
- [x] 视频目标检测
- [ ] 目标裁剪与 JSON 记录
- [ ] 多模态大模型接入
- [ ] YOLO 与 VLM 协同复核
- [ ] 误检漏检分析
- [ ] 告警与证据管理

## 运行环境

Ubuntu 24.04、Python 3.12。

## 运行方式

```bash
python main.py

```
