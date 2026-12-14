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

### 查看视频任务

先用视频脚本生成报告，再打开 Streamlit，在左侧选择「视频任务」。选择任务后可以
按帧号查看原图、YOLO 检测图和 DeepSeek 复核意见，也可以查看该任务的告警列表。

```bash
python video_pipeline.py "path/to/video.mp4"
python -m streamlit run app.py
```

需要 DeepSeek 复核时，在终端配置 `DEEPSEEK_API_KEY` 后给视频命令加
`--review-limit 2`。生成的每个任务位于 `data/results/video/` 下的独立目录。
从其他电脑取得的报告连同 `frames/` 复制到该目录下的一个任务文件夹即可浏览。
旧报告中的原始复核意见仍可查看，缺少结构化结论的回复会标记为需要人工确认。

### 跨帧轨迹与复核输入对照

视频检测默认在采样帧之间做同类别关联、中心运动预测和全局一对一匹配。
距离或尺寸差异过大的检测会分配新 ID，允许间隔一帧的暂时漏检。
任务报告包含每个检测的 `track_id`、实际采样位置及相关目标级告警；
「目标轨迹」页可以选择轨迹、定位关键帧并查看裁剪证据。轨迹表示图像中的采样位置，
适合固定或平稳相机画面，遮挡、快速运动和相机移动仍可能造成 ID 中断或误关联。

复核默认优先选择低置信度目标，最多附带6张裁剪图，保持原图和全部检测记录。
在相同视频、模型及抽帧参数下分别运行以下命令，可对比两种复核输入。

```bash
python video_pipeline.py "path/to/video.mp4" --review-limit 2 --review-crop-limit 0
python video_pipeline.py "path/to/video.mp4" --review-limit 2 --review-crop-limit 6
```

两次会产生独立报告，记录每帧实际发送的图片顺序、目标编号、复核回复及耗时。
配置小组的 API Key 后，人工核对相同帧的误检、疑似漏检、无法判断及复核耗时，
才能评估联合输入的真实效果；模拟 API 测试用于验证请求格式和证据关联。
