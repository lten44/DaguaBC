# DaguaBC 1.0 本地模型设置

首次选录像时点击「下载篮球模型」，程序从 GitHub 读取官方 0.3.1 发布包开头约 147 MiB，核对数据和模型的 SHA-256 后只保存篮球模型。无需安装旧版。也可点击「选择本地模型」。已有 Windows 旧版的用户可在原安装目录的 `runtime/models` 下找到 `bball_model.onnx`。在首页「管理识别模型」也可以随时重新选择。文件通过校验后保存在当前用户的 `%LOCALAPPDATA%\DaguaBC\models`，保留原文件。

|用途|文件|大小（字节）|
|---|---|---:|
|自动找进球、复核、按 1–9 和 Q–P 分组|bball_model.onnx|12,093,036|
|可选的人物辅助|yolox_nano.onnx|3,659,407|
|可选的旧工程跟踪|bball_model.pt|6,251,993|

只导入有权使用的模型。选择本地文件不会上传视频。可选模型通过网页下载后需再选择对应文件。[项目发布页](https://github.com/lten44/DaguaBC/releases) 的 [Windows 0.3.1](https://github.com/lten44/DaguaBC/releases/tag/v0.3.1) 提供 Windows-x64-Setup.exe。已安装该版可直接使用其 runtime/models/bball_model.onnx。自动下载失败时可手动下载上述 Windows x64 安装包，在「选择本地模型」中直接选中 EXE，无需运行。源码压缩包只有 PT。篮球 ONNX 的 SHA-256 为 EC5C9F7DA3812726D1D8C60700D31B86FB2D66CF96BA9F60D84EC99E9CA89333。没有对应文件时可先取消并查看已有工程，自动分析需完成配置。PT 和 ONNX 不能改名互换。校验失败请检查下载完整性与版本，不会用失败文件替换旧缓存。

[人物模型上游发布页](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0) 中选择 yolox_nano.onnx。[篮球 PT 上游文件](https://github.com/fly7632785/basketball-highlight-editor/blob/0472b95072c7cdd4fe3864b1a1288e27ab5ee379/models/bball_model.pt) 供需要旧工程跟踪功能的用户核对。

分组时先给每位球员填一次名字并确认。看清画面上姓名旁的按键，退出文字输入后按对应键，保留该球并前进。0 清除当前姓名，保留原来的进球判断。核对「个人集锦」中的每位球员和球数，再导出。
