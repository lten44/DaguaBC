# 模型来源与使用范围

DaguaBC 的桌面检测模型来自 Jafir 和 BHE 贡献者维护的 Basketball Highlight Editor。原始文件位于上游基线提交的 `models/bball_model.pt`。下列校验值用于与该版本对照。[上游权重文件](https://github.com/fly7632785/basketball-highlight-editor/blob/0472b95072c7cdd4fe3864b1a1288e27ab5ee379/models/bball_model.pt)

| 文件 | SHA-256 |
| --- | --- |
| `bball_model.pt` | `40f3e596652a427ba290b3f72384e49aed12caf1a8ae41beaef4a8fffcf09fa3` |

2026 年 11 月 23 日，上游维护者 @fly7632785 对公开 Fork 和 Windows 包的模型再分发询问作出肯定答复，并说明 `bball_model` 是开源模型。该询问也提到了 ONNX 派生权重和训练数据，回复未单独列出 ONNX 条款、训练集来源或训练数据许可。已检查的原始权重元数据标注 `AGPL-3.0 (https://ultralytics.com/license)`。应用源码、模型和依赖分别适用各自的许可。[作者回复](https://github.com/fly7632785/basketball-highlight-editor/issues/21#issuecomment-7090238591) · [Ultralytics 许可](https://www.ultralytics.com/license)

1.0.0 的安装包和源码均不附带模型权重、录像或人工标注。首次使用可选择联网获取篮球模型或导入已有模型。[模型设置](RC1_LOCAL_MODELS.md) · [源码构建](RC1_BUILD.md)

## 竖屏人物检测

「竖屏 9:16（人物居中）」使用 Megvii YOLOX-Nano 的官方 ONNX 模型检测人框。旧版按需下载。早期 1.0 RC1 内测包曾随附该文件。从候选 56 起，安装包不含篮球与人物权重，用户自行选择有权使用的文件。参阅 [模型设置](RC1_LOCAL_MODELS.md)。上游仓库采用 [Apache-2.0](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE)，公开分发前仍需确认预编译权重适用范围并随包提供相关许可及声明。DaguaBC 校验文件长度 3,659,407 字节及 SHA-256 后，将其放到本地模型缓存，后续离线使用。[YOLOX 官方模型说明](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/demo/ONNXRuntime/README.md) · [原始发布页](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0)

| 文件 | SHA-256 |
| --- | --- |
| `yolox_nano.onnx` | `c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d` |
