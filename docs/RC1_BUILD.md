# Windows 1.0.0 从源码构建

源码包包含桌面和本机引擎源码，不含预编译应用、权重或录像。解压到本地短路径，保留 .tooling 子目录。源码中的第三方代码遵循对应署名和许可。

## 工具与独立运行依赖

- Windows x64，PowerShell 7，Flutter 3.44.8，Visual Studio 2022 Build Tools 的桌面 C++ 工作负载、Windows 10/11 SDK，Inno Setup 6.7（含 ChineseSimplified.isl）。
- 构建参数 VC 为干净的 Windows 第三方组件目录。复建用 [v0.3.1 发布页](https://github.com/lten44/DaguaBC/releases/tag/v0.3.1) 的 Windows x64 包所含运行依赖。安装包 SHA-256 为 7BCC096601ED366337CEA50D1914A488381468A5A2A9E25ECAFEB8D7F0FDAE80。开发者可在隔离的 Windows 中准备原版文件，保持目录结构。仅需该目录的微软 *140*.dll、libmpv-2.dll、docs/libmpv-BUILDINFO.txt、docs/libmpv-licenses、docs/ffmpeg-licenses、runtime/python 和 runtime/bin 下的 ffmpeg.exe、ffprobe.exe。勿指向含有个人文件或额外插件的环境。脚本校验关键二进制和运行库签名。运行依赖清单见 runtime-distributions.txt。第三方源码和构建说明见同页 Third-Party-Sources.zip。此步骤只针对打包开发者，最终用户无需安装旧版。
- 编译时允许 Flutter 获取锁定的依赖。离线构建先准备 Flutter 缓存、PUB_CACHE，以及在 apps/desktop/build/windows/x64 中放入 media_kit_libs_windows_video 1.0.11 对应的 ANGLE.7z 和 mpv-dev-x86_64-20230924-git-652a1dd.7z，再加 -Offline 参数。打包时用上述校验的 libmpv 替换插件默认版本。

## 编译

在源码包根目录执行以下 PowerShell 命令。用自己的路径替换示例。

    ./scripts/build_rc1.ps1 -VC 'C:\Dependencies\DaguaBC' -Flutter 'C:\flutter\bin\flutter.bat' -Output 'C:\Build\DaguaBC'

脚本从 lib/auto_game.dart 编译应用及内置历史编辑入口，版本 1.0.0+34，打包引擎与第三方组件。使用空输出目录。PE 时间戳和安装器元数据可能不同。首次模型配置与校验见 RC1_LOCAL_MODELS.md。卸载清除为可选操作，只处理当前用户的已知模型副本和运行日志，使用同一缓存的其他版本可能需要重新配置。工程、标注和原片会保留。
