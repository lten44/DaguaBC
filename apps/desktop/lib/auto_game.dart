import 'dart:io';

import 'package:file_selector_platform_interface/file_selector_platform_interface.dart';
import 'package:flutter/material.dart';
import 'package:media_kit/media_kit.dart';
import 'package:window_manager/window_manager.dart';

import 'core/threaded_file_selector.dart';
import 'core/inherited_workspace.dart';
import 'main.dart' as editor;
import 'features/experimental/auto_game_bridge.dart';
import 'features/experimental/auto_game_studio.dart';

Future<void> main(List<String> arguments) async {
  if (Platform.isWindows && arguments.contains(InheritedWorkspace.argument)) {
    editor.startInheritedEditor();
    return;
  }
  final queue = frameQueueFromEnvironment(
    Platform.environment['DAGUABC_FRAME_QUEUE'],
  );
  WidgetsFlutterBinding.ensureInitialized();
  MediaKit.ensureInitialized();
  if (Platform.isWindows) {
    FileSelectorPlatform.instance = ThreadedFileSelectorWindows();
    await windowManager.ensureInitialized();
    await windowManager.setMinimumSize(const Size(1040, 700));
    await windowManager.setTitle(switch (queue) {
      FrameQueue.shooter => 'DaguaBC · 圈出手球员',
      FrameQueue.challenge => 'DaguaBC · 疑难球复核',
      _ when Platform.environment['DAGUABC_NET_REVIEW'] == '1' =>
        'DaguaBC · 穿网复核',
      _ =>
        Platform.environment['DAGUABC_FIELD_REVIEW'] == '1'
            ? 'DaguaBC · 四场实测复核'
            : 'DaguaBC 1.0 · 本机自动剪辑',
    });
  }
  runApp(
    AutoGameStudio(
      bridge: LocalGameBridge(frameQueue: queue),
      frameQueue: queue,
    ),
  );
}
