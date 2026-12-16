import 'dart:async';

import 'package:material_ui/material_ui.dart';
import 'package:flutter/foundation.dart';

import 'api.dart';
import 'strings.dart';

class Live extends StatefulWidget {
  final Api api;
  final Camera camera;
  final Words w;
  final VoidCallback expired;
  const Live({
    super.key,
    required this.api,
    required this.camera,
    required this.w,
    required this.expired,
  });
  @override
  State<Live> createState() => _LiveState();
}

class _LiveState extends State<Live> with WidgetsBindingObserver {
  Uint8List? bytes;
  bool low = false, running = false;
  String state = 'paused';
  num? stamp;
  int generation = 0;
  Timer? watchdog;
  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
  }

  @override
  void dispose() {
    generation++;
    if (bytes != null) MemoryImage(bytes!).evict();
    watchdog?.cancel();
    WidgetsBinding.instance.removeObserver(this);
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState s) {
    if (s != AppLifecycleState.resumed) stop('paused');
  }

  void stop(String reason) {
    generation++;
    watchdog?.cancel();
    if (bytes != null) MemoryImage(bytes!).evict();
    if (mounted) {
      setState(() {
        bytes = null;
        running = false;
        state = reason;
        if (reason == 'Access changed') stamp = null;
      });
    }
  }

  Future<void> start() async {
    final run = ++generation, path = 'cameras/${widget.camera.id}';
    setState(() {
      state = 'reconnecting';
      running = true;
    });
    try {
      while (run == generation) {
        final session = await widget.api.change('$path/sessions');
        final age = Stopwatch()..start();
        while (run == generation && age.elapsed.inSeconds < 38) {
          final result = await widget.api.send(
            '$path/frame',
            playback: session['id'],
          );
          if (run != generation) return;
          final next = num.parse(result.headers['x-captured']!);
          if (stamp != next || bytes == null) {
            if (bytes != null) MemoryImage(bytes!).evict();
            setState(() {
              stamp = next;
              bytes = result.bodyBytes;
              state = 'live';
            });
            watchdog?.cancel();
            watchdog = Timer(const Duration(seconds: 4), () => stop('delayed'));
          }
          await Future<void>.delayed(Duration(milliseconds: low ? 2500 : 1000));
        }
      }
    } catch (e) {
      if (run != generation) return;
      if (e is Failure && e.code == 401) {
        widget.expired();
        return;
      }
      stop(
        e is Failure && e.code == 404
            ? 'Access changed'
            : e is Failure && e.code == 503
            ? 'offline'
            : 'reconnecting',
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final w = widget.w;
    return Scaffold(
      appBar: AppBar(title: Text(w('Live view'))),
      body: ListView(
        padding: const EdgeInsets.all(20),
        children: [
          Text(w('LOCAL DEMO  •  SIMULATED')),
          Text(
            state == 'Access changed' ? w(state) : widget.camera.alias,
            style: Theme.of(context).textTheme.headlineSmall,
          ),
          const SizedBox(height: 16),
          AspectRatio(
            aspectRatio: 16 / 9,
            child: ColoredBox(
              color: const Color(0xff092831),
              child: bytes == null
                  ? Center(
                      child: Text(
                        w(state),
                        style: const TextStyle(color: Colors.white),
                      ),
                    )
                  : Image.memory(
                      bytes!,
                      fit: BoxFit.contain,
                      semanticLabel: widget.camera.alias,
                    ),
            ),
          ),
          ListTile(
            leading: Icon(
              running ? Icons.sensors : Icons.videocam_off_outlined,
            ),
            title: Text(w(state)),
            subtitle: stamp == null
                ? null
                : Text("${w('Last frame')}  ${exact(stamp!)}"),
          ),
          SwitchListTile(
            title: Text(w('Low data')),
            value: low,
            onChanged: (v) => setState(() => low = v),
          ),
          if (state != 'Access changed')
            FilledButton.icon(
              onPressed: running ? () => stop('paused') : start,
              icon: Icon(running ? Icons.stop : Icons.play_arrow),
              label: Text(
                w(
                  running
                      ? 'Stop'
                      : state == 'paused'
                      ? 'Start'
                      : 'Try again',
                ),
              ),
            ),
        ],
      ),
    );
  }
}
