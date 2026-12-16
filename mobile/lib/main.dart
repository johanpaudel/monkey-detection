import 'dart:async';

import 'package:material_ui/material_ui.dart';

import 'api.dart';
import 'strings.dart';
import 'dashboard.dart';

const pine = Color(0xff093f3c);
const mist = Color(0xfff3f6f3);
void main() => runApp(Watch(api: Api()));

class Watch extends StatefulWidget {
  final Api api;
  const Watch({super.key, required this.api});
  @override
  State<Watch> createState() => _WatchState();
}

class _WatchState extends State<Watch> {
  bool ne = false;
  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Pokhara Watch',
    debugShowCheckedModeBanner: false,
    locale: Locale(ne ? 'ne' : 'en'),
    supportedLocales: const [Locale('en'), Locale('ne')],
    localizationsDelegates: GlobalMaterialLocalizations.delegates,
    theme: ThemeData(
      colorScheme: ColorScheme.fromSeed(
        seedColor: pine,
        primary: pine,
        surface: Colors.white,
      ),
      scaffoldBackgroundColor: mist,
      appBarTheme: const AppBarTheme(
        backgroundColor: mist,
        foregroundColor: pine,
      ),
      inputDecorationTheme: const InputDecorationTheme(
        filled: true,
        fillColor: Colors.white,
        border: OutlineInputBorder(),
      ),
      filledButtonTheme: FilledButtonThemeData(
        style: FilledButton.styleFrom(minimumSize: const Size(48, 48)),
      ),
    ),
    home: Account(
      api: widget.api,
      w: Words(ne),
      switchLanguage: () => setState(() => ne = !ne),
    ),
  );
}

class Account extends StatefulWidget {
  final Api api;
  final Words w;
  final VoidCallback switchLanguage;
  const Account({
    super.key,
    required this.api,
    required this.w,
    required this.switchLanguage,
  });
  @override
  State<Account> createState() => _AccountState();
}

class _AccountState extends State<Account> {
  final name = TextEditingController(text: 'asha');
  String flow = 'login', error = '';
  bool busy = false;
  RowData? profile;
  @override
  void dispose() {
    name.dispose();
    super.dispose();
  }

  Future<void> enter() async {
    final api = widget.api, w = widget.w;
    setState(() {
      busy = true;
      error = '';
    });
    try {
      final box = await api.change('auth/challenge', {
        'flow': flow,
        'name': name.text.trim(),
      });
      if (!mounted) return;
      final verified = await showDialog<bool>(
        context: context,
        builder: (ctx) => AlertDialog(
          title: Text(w('Simulated inbox')),
          content: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              Text(
                w('Verify both demo codes to continue. No message was sent.'),
              ),
              const SizedBox(height: 20),
              Text(
                "${box['demo_code']}  /  ${box['demo_factor']}",
                style: Theme.of(ctx).textTheme.titleLarge,
              ),
            ],
          ),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(ctx),
              child: Text(w('Cancel')),
            ),
            FilledButton(
              onPressed: () => Navigator.pop(ctx, true),
              child: Text(w('Verify')),
            ),
          ],
        ),
      );
      if (verified != true) return;
      api.token = (await api.change('auth/verify', {
        'challenge': box['challenge'],
        'code': box['demo_code'],
        'factor': box['demo_factor'],
      }))['token'];
      final me = await api.get('me');
      if (mounted) setState(() => profile = me);
    } catch (_) {
      api.token = '';
      error = 'Access unavailable';
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  void leave(bool expired) {
    if (!mounted || profile == null) return;
    Navigator.of(context).popUntil((route) => route.isFirst);
    if (!expired) {
      unawaited(
        widget.api.change('logout').then<void>((_) {}).catchError((_) {}),
      );
    }
    widget.api.token = '';
    PaintingBinding.instance.imageCache.clear();
    name.clear();
    setState(() {
      profile = null;
      flow = 'login';
      error = expired ? 'Session expired' : '';
    });
  }

  @override
  Widget build(BuildContext context) {
    final w = widget.w;
    if (profile != null) {
      return Dashboard(
        api: widget.api,
        profile: profile!,
        w: w,
        leave: leave,
        switchLanguage: widget.switchLanguage,
      );
    }
    return Scaffold(
      body: SafeArea(
        child: Center(
          child: SingleChildScrollView(
            padding: const EdgeInsets.all(20),
            child: ConstrainedBox(
              constraints: const BoxConstraints(maxWidth: 425),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Align(
                    alignment: Alignment.centerRight,
                    child: TextButton.icon(
                      onPressed: widget.switchLanguage,
                      icon: const Icon(Icons.translate),
                      label: Text(w.ne ? 'English' : 'नेपाली'),
                    ),
                  ),
                  Container(
                    padding: const EdgeInsets.all(24),
                    decoration: BoxDecoration(
                      color: pine,
                      borderRadius: BorderRadius.circular(24),
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        const Icon(
                          Icons.forest_outlined,
                          size: 44,
                          color: Color(0xffbee6c0),
                        ),
                        const SizedBox(height: 28),
                        Text(
                          w('Pokhara Watch'),
                          style: const TextStyle(
                            fontSize: 31,
                            fontWeight: FontWeight.w800,
                            color: Colors.white,
                          ),
                        ),
                        Text(
                          w('Pokhara Metropolitan City'),
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 16,
                          ),
                        ),
                        const SizedBox(height: 18),
                        Text(
                          w('LOCAL DEMO  •  SIMULATED'),
                          style: const TextStyle(
                            color: Color(0xffffd987),
                            fontWeight: FontWeight.bold,
                            letterSpacing: 1,
                          ),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(height: 24),
                  Wrap(
                    spacing: 8,
                    children: [
                      for (final e in {
                        'login': 'Sign in',
                        'register': 'Register',
                        'recover': 'Recover',
                      }.entries)
                        ChoiceChip(
                          label: Text(w(e.value)),
                          selected: flow == e.key,
                          onSelected: busy
                              ? null
                              : (_) => setState(() {
                                  flow = e.key;
                                  name.clear();
                                }),
                        ),
                    ],
                  ),
                  const SizedBox(height: 16),
                  TextField(
                    controller: name,
                    enabled: !busy,
                    autocorrect: false,
                    decoration: InputDecoration(
                      labelText: w('Demo account'),
                      prefixIcon: const Icon(Icons.person_outline),
                      helperText: flow == 'register'
                          ? w('Use a new lowercase name')
                          : 'asha   ·   bimal   ·   municipal',
                    ),
                  ),
                  if (error.isNotEmpty)
                    Text(w(error), style: const TextStyle(color: Colors.red)),
                  const SizedBox(height: 20),
                  FilledButton.icon(
                    onPressed: busy ? null : enter,
                    label: Text(w('Continue')),
                    icon: const Icon(Icons.arrow_forward),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}
