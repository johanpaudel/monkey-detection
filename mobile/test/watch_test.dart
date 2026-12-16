import 'dart:convert';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:pokhara_watch/main.dart';
import 'package:pokhara_watch/api.dart';
import 'package:pokhara_watch/live.dart';
import 'package:pokhara_watch/strings.dart';

void main() {
  test('Nepal date crosses midnight', () {
    expect(
      exact(DateTime.utc(2026, 12, 15, 20).millisecondsSinceEpoch / 1000),
      '2026-12-16 01:45:00 NPT',
    );
  });
  testWidgets('Language and session switch clear user data', (tester) async {
    await tester.binding.setSurfaceSize(const Size(412, 915));
    addTearDown(() => tester.binding.setSurfaceSize(null));
    final api = Api(
      client: MockClient((r) async {
        final key = r.url.path.split('/api/v1/').last;
        if (!key.startsWith('auth/')) {
          expect(r.headers['Authorization'], 'Bearer fixture');
        }
        return http.Response(
          jsonEncode(
            <String, dynamic>{
                  'auth/challenge': {
                    'challenge': 'inbox',
                    'demo_code': 'test',
                    'demo_factor': 'local',
                  },
                  'auth/verify': {'token': 'fixture'},
                  'me': {'name': 'asha', 'role': 'resident'},
                  'preferences': {'enabled': false, 'cameras': []},
                  'directory': [
                    {'alias': 'Lake Walk', 'ward': 6},
                  ],
                  'logout': {'ok': true},
                }[key] ??
                [],
          ),
          200,
        );
      }),
    );
    await tester.pumpWidget(Watch(api: api));
    await tester.tap(find.text('नेपाली'));
    await tester.pumpAndSettle();
    expect(find.text('पोखरा निगरानी'), findsOneWidget);
    await tester.tap(find.text('English'));
    await tester.pumpAndSettle();
    await tester.ensureVisible(find.text('Continue'));
    await tester.tap(find.text('Continue'));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Verify'));
    await tester.pumpAndSettle();
    expect(find.text('No cameras yet'), findsOneWidget);
    await tester.tap(find.text('Access'));
    await tester.pumpAndSettle();
    expect(find.text('Lake Walk'), findsOneWidget);
    await tester.tap(find.byTooltip('Sign out'));
    await tester.pumpAndSettle();
    expect(api.token, isEmpty);
    expect(find.text('Lake Walk'), findsNothing);
  });
  testWidgets('Revoked playback removes camera details', (tester) async {
    await tester.binding.setSurfaceSize(const Size(412, 915));
    addTearDown(() => tester.binding.setSurfaceSize(null));
    final api = Api(client: MockClient((r) async => http.Response('{}', 404)));
    await tester.pumpWidget(
      MaterialApp(
        home: Live(
          api: api,
          camera: Camera({'id': 'fake', 'alias': 'Restricted'}),
          expired: () {},
          w: const Words(false),
        ),
      ),
    );
    await tester.scrollUntilVisible(find.text('Start'), 200);
    await tester.tap(find.text('Start'));
    await tester.pumpAndSettle();
    expect(find.text('Restricted'), findsNothing);
    expect(find.text('Access changed'), findsWidgets);
  });
}
