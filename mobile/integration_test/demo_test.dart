import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:pokhara_watch/main.dart' as app;

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  testWidgets('Demo sign in, directory and logout against the local API', (
    tester,
  ) async {
    app.main();
    await tester.pumpAndSettle();
    Future<void> tap(String text) async {
      for (var n = 0; n < 50 && find.text(text).evaluate().isEmpty; n++) {
        await tester.pump(const Duration(milliseconds: 100));
      }
      await tester.tap(find.text(text).first);
      await tester.pumpAndSettle();
    }

    await tap('Continue');
    await tap('Verify');
    await tap('Access');
    await tester.pump(const Duration(seconds: 1));
    expect(find.text('Lake Walk'), findsWidgets);
    await tester.tap(find.byTooltip('Sign out'));
    await tester.pumpAndSettle();
    expect(find.text('Continue'), findsOneWidget);
  });
}
