import 'dart:async';

import 'package:material_ui/material_ui.dart';

import 'api.dart';
import 'strings.dart';
import 'live.dart';
import 'main.dart' show pine;

part 'admin.dart';

class Dashboard extends StatefulWidget {
  final Api api;
  final RowData profile;
  final Words w;
  final void Function(bool) leave;
  final VoidCallback switchLanguage;
  const Dashboard({
    super.key,
    required this.api,
    required this.profile,
    required this.w,
    required this.leave,
    required this.switchLanguage,
  });
  @override
  State<Dashboard> createState() => _DashboardState();
}

class _DashboardState extends State<Dashboard> with WidgetsBindingObserver {
  int tab = 0, version = 0;
  String filter = 'All', location = 'All';
  bool today = false, loading = true, failed = false, foreground = true;
  String? opened;
  Visit? detail;
  Timer? timer;
  Map<String, dynamic> data = {};
  Api get api => widget.api;
  Words get w => widget.w;
  bool get admin => widget.profile['role'] == 'admin';
  List<RowData> rows(String name) =>
      (data[name] as List? ?? []).cast<RowData>();
  List<Camera> get cameras => rows('cameras').map(Camera.new).toList();
  List<Visit> get visits => rows('events').map(Visit.new).toList();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    final link = Uri.base.fragment;
    if (RegExp(r'^visit/[a-f0-9]{32}$').hasMatch(link)) {
      opened = link.substring(6);
      tab = 2;
    }
    refresh();
  }

  @override
  void dispose() {
    version++;
    timer?.cancel();
    WidgetsBinding.instance.removeObserver(this);
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    foreground = state == AppLifecycleState.resumed;
    if (foreground) {
      refresh();
    } else {
      version++;
      timer?.cancel();
      setState(() {
        data = {};
        detail = null;
        loading = true;
      });
    }
  }

  Future<void> refresh() async {
    if (!mounted || !foreground) return;
    timer?.cancel();
    final run = ++version;
    try {
      final keys = [
        'cameras',
        'events',
        'requests',
        'alerts',
        'preferences',
        if (admin) ...[
          'grants',
          'sites',
          'users',
          'audit',
          'metrics',
        ] else
          'directory',
      ];
      final results = await Future.wait(keys.map(api.get));
      Visit? found;
      if (opened != null) {
        try {
          found = Visit(await api.get('events/$opened'));
        } on Failure catch (e) {
          if (e.code != 404) rethrow;
        }
      }
      if (!mounted || version != run) return;
      setState(() {
        data = Map.fromIterables(keys, results);
        detail = found;
        failed = false;
        loading = false;
      });
    } catch (e) {
      if (!mounted || version != run) return;
      if (e is Failure && e.code == 401) {
        widget.leave(true);
        return;
      }
      setState(() {
        data = {};
        detail = null;
        failed = true;
        loading = false;
      });
    }
    if (mounted && version == run) {
      timer = Timer(const Duration(seconds: 3), refresh);
    }
  }

  Future<bool> confirm(String label) async =>
      await showDialog<bool>(
        context: context,
        builder: (ctx) => AlertDialog(
          title: Text(label),
          actions: [
            TextButton(
              onPressed: () => Navigator.pop(ctx),
              child: Text(w('Cancel')),
            ),
            FilledButton(
              onPressed: () => Navigator.pop(ctx, true),
              child: Text(w('Confirm')),
            ),
          ],
        ),
      ) ??
      false;

  Future<void> change(
    String path, {
    RowData? body,
    String method = 'POST',
    String? ask,
  }) async {
    if (ask != null && !await confirm(ask)) return;
    if (!mounted) return;
    try {
      await api.change(path, body, method);
    } catch (e) {
      if (!mounted) return;
      if (e is Failure && e.code == 401) {
        widget.leave(true);
        return;
      }
      ScaffoldMessenger.of(context)
          .showSnackBar(SnackBar(content: Text(w('Update failed'))));
    }
    await refresh();
  }

  void select(int next, {String? visit}) {
    setState(() {
      tab = next;
      opened = visit;
      detail = null;
      loading = visit != null;
    });
    refresh();
  }

  Widget title(String key) => Padding(
    padding: const EdgeInsets.only(top: 20, bottom: 10),
    child: Text(
      w(key),
      style: const TextStyle(
        fontSize: 20,
        fontWeight: FontWeight.bold,
        color: pine,
      ),
    ),
  );
  Widget tile(
    String label,
    String sub,
    IconData icon, {
    VoidCallback? tap,
    Widget? actions,
  }) => Card(
    elevation: 0,
    margin: const EdgeInsets.symmetric(vertical: 4),
    child: Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        ListTile(
          contentPadding: const EdgeInsets.symmetric(
            horizontal: 14,
            vertical: 6,
          ),
          leading: Icon(icon, color: pine),
          title: Text(
            label,
            style: const TextStyle(fontWeight: FontWeight.w600),
          ),
          subtitle: sub.isEmpty ? null : Text(sub),
          onTap: tap,
          trailing: tap != null ? const Icon(Icons.chevron_right) : null,
        ),
        if (actions != null)
          Padding(
            padding: const EdgeInsets.fromLTRB(12, 0, 12, 10),
            child: actions,
          ),
      ],
    ),
  );
  Widget button(String label, VoidCallback tap) =>
      TextButton(onPressed: tap, child: Text(w(label)));
  Widget cameraTile(Camera c, {bool manage = false}) => tile(
    c.alias,
    "${w('Ward')} ${c.data['ward']}  ·  ${w(c.state)}${c.data['last'] == null ? '' : '\n${w('Last frame')}  ${exact(c.data['last'])}'}",
    c.state == 'live' ? Icons.videocam_outlined : Icons.videocam_off_outlined,
    tap: c.live
        ? () => Navigator.push(
            context,
            MaterialPageRoute(
              builder: (_) => Live(
                api: api,
                camera: c,
                w: w,
                expired: () => widget.leave(true),
              ),
            ),
          )
        : null,
    actions: manage && admin ? controls(c) : null,
  );
  Widget visitTile(Visit v) => tile(
    v.alias,
    "${w(v.state)}  ·  ${w.age(v.last)}\n${exact(v.first)}",
    Icons.pets_outlined,
    tap: () => select(2, visit: v.id),
  );
  Widget alert(RowData a) => tile(
    w('A new wildlife alert is available.'),
    exact(a['delivered']),
    Icons.notifications_active_outlined,
    tap: () => select(2, visit: a['id']),
  );

  List<Widget> home() {
    final active = visits.where((v) => v.state == 'active');
    final online = cameras.where((c) => c.state == 'live').length;
    final pending = rows('requests')
        .where((r) => r['state'] == 'pending')
        .length;
    return [
      Container(
        decoration: BoxDecoration(
          color: pine,
          borderRadius: BorderRadius.circular(22),
        ),
        padding: const EdgeInsets.all(20),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              w('Pokhara Metropolitan City'),
              style: const TextStyle(color: Colors.white70, fontSize: 15),
            ),
            const SizedBox(height: 18),
            Row(
              children: [
                for (final entry in {
                  'Live cameras': '$online / ${cameras.length}',
                  'Active visits': '${active.length}',
                  'Requests': '$pending',
                }.entries)
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(
                          entry.value,
                          style: const TextStyle(
                            color: Colors.white,
                            fontSize: 26,
                            fontWeight: FontWeight.w700,
                          ),
                        ),
                        Text(
                          w(entry.key),
                          style: const TextStyle(color: Colors.white),
                        ),
                      ],
                    ),
                  ),
              ],
            ),
          ],
        ),
      ),
      if (cameras.isEmpty) ...[
        title('No cameras yet'),
        FilledButton.icon(
          onPressed: () => select(3),
          icon: const Icon(Icons.add),
          label: Text(w('Request access')),
        ),
      ],
      if (admin && online < cameras.length) ...[
        title('Offline cameras'),
        for (final c in cameras.where((c) => c.state != 'live')) cameraTile(c),
      ],
      if (active.isNotEmpty) ...[
        title('Active visits'),
        for (final v in active) visitTile(v),
      ],
      title('My cameras'),
      for (final c in cameras) cameraTile(c),
      if (rows('alerts').isNotEmpty) ...[
        title('Recorded alerts'),
        alert(rows('alerts').first),
      ],
      if (!admin && rows('requests').isNotEmpty) ...[
        title('Requests'),
        for (final r in rows('requests').take(3))
          tile(
            r['alias'],
            w(r['state']),
            Icons.assignment_outlined,
            tap: () => select(3),
          ),
      ],
      title('Recent visits'),
      if (visits.isEmpty) Text(w('No visits yet')),
      for (final v in visits.take(3)) visitTile(v),
      if (admin) ...[
        title('Recent activity'),
        Text('Outbox  ·  ${data['metrics']['jobs']}'),
        for (final a in rows('audit').take(5))
          tile(
            a['actor'],
            '${w(a['action'])}  ·  ${exact(a['created'])}',
            Icons.history,
          ),
      ],
    ];
  }

  List<Widget> timeline() {
    final v = detail;
    if (opened != null) {
      return [
        Align(
          alignment: Alignment.centerLeft,
          child: button('Alerts', () => select(2)),
        ),
        if (v == null)
          title('Access unavailable')
        else ...[
          title('Visit details'),
          tile(
            v.alias,
            "${w(v.state)}  ·  ${w.age(v.last)}\n${w('First seen')}  ${exact(v.first)}\n${w('Last seen')}  ${exact(v.last)}",
            Icons.pets,
          ),
          Text(w('Keep your distance. Do not feed or approach wildlife.')),
          if (v.data['review'] != null) title(v.data['review']),
          if (admin) ...[
            title('Review'),
            Text(
              "${v.data['model']}  ·  ${v.data['confidence']}  ·  ${w('incorrect')} ${v.data['feedback']}",
            ),
            Wrap(
              children: [
                for (final action in [
                  'confirmed',
                  'rejected',
                  'uncertain',
                  'acknowledged',
                  'closed',
                ])
                  button(
                    action,
                    () => change(
                      'events/${v.id}/reviews',
                      body: {'decision': action},
                      ask: w(action),
                    ),
                  ),
              ],
            ),
          ] else
            button(
              'Flag incorrect alert',
              () => change(
                'events/${v.id}/reviews',
                body: {'decision': 'incorrect'},
                ask: w('Flag incorrect alert'),
              ),
            ),
          SelectableText('ID  ${v.id}'),
        ],
      ];
    }
    final day = nepal(DateTime.now().millisecondsSinceEpoch / 1000)
        .toString()
        .substring(0, 10);
    final shown = visits.where(
      (v) =>
          (filter == 'All' || filter == v.state) &&
          (location == 'All' || location == v.alias) &&
          (!today || exact(v.first).startsWith(day)),
    );
    return [
      title('Recorded alerts'),
      if (rows('alerts').isEmpty) Text(w('No alerts yet')),
      for (final a in rows('alerts').take(4)) alert(a),
      title('Visit timeline'),
      Wrap(
        spacing: 6,
        children: [
          for (final key in ['All', 'active', 'ended', 'uncertain'])
            ChoiceChip(
              label: Text(w(key)),
              selected: key == filter,
              onSelected: (_) => setState(() => filter = key),
            ),
          FilterChip(
            label: Text(w('Today')),
            selected: today,
            onSelected: (v) => setState(() => today = v),
          ),
        ],
      ),
      if (cameras.isNotEmpty)
        Wrap(
          spacing: 6,
          children: [
            for (final c in cameras)
              FilterChip(
                label: Text(c.alias),
                selected: location == c.alias,
                onSelected: (on) =>
                    setState(() => location = on ? c.alias : 'All'),
              ),
          ],
        ),
      if (shown.isEmpty) Text(w('No visits yet')),
      for (final visit in shown) visitTile(visit),
    ];
  }

  List<Widget> access() {
    final requests = rows('requests');
    return [
      if (!admin) ...[
        title('Municipal directory'),
        for (final r in rows('directory'))
          tile(
            r['alias'],
            "${w('Ward')} ${r['ward']}",
            Icons.park_outlined,
            actions:
                cameras.any((c) => c.alias == r['alias']) ||
                    requests.any(
                      (q) =>
                          q['alias'] == r['alias'] && q['state'] == 'pending',
                    )
                ? null
                : button(
                    'Request access',
                    () => change('requests', body: {'alias': r['alias']}),
                  ),
          ),
      ],
      title('Requests'),
      if (requests.isEmpty) Text(w('No requests')),
      for (final r in requests)
        tile(
          "${r['alias']}  ·  ${r['name']}",
          w(r['state']),
          Icons.assignment_outlined,
          actions: r['state'] != 'pending'
              ? null
              : Wrap(
                  children: [
                    if (admin) ...[
                      button('Approve', () => approve(r)),
                      button(
                        'Reject',
                        () => change(
                          "requests/${r['id']}",
                          body: {'action': 'rejected'},
                          ask: w('Reject'),
                        ),
                      ),
                    ] else
                      button(
                        'Withdraw',
                        () => change(
                          "requests/${r['id']}",
                          body: {'action': 'withdrawn'},
                        ),
                      ),
                  ],
                ),
        ),
      if (admin) ...[
        title('Approved access'),
        if (rows('grants').isEmpty) Text(w('No grants')),
        for (final g in rows('grants'))
          tile(
            "${g['name']}  ·  ${g['alias']}",
            g['expires'] == null ? w('No expiry') : exact(g['expires']),
            Icons.verified_user_outlined,
            actions: button(
              'Revoke',
              () => change(
                "grants/${g['id']}",
                method: 'DELETE',
                ask: "${w('Revoke')} · ${g['name']} / ${g['alias']}",
              ),
            ),
          ),
        title('Users'),
        for (final user in rows('users'))
          tile(
            user['name'],
            '',
            Icons.person_outline,
            actions: Wrap(
              children: [
                if (user['active']) button('Grant', () => manual(user['name'])),
                button(
                  user['active'] ? 'Suspend' : 'Activate',
                  () => change(
                    "users/${user['id']}/${user['active'] ? 'suspend' : 'activate'}",
                    ask: w(user['active'] ? 'Suspend' : 'Activate'),
                  ),
                ),
              ],
            ),
          ),
      ],
    ];
  }

  List<Widget> settings() {
    final prefs = data['preferences'];
    return [
      title('Profile'),
      tile(
        widget.profile['name'],
        w(admin ? 'Administrator' : 'Resident'),
        Icons.person_outline,
      ),
      SwitchListTile(
        title: const Text('नेपाली'),
        value: w.ne,
        onChanged: (_) => widget.switchLanguage(),
      ),
      SwitchListTile(
        title: Text(w('Simulated notifications')),
        subtitle: Text(w('Only for this session')),
        value: prefs['enabled'],
        onChanged: (v) => change('device', method: 'PUT', body: {'enabled': v}),
      ),
      for (final c in cameras.where((c) => c.events))
        preference(
          c,
          (prefs['cameras'] as List).firstWhere(
            (p) => p['camera'] == c.id,
            orElse: () => {'muted': false},
          ),
        ),
      title('Privacy & help'),
      Text(
        w(
          'Local simulation only. No recording or real messages. Contact the municipal office for access or corrections.',
        ),
      ),
      const SizedBox(height: 22),
      FilledButton.icon(
        onPressed: () => widget.leave(false),
        icon: const Icon(Icons.logout),
        label: Text(w('Sign out')),
      ),
    ];
  }

  Widget preference(Camera c, RowData p) {
    final quiet = p['quiet_from'] != null;
    void save(bool mute, bool night) => change(
      'cameras/${c.id}/preferences',
      method: 'PUT',
      body: {
        'muted': mute,
        if (night) ...{'quiet_from': 21, 'quiet_until': 6},
      },
    );
    return tile(
      c.alias,
      '',
      Icons.notifications_outlined,
      actions: Column(
        children: [
          SwitchListTile(
            title: Text(w('Mute')),
            value: p['muted'],
            onChanged: (v) => save(v, quiet),
          ),
          SwitchListTile(
            title: Text(w('Quiet hours')),
            subtitle: const Text('21:00 – 06:00 NPT'),
            value: quiet,
            onChanged: (v) => save(p['muted'], v),
          ),
        ],
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final labels = ['Home', 'Cameras', 'Alerts', 'Access', 'Settings'];
    final icons = [
      Icons.home_outlined,
      Icons.videocam_outlined,
      Icons.notifications_outlined,
      Icons.badge_outlined,
      Icons.settings_outlined,
    ];
    return Scaffold(
      appBar: AppBar(
        title: Text(w(tab == 0 ? 'Pokhara Watch' : labels[tab])),
        actions: [
          IconButton(
            onPressed: refresh,
            icon: const Icon(Icons.refresh),
            tooltip: w('Try again'),
          ),
          IconButton(
            onPressed: () => widget.leave(false),
            icon: const Icon(Icons.logout),
            tooltip: w('Sign out'),
          ),
        ],
      ),
      body: SafeArea(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 680),
            child: RefreshIndicator(
              onRefresh: refresh,
              child: ListView(
                key: ValueKey('$tab-$opened'),
                padding: const EdgeInsets.fromLTRB(16, 4, 16, 36),
                children: [
                  Text(
                    w('LOCAL DEMO  •  SIMULATED'),
                    style: const TextStyle(
                      fontWeight: FontWeight.bold,
                      color: Color(0xff855009),
                      letterSpacing: 1,
                    ),
                  ),
                  const SizedBox(height: 12),
                  if (loading)
                    const LinearProgressIndicator()
                  else if (failed)
                    button('Try again', refresh)
                  else
                    ...[home, cameraPage, timeline, access, settings][tab](),
                ],
              ),
            ),
          ),
        ),
      ),
      bottomNavigationBar: NavigationBar(
        selectedIndex: tab,
        onDestinationSelected: select,
        destinations: [
          for (var i = 0; i < labels.length; i++)
            NavigationDestination(icon: Icon(icons[i]), label: w(labels[i])),
        ],
      ),
    );
  }
}
