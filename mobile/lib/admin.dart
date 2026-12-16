part of 'dashboard.dart';

extension _Administration on _DashboardState {
  List<Widget> cameraPage() => [
    if (admin) ...[
      title('Site list'),
      for (final s in rows('sites'))
        tile(s['name'], "${w('Ward')} ${s['ward']}", Icons.place_outlined),
      Wrap(
        spacing: 8,
        children: [
          button('New site', siteForm),
          button('New camera', () => config()),
        ],
      ),
    ],
    title('My cameras'),
    if (cameras.isEmpty) button('Request access', () => select(3)),
    for (final c in cameras) cameraTile(c, manage: true),
  ];

  Future<String?> choose(String label, List<String> values) =>
      showDialog<String>(
        context: context,
        builder: (ctx) => SimpleDialog(
          title: Text(label),
          children: [
            for (final value in values)
              SimpleDialogOption(
                onPressed: () => Navigator.pop(ctx, value),
                child: Padding(
                  padding: const EdgeInsets.all(8),
                  child: Text(w(value)),
                ),
              ),
          ],
        ),
      );

  Future<void> approve(RowData r) async {
    final durations = {'30 seconds': 30, '24 hours': 86400, 'No expiry': null};
    final duration = await choose(
      "${w('Approve')} · ${r['name']} / ${r['alias']}",
      durations.keys.toList(),
    );
    if (duration != null && mounted) {
      await change(
        "requests/${r['id']}",
        body: {'action': 'approved', 'seconds': durations[duration]},
      );
    }
  }

  Future<void> manual(String name) async {
    final alias = await choose(
      w('Grant'),
      cameras.where((c) => c.live).map((c) => c.alias).toList(),
    );
    if (alias != null && mounted) {
      await change(
        'grants',
        body: {'name': name, 'alias': alias},
        ask: "${w('Grant')} · $name / $alias · ${w('No expiry')}",
      );
    }
  }

  Widget controls(Camera c) => c.state == 'retired'
      ? const SizedBox.shrink()
      : Wrap(
          children: [
            button('Edit', () => config(c)),
            for (final s in [
              'live',
              'offline',
              'unavailable',
              'paused',
              'disabled',
              'retired',
            ])
              if (s != c.state)
                button(
                  s,
                  () => change(
                    'cameras/${c.id}/state',
                    body: {'state': s},
                    ask: '${c.alias} · ${w(s)}',
                  ),
                ),
          ],
        );

  Future<Map<String, String>?> form(
    String label,
    Map<String, String> fields,
  ) async {
    final entries = {...fields};
    return showDialog<Map<String, String>>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: Text(w(label)),
        content: SingleChildScrollView(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              for (final e in fields.entries)
                Padding(
                  padding: const EdgeInsets.only(top: 12),
                  child: TextFormField(
                    initialValue: e.value,
                    decoration: InputDecoration(labelText: w(e.key)),
                    onChanged: (v) => entries[e.key] = v.trim(),
                  ),
                ),
            ],
          ),
        ),
        actions: [
          button('Cancel', () => Navigator.pop(ctx)),
          button('Save', () => Navigator.pop(ctx, entries)),
        ],
      ),
    );
  }

  Future<void> siteForm() async {
    final entry = await form('New site', {'Name': '', 'Ward': '6'});
    if (entry != null && mounted) {
      await change(
        'sites',
        body: {'name': entry['Name'], 'ward': int.tryParse(entry['Ward']!)},
      );
    }
  }

  Future<void> config([Camera? c]) async {
    final sites = rows('sites');
    final site =
        c?.data['site'] ??
        await choose(w('Site'), sites.map((s) => s['name'] as String).toList());
    if (site == null || !mounted) return;
    final profile = await choose(w('New camera'), ['lake', 'hill']);
    if (profile == null || !mounted) return;
    final entry = await form(c == null ? 'New camera' : 'Edit', {
      'Name': c?.alias ?? '',
      'Mask': c?.data['mask'].join(',') ?? '0,0.8,0.15,1',
      'Zone': c?.data['zone'].join(',') ?? '0.1,0.2,0.95,0.9',
    });
    if (entry == null || !mounted) return;
    await change(
      c == null ? 'cameras' : 'cameras/${c.id}',
      method: c == null ? 'POST' : 'PUT',
      body: {
        'site': c == null
            ? sites.firstWhere((s) => s['name'] == site)['id']
            : site,
        'alias': entry['Name'],
        'profile': profile,
        'zone': entry['Zone']!.split(',').map(double.tryParse).toList(),
        'mask': entry['Mask']!.split(',').map(double.tryParse).toList(),
      },
      ask: w('Save'),
    );
  }
}
