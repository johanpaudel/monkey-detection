import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;

typedef RowData = Map<String, dynamic>;

class Failure implements Exception {
  final int code;
  Failure(this.code);
}

class Camera {
  final RowData data;
  Camera(this.data);
  String get id => data['id'];
  String get alias => data['alias'];
  String get state => data['state'];
  bool get live => data['live'];
  bool get events => data['events'];
}

class Visit {
  final RowData data;
  Visit(this.data);
  String get id => data['id'];
  String get alias => data['alias'];
  String get state => data['state'];
  num get first => data['first'];
  num get last => data['last'];
}

class Api {
  Api({http.Client? client}) : client = client ?? http.Client();
  final http.Client client;
  String token = '';
  static String get root => kIsWeb
      ? Uri.base.origin
      : const String.fromEnvironment(
          'API',
          defaultValue: 'http://127.0.0.1:8000',
        );

  Future<http.Response> send(
    String path, {
    String method = 'GET',
    RowData? body,
    String? playback,
  }) async {
    final req = http.Request(method, Uri.parse('$root/api/v1/$path'))
      ..followRedirects = false;
    if (token.isNotEmpty) req.headers['Authorization'] = 'Bearer $token';
    if (playback != null) req.headers['X-Playback'] = playback;
    if (body != null) {
      req.headers['Content-Type'] = 'application/json';
      req.body = jsonEncode(body);
    }
    final res = await client
        .send(req)
        .then(http.Response.fromStream)
        .timeout(const Duration(seconds: 3));
    if (res.statusCode != 200) throw Failure(res.statusCode);
    return res;
  }

  Future<dynamic> get(String path) async => jsonDecode((await send(path)).body);
  Future<List<RowData>> rows(String path) async =>
      (await get(path) as List).cast<RowData>();
  Future<RowData> change(
    String path, [
    RowData? body,
    String method = 'POST',
  ]) async =>
      jsonDecode((await send(path, method: method, body: body)).body)
          as RowData;
}

DateTime nepal(num time) => DateTime.fromMillisecondsSinceEpoch(
  (time * 1000).round(),
  isUtc: true,
).add(const Duration(hours: 5, minutes: 45));
String exact(num seconds) =>
    '${nepal(seconds).toString().substring(0, 19)} NPT';
