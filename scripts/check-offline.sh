#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$ROOT/app/src/main/AndroidManifest.xml"
SOURCES="$ROOT/app/src/main/java"
DEPS="$ROOT/app/build.gradle.kts"

fail() {
  echo "OFFLINE CHECK FAILED: $1" >&2
  exit 1
}

# The installed app must not receive Android network permissions.
if grep -Eiq 'uses-permission[^>]*(INTERNET|ACCESS_NETWORK_STATE|ACCESS_WIFI_STATE|CHANGE_NETWORK_STATE|CHANGE_WIFI_STATE)' "$MANIFEST"; then
  fail "network permission found in AndroidManifest.xml"
fi

# Block common direct networking stacks/APIs in app source.
if grep -RInE \
  --include='*.kt' --include='*.java' \
  '(OkHttpClient|Retrofit\.Builder|HttpURLConnection|HttpsURLConnection|WebView|java\.net\.(URL|Socket)|javax\.net\.SocketFactory|CronetEngine|HttpClient\(|URL\([^)]*\)\.openConnection|DownloadManager|ConnectivityManager)' \
  "$SOURCES"; then
  fail "network API or client found in app source"
fi

# Block common networking/telemetry SDK dependencies.
if grep -Eiq '(okhttp|retrofit|ktor-client|volley|firebase|crashlytics|analytics|appcenter|mixpanel|amplitude)' "$DEPS"; then
  fail "networking or telemetry dependency found in app/build.gradle.kts"
fi

echo "OFFLINE CHECK PASSED: no network permissions, common network APIs, or network/telemetry SDK dependencies found."
