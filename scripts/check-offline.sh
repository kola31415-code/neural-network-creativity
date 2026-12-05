#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCES="$ROOT/app/src/main/java"
DEPS="$ROOT/app/build.gradle.kts"

fail() {
  echo "OFFLINE CHECK FAILED: $1" >&2
  exit 1
}

# Check source and, after Gradle runs, every merged/packaged Android manifest.
while IFS= read -r manifest; do
  if grep -Eiq 'uses-permission[^>]*(INTERNET|ACCESS_NETWORK_STATE|ACCESS_WIFI_STATE|CHANGE_NETWORK_STATE|CHANGE_WIFI_STATE)' "$manifest"; then
    fail "network permission found in $manifest"
  fi
done < <(
  find "$ROOT/app/src/main" "$ROOT/app/build/intermediates/merged_manifests" "$ROOT/app/build/intermediates/packaged_manifests" \
    -type f -name AndroidManifest.xml 2>/dev/null || true
)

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

echo "OFFLINE CHECK PASSED: source and merged manifests have no network permissions, app source has no common network APIs, and no network/telemetry SDK dependencies are declared."
