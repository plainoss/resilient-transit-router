# Resilient Rail Germany — Kotlin Multiplatform Mobile

Kotlin Multiplatform (KMP) + Jetpack Compose (Material 3 Expressive) client for `resilient-transit-router`.

## Toolchain Requirements

Pin JDK 21 and Android SDK (`ANDROID_HOME`; `compileSdk 37.2` for Compose 1.13 / AndroidX AAR metadata, `targetSdk 36`, `minSdk 26`) for all Gradle commands (the system default JDK 25 is not compatible with AGP/Kotlin):

```bash
export JAVA_HOME=/opt/homebrew/opt/openjdk@21
export ANDROID_HOME="$HOME/Library/Android/sdk"
```

## Module Layout

- `shared-domain`: Pure KMP immutable DTOs, `Europe/Berlin` service-day clock & extended `24:00–29:59` math, planner ranking/pruning, KDE arrival density & PCHIP delay PDF curves, cascade scenarios, `hub_walks`/`sim` codecs, station umlaut folding.
- `shared-network`: Ktor `3.6.2` HTTP client (`OkHttp` on Android/JVM, `MockEngine` in `commonTest`), explicit `event: world` SSE client with `45s` read timeout & `50s` silence watchdog, weak ETag/`304`, generation ordering, `/api/*` endpoints.
- `shared-data`: `androidx.datastore:datastore-preferences` (`1.3.0`) user preferences (no raw GPS coordinates!) + atomic Okio (`3.18.2`) JSON snapshot cache with `boot_id` invalidation & trip LRU(50).
- `shared-location`: Pure KMP GPS trip prediction engine (`LocationProvider`, quality gating, multipath dampening, Mode A pinned-trip state machine with tunnel dead-reckoning & transfer risk alerts, Mode B unpinned candidate matcher, synthetic German rail trace simulator).
- `shared-ui`: Compose Multiplatform Material 3 Expressive UI (Milestone M3).
- `androidApp`: Thin Android shell with FusedLocation adapter & Foreground Service (Milestone M3).

## Build & Test Commands

```bash
cd mobile
export JAVA_HOME=/opt/homebrew/opt/openjdk@21
export ANDROID_HOME="$HOME/Library/Android/sdk"

# Pure KMP unit & fixture contract tests
./gradlew :shared-domain:allTests :shared-network:allTests :shared-data:allTests :shared-location:allTests

# Android unit tests & APK builds
./gradlew :androidApp:testDebugUnitTest
./gradlew :androidApp:assembleDebug :androidApp:assembleRelease
```
