# Device validation checklist

## Test package

Use the release APK artifact from the successful **Build optimized release APK** run on the `TrackStudio-new-01` branch. The latest verified PnP-registration performance build is commit `f4729f689c8942218c686bb73454149f0e024756` (workflow build 727): https://github.com/bytestudiowork-debug/3d-Cam-Tracker-Android/actions/runs/53011348123. Its artifact is named `trackstudio-release-apk-727-f4729f689c8942218c686bb73454149f0e024756` and is retained until 2027-01-14.

The APK is signed with the CI debug key so it can be installed for testing. It is not a production signing configuration.

## Before testing

- Use an Android device running Android 8.0 (API 26) or newer.
- Keep at least 2 GB of free storage for source footage, project data, and generated output.
- Start with a short, well-lit clip (roughly 10–20 seconds) with visible scene texture and clear camera movement.
- Avoid a clip with rapid motion blur, a moving subject filling the frame, or a featureless wall for the first test.
- Keep the original clip unchanged so results can be compared.

## Install

1. Download the APK artifact from the successful GitHub Actions run.
2. Transfer the APK to the phone and install it. Android may ask you to allow installation from that file source.
3. Open TrackStudio and create a project.
4. Import the test clip using the system file picker.

## First-pass test

1. Confirm the imported clip opens and displays a frame.
2. Play, pause, and scrub to the beginning, middle, and end.
3. Reopen the project and confirm the source clip is still linked.
4. Run camera tracking in CUSTOM mode. In the current app, CUSTOM is routed to `TracketStyleCameraTrackingEngine`; the separate `CameraTrackingEngine` class is not the default UI route.
5. Watch the per-frame `Registering camera n/N · PnP RANSAC` progress updates. After PnP, the solver reports separate `Triangulating 3D landmarks`, `Refining ... 3D landmarks`, `Joint camera and landmark refinement`, and `Finalizing reconstruction` stages. If a run appears stalled, record the exact stage label and percentage; 78% is the end of the PnP progress range, not proof that PnP itself is still running.
6. Repeat the same clip at least twice, then try a second clip with different camera motion. Record total solve time and whether any run stalls or reports a clear error.
7. Inspect the camera path and reconstructed points for obvious jumps or collapse.
8. Export the solve report if the app exposes that action, and preserve it with the source clip for review.

Do not judge reconstruction quality from a single clip. A useful test set includes a slow pan, a forward/backward camera move, and a clip with a modest orbit around a textured stationary scene.

## Latest mobile tracking and viewport changes

The current lightweight camera tracker now:
- Resizes grayscale tracking frames to a bounded proxy (640 px maximum dimension on app heaps at or below 256 MiB; otherwise up to 960 px).
- Uses a single pyramidal Lucas–Kanade pass followed by fundamental-matrix consensus, rather than running a second reverse-flow pass on every frame.
- Samples high-frame-rate footage at approximately 33 tracking frames per second and interpolates camera poses back onto every original frame.
- Samples source RGB values along persistent feature tracks so reconstructed landmarks render as a colour point cloud.
- Continues to reject tracks that disagree with the dominant epipolar motion and performs a final multi-view geometry-consistency filter. This is geometric dynamic-object rejection, not semantic AI segmentation; large moving objects can still challenge the camera-motion consensus.

For performance comparison, use the same source clip and device for both runs. Record the clip FPS, tracking elapsed time, number of registered cameras, point count, and whether the camera path remains smooth during playback. The viewport should show one camera frustum following the playhead, not a frustum at every frame. Orbit/pan/zoom the point cloud, switch back to footage, reopen it, and verify the view transform is retained.

## Record results

For each run, record:

- Device model and Android version
- App version shown by the installed build
- Video resolution, frame rate, duration, and file size
- Selected reconstruction mode
- Whether playback and scrubbing worked
- Whether tracking completed, elapsed time, the last visible progress phase if it stalled, and the last PnP frame counter (if shown)
- Whether the camera path and point cloud looked stable
- Any crash, error message, or exported report

If the app crashes or tracking stalls, capture a bug report or Android logcat around the failure and attach the exported solve report and a short sample clip where possible.

## What CI does and does not prove

The API 27 compatibility workflow checks Android 8.1 runtime behavior using an x86 emulator (32-bit). The regular workflow checks Android 14 and builds the release APK for the configured ARM phone ABIs.

Neither emulator run proves performance or camera/decoder behavior on a particular physical phone. Physical-device validation remains required, especially for native library loading on ARM, sustained memory use, thermal throttling, and reconstruction quality.
