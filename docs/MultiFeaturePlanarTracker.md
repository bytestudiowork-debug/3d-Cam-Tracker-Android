# Multi-Feature Planar Tracker

## Branch isolation

This implementation lives in `com.trackstudio.app.planar` on
`feature/multi-feature-planar-tracker`. It is independent of the existing
`motion` package. Do not edit or replace `MotionTrackingEngine`,
`OpenCvMotionTrackingEngine`, its POINT/CIRCLE modes, or the shared motion
integration while developing this feature.

## Current engine contract

- Input frames are same-sized, 8-bit grayscale OpenCV `Mat` instances.
- Initialize with a polygon ROI and optionally manually selected seed points.
- If fewer than the configured minimum number of features are available,
  initialization fails with a clear error instead of starting a weak track.
- Track with pyramidal Lucas-Kanade optical flow.
- Verify candidates with forward/backward optical flow consistency.
- Estimate a frame-to-frame homography with RANSAC using distributed inlier points.
- Validate the projected polygon for finite coordinates, plausible area change,
  and bounded distance outside the frame.
- Replenish missing features with corner detection constrained to the newly
  projected polygon.
- A failed estimate reports `tracked=false`; it never publishes an unverified
  surface transform.

## Important limitations in this first core

- This is a planar-surface tracker, not a face/deformable-object tracker.
- Automatic replacement currently detects new corners in the current polygon.
  It does not yet perform descriptor-based long-range reacquisition against an
  immutable first-frame appearance model.
- If the inlier set falls below the configured minimum, the tracker reports loss
  and requires reinitialization. It does not silently guess the surface location.
- This core is not yet connected to the editor selection overlay, viewer timeline,
  or screen-replacement compositor.
- Tracking confidence is an inlier ratio, not a calibrated probability.

## Next engineering stages

1. Compile and run JVM tests in CI.
2. Add deterministic synthetic-frame instrumentation tests for translation,
   rotation, scale, perspective distortion, occlusion, and repeated textures.
3. Add reference-descriptor-assisted reacquisition with strict geometric checks.
4. Connect manual point and polygon selection to the viewer's frame-coordinate
   transform without changing the camera or Motion Tracker pipelines.
5. Profile feature quotas and LK parameters on Android API 26/27 devices.
