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
- Select `PlanarTrackingVariant.OPENCV_ONLY` for LK/RANSAC tracking and local
  feature replenishment, or `PlanarTrackingVariant.OPENCV_COLMAP` to enable
  descriptor-based recovery when LK loses the surface.
- The COLMAP path extracts a bounded first-frame SIFT bank inside the selected
  polygon. On tracking loss, it extracts current-frame features, calls the
  existing COLMAP `FindBestMatchesBruteForce` implementation in batch mode,
  and estimates a reference-to-current homography with RANSAC.
- Reference descriptors and source coordinates remain immutable during a
  selection. Recovery is accepted only with mutual descriptor matches,
  sufficient RANSAC inliers, spatial coverage, plausible projected area, and
  bounded projected coordinates.

## Current limitations

- This is a planar-surface tracker, not a face/deformable-object tracker.
- COLMAP recovery is attempted only after LK/RANSAC loss; it is not yet a
  periodic drift-correction pass.
- Recovery currently searches the full frame for SIFT features, so the
  COLMAP variant is more computationally expensive when recovery is triggered.
- If descriptor matching or geometric validation fails, the tracker reports
  loss. It never accepts a weak or guessed transform.
- This core is not yet connected to the editor selection overlay, viewer timeline,
  or screen-replacement compositor.
- Tracking confidence is an inlier ratio, not a calibrated probability.

## Next engineering stages

1. Compile and run JVM tests in CI.
2. Add deterministic synthetic-frame instrumentation tests for translation,
   rotation, scale, perspective distortion, occlusion, and repeated textures.
3. Add deterministic native-matcher tests and synthetic tracking tests for
   occlusion, large displacement, and repeated textures.
4. Add periodic descriptor verification and optimize recovery search regions
   for older Android devices.
5. Connect manual point and polygon selection to the viewer's frame-coordinate
   transform without changing the camera or Motion Tracker pipelines.
6. Profile feature quotas and LK parameters on Android API 26/27 devices.
