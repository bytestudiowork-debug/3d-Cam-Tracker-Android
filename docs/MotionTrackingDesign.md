# Motion Tracking Foundation

## Scope

The motion feature tracks manually selected points in 2D image coordinates. It does not estimate camera pose, reconstruct 3D structure, or modify camera-tracking state.

## Module boundaries

- `motion/model`: selected points, per-frame observations, and result summaries.
- `motion/api`: the frame-to-frame tracking contract.
- `motion/opencv`: the current sparse point-tracking implementation.
- `motion/integration`: the single entry point into the application's shared vision runtime.

The feature owns its point state and native matrix lifecycle. It does not call the camera reconstruction pipeline or depend on its ViewModel.

## Frame contract

1. Initialize with an 8-bit grayscale frame and one or more selected points in source-frame pixel coordinates.
2. Submit subsequent grayscale frames in increasing frame-index order and at the same dimensions.
3. Each result contains one observation for every selected point.
4. A point that cannot be followed is marked `LOST` and retains its last known position. It is not silently re-seeded at a different location.
5. The caller retains ownership of submitted frames. The tracking engine clones and releases only its own working frame.

## Current implementation

The first implementation uses sparse pyramidal optical flow for manually selected points. It is suitable as the tracking core for the upcoming selection overlay and timeline integration. Tracking confidence is currently a normalized patch-error indicator, not a calibrated probability.

## Next integration step

Connect the viewer's frame coordinate transform to manual point placement, render selected points and paths, then drive this API from the playback/frame source. Keep that UI and lifecycle work outside the camera reconstruction feature.
