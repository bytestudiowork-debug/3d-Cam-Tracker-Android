# How the reference camera solver works

*Recovered from a stripped arm64 native library and the associated decompiled Android application.*

The 3D camera tracker is implemented in one stripped native library behind thirteen JNI methods. This document records what it accepts, computes, returns, and where it is likely to hurt on a phone with 2 GB of RAM.

## Method and evidence

The library has no symbol table, but retains dynamic symbols, C++ RTTI names for lambdas passed to its parallel helper, .eh_frame unwind tables, and assertion strings that name source files. Together these expose 1,828 function boundaries, the JNI surface, and class and method names. Where a function's meaning is not explicit in the binary, the interpretation is marked as inference.

- **File:** ELF64 AArch64, 1.80 MB, stripped
- **Toolchain:** Android clang 20.0.0, LLD 20, LTO
- **OpenCV:** 4.10.0, prefab module opencv_jni_shared
- **Source hint:** CameraSolve/CameraTrackBuilder.cpp
- **JNI version:** abiVersion() returns 4

> **What is inference**
> Anything about what a function means rather than what it calls is inference. The call graph, constants, JNI signatures and return layouts are read directly out of the binary and the decompiled Kotlin.

## The JNI contract

Every entry point lives on `com.tracket.editor.camerasolve.JvmCameraSolveBridge`. The handle is a raw pointer to a 616-byte session object; the Kotlin side wraps it in an AutoCloseable session wrapper that calls `release` on close.

1. **abiVersion()**: No arguments. Returns 4 in this build. (int)
2. **create(int a, int b, double c, double d, double e, boolean f, boolean g, boolean h, boolean i)**: Allocates the solve session. a = proxy max dimension (must be >= 64), b = a height cap (must be >= 50), c = initial focal in pixels (0 = unknown), d and e = two solver scalars the Kotlin side sends as -1, f..i = four option flags. (long handle, 0 on failure)
3. **pushFrame(long h, byte[] bgra, int w, int ht, int stride, byte[] mask, int mw, int mh, int mstride)**: One decoded frame plus an optional mask. The buffer is BGRA, not grey: stride must be >= 4*w and the array length >= stride*ht. (CameraSolveStatus code)
4. **solve(long h)**: Runs the whole reconstruction on the frames pushed so far. Synchronous and uninterruptible. (CameraSolveStatus code)
5. **summary(long h, int[] out, double[] out2)**: Cheap status read. Fills 7 ints and 6 doubles; returns NOT_SOLVED if nothing has been solved yet. (int status)
6. **frames(long h)**: Per-frame camera poses, 17 doubles per frame. (double[])
7. **segments(long h)**: Motion segments, 9 doubles each. (double[])
8. **points(long h)**: Sparse point cloud, 9 doubles per point. (double[])
9. **objects(long h)**: Per-object tracks with their own pose lists, variable-length blocks. (double[])
10. **frameTracks(long h, int frameIndex)**: Track ids and 2D positions observed in one frame, 3 floats each. (float[])
11. **progress(long h)**: Returns the float at session+0x25c. Nothing in the library ever writes that field, so it is always 0. (float)
12. **cancel(long h)**: Sets a byte flag at session+0x258. (void)
13. **release(long h)**: Destroys the session and its tracker. (void)

## Session object

Decoded from the constructor, destructor and field accesses in `pushFrame`, `solve` and `summary`. The 48-byte parameter block is copied in verbatim at offset 0.

```
+0x000  int      proxy max dimension   (create arg a, validated >= 64)
+0x004  int      height cap            (create arg b, validated >= 50)
+0x008  double   initial focal, px     (create arg c; 0 = estimate)
+0x010  double   solver scalar 1       (create arg d, Kotlin sends -1)
+0x018  double   solver scalar 2       (create arg e, Kotlin sends -1)
+0x020  int[4]   option flags          (create args f..i, stored as ints)
+0x030  int[2]   proxy width, height   (filled on the first pushFrame)
+0x038  void*    CameraTrackBuilder    (808 bytes, lazily built)
+0x040  ...      SolveResult           (first int is the solve status)
+0x238  byte     result-dirty flag
+0x240  ...      vector of per-frame records
+0x258  byte     cancel flag           (atomic store, atomic load)
+0x25c  float    progress              (never written)
+0x260  double   accumulated ingest ms
+0x268  end of allocation
```

> **Two create arguments do nothing**
> The proxy scale is computed as `min(1, argA / max(frameWidth, frameHeight))`, so argA is a maximum dimension. ArgB is validated at 50 or more and then never read again on the paths traced here. Kotlin passes quality pairs of 640/400, 960/800 or 1920/800, so the second number looks like an intended height cap that was never wired up: a 1920x1080 video at HIGH quality is tracked at full 1920x1080.

## What pushFrame does

1. Checks the arrays with GetArrayLength: rowStride*height must fit the byte array, and if a mask is present mstride*height must fit its own array.
2. Pins both arrays with GetByteArrayElements, passes raw pointers to the native worker, and releases them with JNI_ABORT so nothing is copied back.
3. On the first frame, derives the proxy size from the maximum dimension and allocates an 808-byte CameraTrackBuilder for it.
4. Wraps the BGRA bytes in a cv::Mat (CV_8UC4, given stride), runs `cvtColor(COLOR_BGRA2GRAY)`, then `cv::resize` with INTER_AREA down to the proxy size.
5. If a mask was passed: wraps it as CV_8U, resizes it, builds an elliptical structuring element about 1 percent of the proxy diagonal, and dilates the mask before use.
6. Runs the tracker step: `buildOpticalFlowPyramid` plus `calcOpticalFlowPyrLK` for existing points, `findFundamentalMat` to throw out points that moved against the dominant model, and reseeding when tracks fall below the target.
7. Adds elapsed milliseconds to session+0x260 and returns 0, or 1 for bad arguments, or 3 if an exception was caught.

## What solve does

1. Builds a SolveOptions structure on the stack. The focal is copied in only when the create argument was positive, which is how AUTO lens mode reaches the solver as "estimate it".
2. Calls `solveShotWithMotion` with the TrackTable held inside the tracker at builder+0x148.
3. Reads the cancel byte. If it was set while the solve ran, the whole result is thrown away and CANCELLED is returned.
4. Runs a second pass that turns the keyframe-only result into a pose for every frame, then stores the result at session+0x40.
5. Returns 4 (NOT_SOLVED) when the stored result has no valid flag, otherwise 0 (OK).

```
SolveOptions, as assembled in the solve() JNI frame (offset: value)
  0x00  focal px        <- session focal, only when > 0
  0x08  double          <- create arg d (Kotlin sends -1)
  0x10  double          <- create arg e (Kotlin sends -1)
  0x20  bool            <- create flag f
  0x38  0.04            0x40  12 (int)     0x48  1.5
  0x5a  bool            <- create flag g
  0x78  0.0078125       0x98  1.15          0xa8  1.5
  0xac  30 (int)        0xd0  0.02          0xd8  0.02
  0xe0  bool            <- create flag h
  0x114 3 (int)         0x120 10 (int)      0x130 256 (short)
  0x134 6 (int)         0x138 0.15
  0x150 1e9  0x158 1e9
  0x194 4 (int)         0x1b0 1.0           0x1d8 0.5   0x200 4.0
```

The names are unknown; the values are exact.

## Return buffers

All of these are flat double arrays; Kotlin re-chunks them by fixed stride. The layouts below are read from the reader code, so the field order is certain even where the meaning of a field is inferred.

```
frames(): 17 doubles per frame
  [0]  flag A          1.0 when set, 0.0 otherwise
  [1]  flag B          1.0 when set, 0.0 otherwise
  [2]  int             frame index or keyframe index
  [3]  int             count (tracks used for this frame)
  [4]  double          focal length used for this frame
  [5..13]  double[9]   3x3 rotation, row-major
  [14..16] double[3]   translation

segments(): 9 doubles per segment
  [0] int startFrame   [1] int endFrame   [2] int motion class
  [3] int flag         [4..8] five doubles (segment scale / rotation terms)
```

```
points(): 9 doubles per point
  [0] [1] [2]   read back as ints (id and two integer fields)
  [3] [4] [5]   doubles (x, y, z)
  [6]           double (confidence / weight)
  [7]           read back as an int
  [8]           double
```

```
objects(): variable length, doubles throughout
  [0]                      int objectCount
  then, per object, a 6-double header:
    int a, int b, int nFrames, (unused), int nSegments, double flag
  then nFrames x 13 doubles:  flag, 3x3 rotation, 3 translation
  then nSegments x 9 doubles: the segment block
```

`frameTracks(handle, index)` returns three floats per track: the track id (cast back to int in Kotlin), then x and y in proxy pixels. `summary` fills seven ints (track count, a state field, the number of 40-byte frame records, the number of 56-byte pose records, the motion class, proxy width, proxy height) and six doubles (two state scalars, one more scalar, and the accumulated ingest time in slot 4).

## Inside the solver

The RTTI strings name the classes: `tracket::camerasolve::Solver`, `NativeBundle`, `TrackTable`, `SolveResult`, `SolveOptions`, `CameraTrackBuilder`, a `Background<T>` wrapper around std::async, and a free function `judgeTracks`. Each of them instantiates a template `forEachIndex(bool, int, lambda, int)` that funnels into `cv::parallel_for_` through a `ParallelLoopBodyLambdaWrapper`.

1. **Solver::registerFrame(int, bool, int)**: Adds one frame to the reconstruction: PnP against existing 3D points, or seeds it as a new keyframe. The bool is the "force" or "keyframe" switch, the second int a reference frame.
2. **Solver::triangulateTracks(std::vector<int> const&, double)**: Triangulates the listed tracks with a per-point threshold. Uses cv::SVD::compute per point, parallelised through forEachIndex.
3. **Solver::registerRemainingFrames()**: After the keyframe chain is solved, every remaining frame is registered by PnP so the result covers the whole shot.
4. **Solver::densifyFromAllFrames()**: Second pass over all frames to add tracks that were not used by the keyframe solve.
5. **Solver::solveFull()**: The top-level driver: initial pair, chain, triangulation, bundle adjustment, focal refinement, track judging.
6. **NativeBundle::buildSystem()**: Assembles the normal equations for the current State. No arguments: everything it needs is a member.
7. **NativeBundle::solveStep(double, State&)**: One damped Gauss-Newton / Levenberg-Marquardt step. Three lambda instantiations exist, so the step is split into three parallel loops.
8. **NativeBundle::totalCost(State const&)**: Sum of squared reprojection error for a candidate State; used to accept or reject a step.
9. **judgeTracks(TrackTable const&, SolveResult const&, std::vector<bool> const&, SolveOptions const&, int, bool, bool)**: Classifies tracks as usable or not after the solve: reprojection error against a dynamic threshold derived from the error distribution.
10. **CameraTrackBuilder::seed(cv::Mat const&, cv::Mat const&)**: Feature seeding on a frame and mask; the front end that produces the TrackTable the solver consumes.

```
solve()
  +-- solveShotWithMotion(TrackTable&, SolveOptions&)      [0x4c060, 21 KB]
        +-- Solver::solveFull()                            [0x51700, 22 KB]
        |     +-- pick the initial pair
        |     |     +-- common tracks >= 60                [0x71758]
        |     |     +-- findEssentialMat(USAC_MAGSAC, 2000 iters, 0.999)
        |     |     +-- findHomography(same mask settings)
        |     |     +-- recoverPose  -> need >= 30 inliers
        |     |     +-- planarity = homographyInliers / essentialInliers
        |     +-- register keyframes by PnP                [0x76bf8]
        |     |     +-- solvePnPRansac -> Rodrigues -> solvePnPRefineLM
        |     +-- triangulate                              [0x4a200, SVD]
        |     +-- bundle adjust                            [0x604d4 -> 0x5bcd0]
        |     |     +-- NativeBundle::buildSystem()
        |     |     +-- NativeBundle::solveStep(lambda, State&)  (LM)
        |     |     +-- NativeBundle::totalCost(State const&)
        |     +-- refine focal (bounded; keeps the prior on a bound hit)
        |     +-- judgeTracks(trackTable, result, mask, options, ...)
        +-- retry once with different options if nothing settled
  +-- registerRemainingFrames / densifyFromAllFrames        [0x465f8]
  +-- store SolveResult at session+0x40
```

Evidence per stage, from the disassembly: `findEssentialMat`, `findHomography`, `recoverPose` and `countNonZero` appear in exactly one function; `solvePnPRansac` in one and `solvePnPRefineLM` in another; `cv::SVD::compute` in the triangulation helper; `cv::solve` in the normal-equation builder and the step solver; `cv::eigen` in the matrix utilities. The failure strings sit in the same functions: "too few frames", "shot too short", "no initial pair with enough parallax", "too few keyframes registered", "rotation-only chain failed", "focal refinement hit its bound; kept the prior", "no settled solve to start from".

```
// NativeBundle, inferred from the RTTI signatures and the code shape
buildSystem():                       // no arguments, uses this->state
    H = zeros(nParams, nParams)      // cv::Mat, double
    b = zeros(nParams, 1)
    forEachIndex(parallel, nObservations):   // -> cv::parallel_for_
        J, r = linearise(camera, point, observation)
        atomicAdd(H, J^T J); atomicAdd(b, J^T r)
    solve(H, b, delta)               // cv::solve, dense

solveStep(lambda, State&):           // one Levenberg-Marquardt step
    buildSystem()
    H += lambda * diag(H)
    solve(H, b, delta)
    candidate = state + delta
    if totalCost(candidate) < totalCost(state): accept; lambda /= 3
    else: reject; lambda *= 10

totalCost(State const&):             // parallel over observations
    sum of squared reprojection residuals
```

> **Two solver functions are unreachable**
> A 9 KB function at 0x3e8d8 (cv::Mat::zeros, cv::solve, a parallel loop) and a 4 KB one at 0x40cbc (cv::solve) have no caller and no relocation pointing at them. They are compiled-in variants of the normal-equation builder and the step solver that nothing calls: dead weight in the binary, and a warning that the file was built from more than one version of the solver.

## Initial pair and frame registration

The first two frames are chosen by brute force over track pairs and tested with robust OpenCV estimators.

```
// one PnP registration, from the disassembly of 0x76bf8
common = intersect(tracks(frameA), tracks(frameB))
if common.size < 60: mark frame invalid; return
K  = [[f, 0, cx], [0, f, cy], [0, 0, 1]]      // f from the state, cx/cy fixed
D  = empty                                      // no distortion model
ok = solvePnPRansac(objPts, imgPts, K, D,
                    rvec, tvec, useExtrinsicGuess=false,
                    iterations, reprojErr, confidence, inliers)
if !ok: return
Rodrigues(rvec, R)
solvePnPRefineLM(objPts, imgPts, K, D, rvec, tvec)
store 0x70-byte pose record at frames[index]
mark frame registered
```

Both the essential matrix and the homography use USAC_MAGSAC with 2000 iterations and 0.999 confidence; the relative pose needs at least 30 inliers on top of the 60 common tracks. The ratio of homography inliers to essential inliers is stored per frame and is what separates FULL_6DOF from ROTATION_ONLY: when a plane explains as much as the essential matrix, the solver degrades to a rotation-only chain instead of trusting a bad baseline.

## Intrinsics and distortion

The intrinsics live in one small structure at state+0x1f8: focal, principal point x, principal point y, and a single radial coefficient. The camera matrix handed to OpenCV is built from it as a 3x3 with one shared focal:

```
K = [[f, 0, cx],
     [0, f, cy],
     [0, 0, 1]]      // f = one focal for both axes, refined during the solve
```

Track coordinates are stored normalised, not in pixels, and converted back to pixels only for the OpenCV calls. The conversion runs through one function that also applies a distortion model:

```
// 0x4a0c8, called for every observation before it reaches OpenCV
p = (px - cx, py - cy) / f          // normalise
if k1 == 0: return p                // this is the case in this build
repeat 8 times:                     // division-model inverse, unrolled
    r2 = p.x*p.x + p.y*p.y
    p /= (1 + k1*r2)
return p
```

> **The distortion path exists but is off**
> The division-model undistortion is fully implemented, unrolled over eight fixed-point iterations. Its coefficient is never written by any function in this build, so every frame is treated as a perfect pinhole. On a phone wide-angle lens that can be a major source of error: barrel distortion biases the reconstruction, and the solver may compensate by bending the camera path instead. There is no cv::undistort, no initUndistortRectifyMap, no projectPoints and no distortion coefficients in the PnP call.

Only one focal is estimated for the whole shot. The refinement is a bounded search; when it hits its bound the solver logs "focal refinement hit its bound; kept the prior" and keeps the earlier value, which is the right behaviour for a zooming clip and the wrong one for a clip with a real focal change.

## Pose representation and output

Internally a pose is a 3x3 rotation plus a 3-vector translation in a 112-byte record; a frame is identified by index, and the vector of those records is what the JNI `frames()` call flattens into 17 doubles. The rotation is row-major. Translation units are arbitrary: the first pair fixes the scale, so the path is up to scale only, as with any monocular solve.

1. **CameraSolveStatus**: OK 0, INVALID_ARGUMENT 1, CANCELLED 2, INTERNAL_ERROR 3, NOT_SOLVED 4. The same codes come back from create, pushFrame and solve.
2. **CameraSolveMotionClass**: UNSOLVED 0, FULL_6DOF 1, ROTATION_ONLY 2. One value for the whole result, plus one per segment.
3. **CameraTrackerQuality**: FAST 640x400, BALANCED 960x800, HIGH 1920x800, each with a Resolution hint for the proxy pipeline. Only the first number is used natively.
4. **CameraTrackerLens**: AUTO, 13, 24, 26, 35, 50, 77 and 120 mm. Converted in Kotlin to a focal in pixels with the 36 mm diagonal constant 43.2666, then passed as create argument c.

## The Kotlin side

Three layers: the editor ViewModel, a coroutine that orchestrates the solve, and a coroutine that feeds frames. The native session is created lazily inside the frame loop and shared through a holder object, so a cancel from the UI can find it under a lock.

```
EditorViewModel
  -> solve orchestrator coroutine
       -> native session wrapper -> JvmCameraSolveBridge.create / release
       -> frame loop coroutine
            -> frame channel (MediaCodec decode)
            -> gate: skip if (ts - lastPushed) < 30 000 us
            -> pushFrame(handle, bgra, w, h, stride, null, 0, 0, 0)
            -> per-frame overlay update
       -> session solve()
                   -> summary / frames / segments / points / objects
                   -> result object
  -> overlay renderer draws on a Skia canvas
```

- **Frame gate:** a frame is pushed only if at least 30 000 microseconds have passed since the last pushed frame, so the tracker sees about 33 frames a second no matter what the decoder produces. There is no motion- or blur-based selection.
- **Progress:** computed in Kotlin from the frame timestamp against the clip range, clamped to 0..1, and used to move the player and the sheet. The native progress() call is never invoked.
- **Cancellation:** the ViewModel cancels the coroutine, then calls cancel(handle) under a lock. The native side only notices after solve() returns, so a long solve cannot be interrupted.
- **Results:** solve() returns, then the same call reads summary, frames, segments, points and objects and packs them into one result object. Track overlays for the current frame come from frameTracks(handle, index) on demand.
- **Rendering:** the overlay is drawn with Skia on a canvas, not OpenGL. The camera-solve UI layer owns the drawing, gesture handling and per-frame update; the frame view asks for one frame of tracks at a time.

## Performance on a 2 GB phone

The cost profile is unusual: the ingest path is careful, and the solve path is the opposite.

1. Everything is double precision. Every cv::Mat in the solver is CV_64F, so the normal equations and every temporary cost twice the memory bandwidth of a float build, on a device with 2 GB shared with the OS.
2. The bundle adjustment is dense. cv::solve on a full normal-equation matrix is cubic in the number of unknowns; a Schur complement over the point block would make it linear in points. This is almost certainly why the solve takes minutes rather than seconds.
3. Parallelism is coarse and shallow. Ten call sites go through cv::parallel_for_ over index ranges, and the top level runs one solve; there is no pipeline overlap between tracking and solving.
4. Per frame the cost is a full-frame BGRA to grey conversion, an INTER_AREA resize, an optional dilate, and a Lucas-Kanade pass over the pyramid. At HIGH quality the resize target is 1920x1080, so the conversion runs at source resolution and nothing is gained.
5. Allocation churn: cv::Mat temporaries per frame, push_back growth on the track vectors, and a std::function wrapper per parallel loop. On a 2 GB device that is a steady stream of page faults.
6. Cancellation is not observed inside the solve, and there is no frame cap, so a two-minute clip at 33 fps means 4,000 frames of tracks before the solve starts.

> **The one cheap win**
> The proxy scale already exists and is already correct: passing a smaller maximum dimension from Kotlin cuts ingest and tracking cost roughly in proportion to pixel count, with no native change at all.

## Rebuilding it better

The design is the standard monocular incremental structure-from-motion pipeline. That is a sound skeleton; the cost is in the choices around it.

1. **Feature front end:** detect on a fixed grid at a low resolution, track with pyramidal LK in both directions, and reject with a fundamental-matrix check as this implementation does. Keep mask support.
2. **Initial pair:** keep the MAGSAC essential matrix plus homography ratio. Add a parallax gate on the triangulation angle (a few degrees) instead of relying on inlier counts alone.
3. **Registration:** PnP RANSAC plus LM refinement is right. Add a local BA after every few registrations instead of one global solve at the end.
4. **Triangulation:** SVD per point is fine; the win is doing it in float and only for tracks that pass the parallax gate.
5. **Bundle adjustment:** replace the dense normal equations with a Schur complement on the point block, or use a sparse solver. This is the single largest change available.
6. **Distortion:** estimate one radial term jointly with the focal, or undistort the proxy frames once with a calibrated profile. The division model is already written; it just needs a coefficient.
7. **Scale drift:** a rotation-only fallback is already there. Add a gyroscope prior from the phone to keep rotation-only stretches honest.
8. **Interruption:** check the cancel flag inside the iteration loop, not after it, and cap the frame count.

> **What not to copy**
> Do not copy the double-precision dense solve, the unused height cap, the always-zero progress field, or the 1920-wide HIGH preset. Each of them is a cost with no matching benefit.

## Provenance and limitations

Read from an arm64-v8a native library (1,804,712 bytes) and the merged smali dump of the associated Android application. Function addresses are file offsets in the binary; the smali class names are R8-shrunk identifiers.

- **Functions recovered:** 1,828 from .eh_frame
- **Camera-solve JNI:** 13 entry points
- **Largest function:** 22 KB (solveFull)
- **Parallel loops:** 10 call sites, 2 wrappers
- **Precision:** double throughout

This document records reverse-engineering observations from the supplied binary and decompiled app. Field names marked as inference are not in the binary; addresses, constants, signatures and buffer layouts are presented as recovered evidence. Treat inferred semantics and performance explanations as hypotheses to validate when implementing a separate engine.
