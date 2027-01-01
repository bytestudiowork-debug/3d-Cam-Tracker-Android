package com.trackstudio.app.tracking

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import com.trackstudio.app.tracking.glomap.GlomapTrackFilter
import org.opencv.calib3d.Calib3d
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.MatOfPoint3f
import org.opencv.core.Point
import org.opencv.core.Point3
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import kotlin.math.ceil
import kotlin.math.hypot
import kotlin.math.min

/**
 * Lightweight incremental 3D camera solver with a Tracket Motion-style front end:
 * pyramidal LK tracks, essential-matrix initialization, PnP registration,
 * multi-view triangulation and bounded mobile landmark refinement.
 *
 * The map is in arbitrary scale and poses use Xcamera = R * Xworld + t.
 */
class TracketStyleCameraTrackingEngine(
    private val maxFeatures: Int = 900,
    private val flowWindow: Int = 19,
    private val pyramidLevels: Int = 2,
    private val proxyMaxDimension: Int = 960,
    private val frameSamplingStep: Int = 1
) : ReconstructionEngine {
    init {
        require(maxFeatures in 300..2400)
        require(flowWindow in 15..41 && flowWindow % 2 == 1)
        require(pyramidLevels in 1..5)
        require(proxyMaxDimension in 320..1920)
        require(frameSamplingStep in 1..8)
    }

    private data class Feature(val id: Int, val point: Point)
    private data class PnpCorrespondence(val point: Point3, val observation: Point)
    private data class Seed(
        val referenceFrame: Int,
        val frame: Int,
        val pose: CameraPose,
        val tracks: List<CameraFeatureTrack>,
        val triangulation: TriangulationResult
    )

    override suspend fun solve(
        frameCount: Int,
        cameraMatrix: Mat,
        frameProvider: suspend (Int) -> Mat?,
        onProgress: suspend (CameraTrackingProgress) -> Unit
    ): CameraTrackingResult = solveInternal(frameCount, cameraMatrix, frameProvider, onProgress)

    override suspend fun solveWithKnownCameraIntrinsics(
        frameCount: Int,
        cameraMatrix: Mat,
        frameProvider: suspend (Int) -> Mat?,
        onProgress: suspend (CameraTrackingProgress) -> Unit
    ): CameraTrackingResult = solveInternal(frameCount, cameraMatrix, frameProvider, onProgress)

    private suspend fun solveInternal(
        frameCount: Int,
        cameraMatrix: Mat,
        frameProvider: suspend (Int) -> Mat?,
        onProgress: suspend (CameraTrackingProgress) -> Unit
    ): CameraTrackingResult = withContext(Dispatchers.Default) {
        require(frameCount >= 3) { "Camera tracking needs at least three frames." }
        require(!cameraMatrix.empty() && cameraMatrix.rows() == 3 && cameraMatrix.cols() == 3) {
            "A valid 3x3 camera intrinsic matrix is required."
        }
        check(OpenCvRuntime.ensureLoaded()) { "OpenCV could not be initialized on this device." }

        val k = cameraMatrix.clone()
        val distortion = MatOfDouble()
        val featureBudget = CameraSolverResourcePolicy.featureBudget(
            requestedFeatures = maxFeatures,
            frameCount = frameCount,
            maxHeapBytes = Runtime.getRuntime().maxMemory()
        )
        val maxRetainedTracks = CameraSolverResourcePolicy.maxRetainedTracks(featureBudget)
        val sampleFrames = (0 until frameCount step frameSamplingStep).toMutableList().apply {
            val last = frameCount - 1
            if (last !in this) add(last)
            if (size < 3) { clear(); addAll(0 until frameCount) }
        }.sorted()
        val sampleFrameSet = sampleFrames.toHashSet()
        val tracks = linkedMapOf<Int, MutableList<CameraFeatureObservation>>()
        // Accumulate source-footage RGB samples for each persistent feature track.
        val trackColorSums = hashMapOf<Int, LongArray>()
        var colorPixelBuffer = ByteArray(0)
        val activeCounts = IntArray(frameCount)
        var active = emptyList<Feature>()
        var previous: Mat? = null
        var sourceWidth = 0
        var sourceHeight = 0
        var nextId = 0

        try {
            for (frame in 0 until frameCount) {
                currentCoroutineContext().ensureActive()
                val source = frameProvider(frame)
                    ?: error("Unable to decode frame ${frame + 1}.")
                if (frame !in sampleFrameSet) {
                    source.release()
                    onProgress(
                        CameraTrackingProgress(
                            frame + 1, frameCount, "Sampling video · optical-flow frame gate",
                            0.42f * (frame + 1) / frameCount, frame + 1, frameCount
                        )
                    )
                    continue
                }
                if (frame == 0) {
                    sourceWidth = source.cols()
                    sourceHeight = source.rows()
                }
                require(source.cols() == sourceWidth && source.rows() == sourceHeight) {
                    "Tracking frame dimensions changed during reconstruction."
                }
                val gray = try { gray(source) } catch (failure: Throwable) { source.release(); throw failure }
                val coordinateScaleX = sourceWidth.toDouble() / gray.cols().coerceAtLeast(1)
                val coordinateScaleY = sourceHeight.toDouble() / gray.rows().coerceAtLeast(1)
                try {
                    if (frame == 0) {
                        active = detect(gray, emptyList(), featureBudget).map { point ->
                            val id = nextId++
                            tracks[id] = mutableListOf(CameraFeatureObservation(0, point.x * coordinateScaleX, point.y * coordinateScaleY, id))
                            Feature(id, point)
                        }
                        require(active.size >= 80) {
                            "Not enough visual features were found in the first frame."
                        }
                    } else {
                        active = follow(previous!!, gray, active).onEach { feature ->
                            tracks[feature.id]?.add(
                                CameraFeatureObservation(frame, feature.point.x * coordinateScaleX, feature.point.y * coordinateScaleY, feature.id)
                            )
                        }
                        if (active.size < featureBudget * 0.55) {
                            val additions = detect(gray, active, featureBudget - active.size)
                            active = active + additions.map { point ->
                                val id = nextId++
                                tracks[id] = mutableListOf(CameraFeatureObservation(frame, point.x * coordinateScaleX, point.y * coordinateScaleY, id))
                                Feature(id, point)
                            }
                        }
                    }
                    // Drop dead one-frame detections and cap historical track storage.
                    // Active IDs are never evicted; among inactive tracks, longer tracks survive.
                    val activeIds = active.mapTo(hashSetOf()) { it.id }
                    val inactiveSingletonIds = tracks.asSequence()
                        .filter { (id, observations) -> id !in activeIds && observations.size < 2 }
                        .map { it.key }
                        .toList()
                    inactiveSingletonIds.forEach(tracks::remove)
                    if (tracks.size > maxRetainedTracks) {
                        val excess = tracks.size - maxRetainedTracks
                        val evictedIds = tracks.entries.asSequence()
                            .filter { it.key !in activeIds }
                            .sortedBy { it.value.size }
                            .take(excess)
                            .map { it.key }
                            .toList()
                        evictedIds.forEach(tracks::remove)
                    }
                    val requiredColorBytes = (source.total() * source.channels()).toInt()
                    if (colorPixelBuffer.size != requiredColorBytes) colorPixelBuffer = ByteArray(requiredColorBytes)
                    accumulateFeatureColors(source, active, coordinateScaleX, coordinateScaleY, trackColorSums, colorPixelBuffer)
                    activeCounts[frame] = active.size
                    onProgress(
                        CameraTrackingProgress(
                            frame + 1, frameCount, "Tracking features · pyramidal Lucas–Kanade",
                            0.42f * (frame + 1) / frameCount, frame + 1, frameCount
                        )
                    )
                } finally {
                    source.release()
                    previous?.release()
                    previous = gray
                }
            }

            val allTracks = tracks.mapNotNull { (id, observations) ->
                if (observations.size >= 2) CameraFeatureTrack(id, observations.toList()) else null
            }
            val seed = findSeed(allTracks, frameCount, sampleFrames, k, sourceWidth, sourceHeight)
                ?: error("Could not initialize a reliable 3D camera map. Use textured footage with sideways camera movement.")

            val poses = arrayOfNulls<CameraPose>(frameCount)
            poses[seed.referenceFrame] = CameraPose(
                seed.referenceFrame, identity(), doubleArrayOf(0.0, 0.0, 0.0), CameraPoseStatus.REFERENCE
            )
            poses[seed.frame] = seed.pose
            val mapByTrack = seed.triangulation.landmarks.associateBy { it.trackId }
            // Build the frame-to-landmark correspondence index once. The previous nested
            // frame -> track -> observation scan repeatedly walked every track history for
            // every frame, making registration approach O(frames * tracks * trackLength).
            val pnpObservationsByFrame = Array(frameCount) { mutableListOf<PnpCorrespondence>() }
            for (track in seed.tracks) {
                val point = mapByTrack[track.id]?.position ?: continue
                for (observation in track.observations) {
                    if (observation.frameIndex in 0 until frameCount) {
                        pnpObservationsByFrame[observation.frameIndex] += PnpCorrespondence(
                            point, Point(observation.x, observation.y)
                        )
                    }
                }
            }

            for ((sampleIndex, frame) in sampleFrames.withIndex()) {
                currentCoroutineContext().ensureActive()
                if (frame != seed.referenceFrame && frame != seed.frame) {
                    onProgress(
                        CameraTrackingProgress(
                            frame + 1, frameCount,
                            "Registering camera ${sampleIndex + 1}/${sampleFrames.size} · PnP RANSAC",
                            0.42f + 0.36f * sampleIndex / sampleFrames.size, sampleIndex + 1, sampleFrames.size
                        )
                    )
                    poses[frame] = registerPnp(frame, pnpObservationsByFrame[frame], k, distortion)
                }
                onProgress(
                    CameraTrackingProgress(
                        frame + 1, frameCount, "Registering cameras · PnP RANSAC",
                        0.42f + 0.36f * (sampleIndex + 1) / sampleFrames.size, sampleIndex + 1, sampleFrames.size
                    )
                )
            }

            val registered = poses.filterNotNull()
            require(registered.size >= 2) {
                "The initial map was created, but too few camera frames could be registered."
            }
            onProgress(
                CameraTrackingProgress(
                    frameCount, frameCount, "Triangulating 3D landmarks",
                    0.79f, frameCount, frameCount
                )
            )
            val triangulated = SfMTriangulator.triangulate(
                allTracks, registered, k, 4.0, 1.5, 0.65
            )
            onProgress(
                CameraTrackingProgress(
                    frameCount, frameCount,
                    "Refining ${triangulated.landmarks.size} 3D landmarks",
                    0.86f, frameCount, frameCount
                )
            )
            val landmarkOnlyRefined = MobileBundleAdjuster.optimizeLandmarks(
                triangulated.inlierTracks, triangulated.landmarks, registered, k
            )
            onProgress(
                CameraTrackingProgress(
                    frameCount, frameCount, "Joint camera and landmark refinement",
                    0.92f, frameCount, frameCount
                )
            )
            // The native joint BA allocates several observation-sized buffers and solver
            // workspaces at once. On API 27 devices with a small app heap this can cause
            // Android to kill the whole process (which looks like a sudden return home).
            // Keep the camera path and triangulated map, but skip this optional refinement
            // when the heap/scene size is outside a conservative mobile budget.
            val jointObservationCount = triangulated.inlierTracks.sumOf { it.observations.size }
            val maxHeapBytes = Runtime.getRuntime().maxMemory()
            val jointBudgetAllowsRun =
                maxHeapBytes >= 320L * 1024L * 1024L &&
                    frameCount <= 180 &&
                    landmarkOnlyRefined.size <= 2_500 &&
                    jointObservationCount <= 30_000
            val joint = if (jointBudgetAllowsRun) {
                runJointBundleAdjustment(
                    triangulated.inlierTracks, landmarkOnlyRefined, registered, k,
                    grayWidth = sourceWidth,
                    grayHeight = sourceHeight
                )
            } else {
                null
            }
            onProgress(
                CameraTrackingProgress(
                    frameCount, frameCount, "Finalizing reconstruction",
                    0.985f, frameCount, frameCount
                )
            )
            val refined = joint?.first ?: landmarkOnlyRefined
            if (joint != null) {
                val solvedPoses = joint.second
                solvedPoses.forEach { (frame, pose) -> poses[frame] = pose }
            }
            // Run a final geometry-consistency pass against the refined camera poses and
            // landmarks. This removes observations that no longer agree with the solved
            // static-scene model (including many independently moving-object tracks).
            // Keep a conservative support floor so a difficult clip falls back to the
            // pre-filter reconstruction instead of losing its map.
            val finalPoses = poses.filterNotNull()
            val finalCenters = finalPoses.associate {
                it.frameIndex to CameraPoseGeometry.cameraCenterWorld(it)
            }
            val finalRotations = finalPoses.associate { it.frameIndex to it.rotation.copyOf() }
            val finalPoints = refined.associate { landmark ->
                landmark.trackId to doubleArrayOf(
                    landmark.position.x, landmark.position.y, landmark.position.z
                )
            }
            val finalIntrinsics = joint?.third?.intrinsics ?: CameraIntrinsics(
                k.get(0, 0)?.firstOrNull() ?: Double.NaN,
                k.get(0, 1)?.firstOrNull() ?: 0.0,
                k.get(0, 2)?.firstOrNull() ?: Double.NaN,
                k.get(1, 1)?.firstOrNull() ?: Double.NaN,
                k.get(1, 2)?.firstOrNull() ?: Double.NaN
            )
            val preFilterTracks = triangulated.inlierTracks
            val candidateFinalTracks = if (
                finalPoses.size >= 3 && finalIntrinsics.fx.isFinite() &&
                finalIntrinsics.fx > 0.0 && finalIntrinsics.fy.isFinite() &&
                finalIntrinsics.fy > 0.0
            ) {
                runCatching {
                    GlomapTrackFilter.filterAfterBundleAdjustment(
                        preFilterTracks, finalCenters, finalRotations, finalPoints, finalIntrinsics
                    ).filter { it.observations.size >= 2 }
                }.getOrDefault(preFilterTracks)
            } else {
                preFilterTracks
            }
            val originalObservationSupport = preFilterTracks.sumOf { it.observations.size }
            val candidateObservationSupport = candidateFinalTracks.sumOf { it.observations.size }
            val minimumTrackSupport = maxOf(20, ceil(preFilterTracks.size * 0.25).toInt())
            val minimumObservationSupport = maxOf(40, ceil(originalObservationSupport * 0.35).toInt())
            val finalTracks = if (
                candidateFinalTracks.size >= minimumTrackSupport &&
                candidateObservationSupport >= minimumObservationSupport
            ) candidateFinalTracks else preFilterTracks
            val finalTrackIds = finalTracks.mapTo(hashSetOf()) { it.id }
            val finalLandmarks = refined.filter { it.trackId in finalTrackIds }.map { landmark ->
                val sums = trackColorSums[landmark.trackId]
                val argb = if (sums != null && sums[3] > 0L) {
                    val red = (sums[0] / sums[3]).toInt().coerceIn(0, 255)
                    val green = (sums[1] / sums[3]).toInt().coerceIn(0, 255)
                    val blue = (sums[2] / sums[3]).toInt().coerceIn(0, 255)
                    (0xFF shl 24) or (red shl 16) or (green shl 8) or blue
                } else 0xFFBBD7FF.toInt()
                landmark.copy(colorArgb = argb)
            }
            val inlierObservations = finalTracks.sumOf { it.observations.size }
            val observationCount = allTracks.sumOf { it.observations.size }
            val matches = (observationCount - allTracks.size).coerceAtLeast(0)
            val registeredIds = registered.mapTo(hashSetOf()) { it.frameIndex }
            // Count track visibility in one pass. The former frame -> track -> observation
            // scan revisited every observation for every frame and could dominate finalization
            // on long clips after the PnP stage had already reached 78%.
            val visibleTrackCounts = IntArray(frameCount)
            for (track in allTracks) {
                for (observation in track.observations) {
                    val frame = observation.frameIndex
                    if (frame in 0 until frameCount) visibleTrackCounts[frame]++
                }
            }
            val registeredTrackCounts = IntArray(frameCount)
            for (track in finalTracks) {
                for (observation in track.observations) {
                    val frame = observation.frameIndex
                    if (frame in registeredIds) registeredTrackCounts[frame]++
                }
            }
            val outputPoses = interpolatePoseTimeline(poses, frameCount)
            val interpolatedIds = outputPoses.filter { it.status == CameraPoseStatus.INTERPOLATED }
                .mapTo(hashSetOf()) { it.frameIndex }
            val diagnostics = (0 until frameCount).map { frame ->
                FrameTrackingDiagnostic(
                    frame, activeCounts[frame], visibleTrackCounts[frame],
                    registeredTrackCounts[frame],
                    when {
                        frame == seed.referenceFrame -> "Reference frame · initial pair"
                        frame == seed.frame -> "Initial pair · essential matrix"
                        frame in registeredIds -> "PnP registered"
                        frame in interpolatedIds -> "Interpolated camera pose"
                        else -> "Unregistered"
                    }
                )
            }
            onProgress(CameraTrackingProgress(frameCount, frameCount, "Camera solve complete", 1f, frameCount, frameCount))

            CameraTrackingResult(
                poses = outputPoses,
                diagnostics = diagnostics,
                processedFrames = frameCount,
                solvedFramePairs = (registered.size - 1).coerceAtLeast(0),
                totalMatches = matches,
                totalInliers = inlierObservations,
                inlierRatio = if (observationCount == 0) 0.0 else inlierObservations.toDouble() / observationCount,
                isCameraMotionEstimated = registered.size >= 2,
                featureTracks = finalTracks,
                landmarks = finalLandmarks,
                triangulationStats = triangulated.stats.withFinalLandmarks(finalLandmarks),
                initialPairFrames = seed.referenceFrame to seed.frame,
                registeredCameraCount = registered.size,
                observationCameraIntrinsics = CameraIntrinsics(
                    k.get(0, 0)?.firstOrNull() ?: Double.NaN,
                    k.get(0, 1)?.firstOrNull() ?: 0.0,
                    k.get(0, 2)?.firstOrNull() ?: Double.NaN,
                    k.get(1, 1)?.firstOrNull() ?: Double.NaN,
                    k.get(1, 2)?.firstOrNull() ?: Double.NaN
                ),
                jointBundleAdjustmentApplied = joint != null,
                jointBundleAdjustmentInitialCost = joint?.third?.initialCost ?: Double.NaN,
                jointBundleAdjustmentFinalCost = joint?.third?.finalCost ?: Double.NaN,
                jointBundleAdjustmentIterations = joint?.third?.iterations ?: 0,
                jointBundleAdjustmentStatus = joint?.let { "Joint camera/landmark refinement accepted" }
                    ?: if (!jointBudgetAllowsRun) {
                        "Skipped to protect device memory; camera poses and triangulated landmarks retained"
                    } else {
                        "Skipped: insufficient local support or native solve rejected the refinement"
                    },
                jointBundleAdjustmentPositiveDepthRatio = joint?.third?.positiveDepthRatio ?: Double.NaN,
                jointBundleAdjustmentPrincipalPointRefinementEnabled =
                    joint?.third?.principalPointRefinementEnabled ?: false,
                refinedCameraIntrinsics = joint?.third?.intrinsics,
                overlayFeatureTracks = allTracks
            )
        } finally {
            previous?.release()
            k.release()
            distortion.release()
        }
    }

    /**
     * Jointly refines camera centers, rotations and 3D points. CameraPose stores
     * world-to-camera translation, while the native BA parameterization stores
     * camera centers in world coordinates; conversion is explicit in both directions.
     */
    private suspend fun runJointBundleAdjustment(
        tracks: List<CameraFeatureTrack>,
        landmarks: List<CameraLandmark>,
        poses: List<CameraPose>,
        cameraMatrix: Mat,
        grayWidth: Int,
        grayHeight: Int
    ): Triple<List<CameraLandmark>, Map<Int, CameraPose>, JointCameraBundleAdjuster.Result>? {
        if (grayWidth <= 0 || grayHeight <= 0 || poses.size < 3 || landmarks.size < 30) return null
        val centers = poses.associate { it.frameIndex to CameraPoseGeometry.cameraCenterWorld(it) }
        val rotations = poses.associate { it.frameIndex to it.rotation.copyOf() }
        val points = landmarks.associate { landmark ->
            landmark.trackId to doubleArrayOf(
                landmark.position.x, landmark.position.y, landmark.position.z
            )
        }
        val coroutineContext = currentCoroutineContext()
        val initialIntrinsics = CameraIntrinsics(
            fx = cameraMatrix.get(0, 0)?.firstOrNull() ?: return null,
            skew = cameraMatrix.get(0, 1)?.firstOrNull() ?: return null,
            cx = cameraMatrix.get(0, 2)?.firstOrNull() ?: return null,
            fy = cameraMatrix.get(1, 1)?.firstOrNull() ?: return null,
            cy = cameraMatrix.get(1, 2)?.firstOrNull() ?: return null
        )
        val optimizeFocalLength = FocalLengthRefinementPolicy.isObservable(
            poses = poses,
            landmarks = landmarks,
            tracks = tracks,
            imageWidth = grayWidth,
            imageHeight = grayHeight
        )
        val result = try {
            JointCameraBundleAdjuster().solve(
                frameCentersById = centers,
                rotationsByFrame = rotations,
                pointsByTrackId = points,
                tracks = tracks,
                cameraMatrix = cameraMatrix,
                imageWidth = grayWidth,
                imageHeight = grayHeight,
                maxIterations = 35,
                optimizeFocalLength = optimizeFocalLength,
                reprojectionLoss = JointCameraBundleAdjuster.ReprojectionLoss.HUBER,
                onIteration = { _, _ -> coroutineContext.ensureActive() }
            )
        } catch (_: UnsatisfiedLinkError) {
            null
        } catch (_: RuntimeException) {
            null
        } ?: return null

        if (result.finalCost > result.initialCost * 1.001 ||
            result.positiveDepthRatio < 0.95 ||
            (optimizeFocalLength &&
                !FocalLengthRefinementPolicy.isPlausible(initialIntrinsics, result.intrinsics))
        ) return null

        val refinedPoses = linkedMapOf<Int, CameraPose>()
        for (pose in poses) {
            val center = result.frameCentersById[pose.frameIndex] ?: continue
            val rotation = result.rotationsByFrame[pose.frameIndex] ?: continue
            // t = -R*C for Xcamera = R*Xworld + t.
            val translation = doubleArrayOf(
                -(rotation[0] * center[0] + rotation[1] * center[1] + rotation[2] * center[2]),
                -(rotation[3] * center[0] + rotation[4] * center[1] + rotation[5] * center[2]),
                -(rotation[6] * center[0] + rotation[7] * center[1] + rotation[8] * center[2])
            )
            refinedPoses[pose.frameIndex] = pose.copy(
                rotation = rotation,
                translation = translation
            )
        }
        val refinedLandmarks = landmarks.map { landmark ->
            val point = result.pointsByTrackId[landmark.trackId] ?: return@map landmark
            landmark.copy(position = Point3(point[0], point[1], point[2]))
        }
        return Triple(refinedLandmarks, refinedPoses, result)
    }

    private fun findSeed(
        tracks: List<CameraFeatureTrack>,
        frameCount: Int,
        sampleFrames: List<Int>,
        k: Mat,
        imageWidth: Int,
        imageHeight: Int
    ): Seed? {
        if (tracks.isEmpty() || frameCount < 3) return null
        val byFrame = tracks.associate { track ->
            track.id to track.observations.associateBy { it.frameIndex }
        }
        // Do not assume frame zero is sharp or useful. Try spatially separated
        // reference frames and longer baselines throughout the clip, keeping
        // the candidate count bounded for mobile devices.
        // Image sequences may have fewer frames and uneven camera movement.
        // Spread more anchors across the entire sequence and test longer baselines.
        val anchorIndices = InitialPairSelector.uniformFrameSamples(sampleFrames.size, minOf(12, sampleFrames.size))
        val offsets = listOf(1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
        val candidatePairs = linkedSetOf<Pair<Int, Int>>()
        for (anchorIndex in anchorIndices) {
            for (offset in offsets) {
                val targetIndex = anchorIndex + offset
                if (targetIndex < sampleFrames.size) {
                    candidatePairs += sampleFrames[anchorIndex] to sampleFrames[targetIndex]
                }
                if (candidatePairs.size >= 128) break
            }
            if (candidatePairs.size >= 128) break
        }
        val candidates = candidatePairs.mapNotNull { (referenceFrame, frame) ->
            val common = tracks.mapNotNull { track ->
                val a = byFrame[track.id]?.get(referenceFrame) ?: return@mapNotNull null
                val b = byFrame[track.id]?.get(frame) ?: return@mapNotNull null
                Triple(track, a, b)
            }
            if (common.size < 30) return@mapNotNull null
            val flow = common.map { (_, a, b) -> hypot(b.x - a.x, b.y - a.y) }.sorted()
            val median = flow[flow.size / 2]
            if (median < 0.5 || median > 260.0) return@mapNotNull null
            Triple(referenceFrame, frame, common) to (common.size * min(median, 55.0) / 55.0)
        }.sortedByDescending { it.second }

        var bestSeed: Seed? = null
        var bestSeedScore = Double.NEGATIVE_INFINITY
        for ((pair, _) in candidates.take(64)) {
            val (referenceFrame, frame, common) = pair
            val p0 = MatOfPoint2f()
            val p1 = MatOfPoint2f()
            val mask = Mat()
            val r = Mat()
            val t = Mat()
            var essential: Mat? = null
            try {
                p0.fromList(common.map { Point(it.second.x, it.second.y) })
                p1.fromList(common.map { Point(it.third.x, it.third.y) })
                essential = Calib3d.findEssentialMat(p0, p1, k, Calib3d.RANSAC, 0.999, 1.5, 1500)
                if (essential.empty()) continue
                val homographyMask = Mat()
                val fundamentalMask = Mat()
                var homography: Mat? = null
                var fundamental: Mat? = null
                val homographyInliers: Int
                val fundamentalInliers: Int
                try {
                    homography = Calib3d.findHomography(p0, p1, Calib3d.RANSAC, 3.5, homographyMask)
                    fundamental = Calib3d.findFundamentalMat(p0, p1, Calib3d.FM_RANSAC, 1.75, 0.99, fundamentalMask)
                    homographyInliers = countMask(homographyMask, common.size)
                    fundamentalInliers = countMask(fundamentalMask, common.size)
                } finally {
                    homographyMask.release()
                    fundamentalMask.release()
                    homography?.release()
                    fundamental?.release()
                }
                if (homographyInliers >= 30 && homographyInliers.toDouble() / common.size >= 0.97) continue
                val inlierCount = Calib3d.recoverPose(essential, p0, p1, k, r, t, mask)
                if (inlierCount < 30) continue
                if (fundamentalInliers >= 30 && inlierCount.toDouble() / fundamentalInliers < 0.35) continue
                val rotation = DoubleArray(9)
                val translation = DoubleArray(3)
                r.get(0, 0, rotation)
                t.get(0, 0, translation)
                val pose = CameraPose(frame, rotation, translation, CameraPoseStatus.RELATIVE_ESTIMATE)
                val inlierTracks = common.indices.mapNotNull { i ->
                    val value = if (mask.rows() == 1) mask.get(0, i) else mask.get(i, 0)
                    if (value?.firstOrNull()?.toInt() == 0) null else {
                        val (track, a, b) = common[i]
                        CameraFeatureTrack(track.id, listOf(
                            CameraFeatureObservation(referenceFrame, a.x, a.y, a.featureIndex),
                            CameraFeatureObservation(frame, b.x, b.y, b.featureIndex)
                        ))
                    }
                }
                val initial = SfMTriangulator.triangulate(
                    inlierTracks,
                    listOf(
                        CameraPose(referenceFrame, identity(), doubleArrayOf(0.0, 0.0, 0.0), CameraPoseStatus.REFERENCE),
                        pose
                    ),
                    k, 4.0, 1.5, 0.65
                )
                if (initial.landmarks.size >= 24 && imageWidth > 0 && imageHeight > 0) {
                    val seedTracks = initial.inlierTracks
                    val parallax = initial.landmarks.map { it.triangulationAngleDegrees }
                        .filter { it.isFinite() }.sorted()
                    val medianParallax = percentile(parallax, 0.50)
                    val upperQuartileParallax = percentile(parallax, 0.75)
                    val coverage = occupiedGridCells(
                        seedTracks.mapNotNull { track ->
                            track.observations.firstOrNull { it.frameIndex == referenceFrame }
                        }, imageWidth, imageHeight
                    )
                    val cheiralityRatio = seedTracks.size.toDouble() / inlierTracks.size.coerceAtLeast(1)
                    val translationNorm = kotlin.math.sqrt(translation.sumOf { it * it })
                    val forwardMotionRatio = if (translationNorm > 1e-12) {
                        kotlin.math.abs(translation[2]) / translationNorm
                    } else 1.0
                    val candidate = InitialPairCandidate(
                        firstFrame = referenceFrame, secondFrame = frame,
                        matchedCount = common.size, inlierCount = inlierCount,
                        coveredGridCells = coverage,
                        medianParallaxDegrees = medianParallax,
                        upperQuartileParallaxDegrees = upperQuartileParallax,
                        cheiralityRatio = cheiralityRatio,
                        homographyInlierRatio = homographyInliers.toDouble() /
                            fundamentalInliers.coerceAtLeast(inlierCount).coerceAtLeast(1),
                        forwardMotionRatio = forwardMotionRatio.coerceIn(0.0, 1.0),
                        essentialToFundamentalInlierRatio = inlierCount.toDouble() / fundamentalInliers.coerceAtLeast(1)
                    )
                    val evaluation = InitialPairSelector.evaluate(candidate, InitialPairPolicy(
                        minimumInliers = 30,
                        minimumInlierRatio = 0.15,
                        minimumCoveredGridCells = 3,
                        minimumMedianParallaxDegrees = 0.18,
                        minimumUpperQuartileParallaxDegrees = 0.65,
                        minimumCheiralityRatio = 0.45,
                        maximumForwardMotionRatio = 0.995,
                        minimumEssentialToFundamentalInlierRatio = 0.35,
                        planarDominanceRatio = 0.97
                    ))
                    if (evaluation.accepted && evaluation.score > bestSeedScore) {
                        val acceptedIds = seedTracks.mapTo(hashSetOf()) { it.id }
                        bestSeed = Seed(referenceFrame, frame, pose, tracks.filter { it.id in acceptedIds }, initial)
                        bestSeedScore = evaluation.score
                    }
                }
            } catch (_: Exception) {
                // Degenerate candidate: continue with the next independent baseline.
            } finally {
                p0.release()
                p1.release()
                mask.release()
                r.release()
                t.release()
                essential?.release()
            }
        }
        return bestSeed
    }

    private fun percentile(sorted: List<Double>, fraction: Double): Double {
        if (sorted.isEmpty()) return 0.0
        val index = (fraction * (sorted.size - 1)).toInt().coerceIn(0, sorted.lastIndex)
        return sorted[index]
    }

    private fun occupiedGridCells(
        observations: List<CameraFeatureObservation>,
        width: Int,
        height: Int
    ): Int {
        if (width <= 0 || height <= 0) return 0
        val cells = BooleanArray(16)
        observations.forEach { observation ->
            val x = (observation.x * 4.0 / width).toInt().coerceIn(0, 3)
            val y = (observation.y * 4.0 / height).toInt().coerceIn(0, 3)
            cells[y * 4 + x] = true
        }
        return cells.count { it }
    }

    private fun countMask(mask: Mat, expected: Int): Int {
        if (mask.empty() || mask.channels() != 1 || mask.total().toInt() != expected) return 0
        return (0 until expected).count { index ->
            val value = if (mask.rows() == 1) mask.get(0, index) else mask.get(index, 0)
            value?.firstOrNull()?.let { it != 0.0 } == true
        }
    }

    private fun registerPnp(
        frame: Int,
        correspondences: List<PnpCorrespondence>,
        k: Mat,
        distortion: MatOfDouble
    ): CameraPose? {
        if (correspondences.size < 8) return null
        // Bound RANSAC work on long clips. The detector is spatially distributed, and
        // deterministic even sampling preserves coverage while avoiding huge native inputs.
        val maximumCorrespondences = 600
        val selected = if (correspondences.size <= maximumCorrespondences) {
            correspondences
        } else {
            List(maximumCorrespondences) { index ->
                correspondences[index * (correspondences.size - 1) / (maximumCorrespondences - 1)]
            }
        }
        val objects = selected.map { it.point }
        val images = selected.map { it.observation }
        val objectMat = MatOfPoint3f()
        val imageMat = MatOfPoint2f()
        val rvec = Mat()
        val tvec = Mat()
        val inliers = Mat()
        try {
            objectMat.fromList(objects)
            imageMat.fromList(images)
            val ok = Calib3d.solvePnPRansac(
                objectMat, imageMat, k, distortion, rvec, tvec,
                false, 80, 4.0f, 0.995, inliers, Calib3d.SOLVEPNP_EPNP
            )
            val inlierCount = inliers.total().toInt()
            if (!ok || inlierCount < 8) return null
            val selectedObjects = mutableListOf<Point3>()
            val selectedImages = mutableListOf<Point>()
            for (i in 0 until inlierCount) {
                val coordinates = OpenCvMaskLayout.coordinates(
                    inliers.rows(), inliers.cols(), i, inlierCount
                ) ?: continue
                val index = inliers.get(coordinates.first, coordinates.second)
                    ?.firstOrNull()?.toInt() ?: continue
                if (index in objects.indices) {
                    selectedObjects += objects[index]
                    selectedImages += images[index]
                }
            }
            if (selectedObjects.size >= 8) {
                val obj = MatOfPoint3f()
                val img = MatOfPoint2f()
                try {
                    obj.fromList(selectedObjects)
                    img.fromList(selectedImages)
                    Calib3d.solvePnPRefineLM(obj, img, k, distortion, rvec, tvec)
                } finally {
                    obj.release()
                    img.release()
                }
            }
            val rotationMat = Mat()
            try {
                Calib3d.Rodrigues(rvec, rotationMat)
                val rotation = DoubleArray(9)
                val translation = DoubleArray(3)
                rotationMat.get(0, 0, rotation)
                tvec.get(0, 0, translation)
                if (rotation.any { !it.isFinite() } || translation.any { !it.isFinite() }) return null
                return CameraPose(frame, rotation, translation, CameraPoseStatus.PNP_REGISTERED)
            } finally {
                rotationMat.release()
            }
        } catch (_: Exception) {
            return null
        } finally {
            objectMat.release()
            imageMat.release()
            rvec.release()
            tvec.release()
            inliers.release()
        }
    }

    private fun follow(previous: Mat, current: Mat, features: List<Feature>): List<Feature> {
        if (features.isEmpty()) return emptyList()
        val input = MatOfPoint2f()
        val forward = MatOfPoint2f()
        val status = MatOfByte()
        val error = MatOfFloat()
        try {
            input.fromList(features.map { it.point })
            // The reference tracker uses one pyramidal LK pass followed by robust
            // epipolar consensus. Avoiding a second reverse LK pass nearly halves
            // the per-frame optical-flow work while retaining geometric rejection.
            val criteria = TermCriteria(TermCriteria.COUNT or TermCriteria.EPS, 20, 0.03)
            val window = Size(flowWindow.toDouble(), flowWindow.toDouble())
            Video.calcOpticalFlowPyrLK(previous, current, input, forward, status, error, window, pyramidLevels, criteria)
            val points = forward.toArray()
            val states = status.toArray()
            val errors = error.toArray()
            val valid = points.indices.filter { i ->
                i < states.size && states[i].toInt() != 0 && i < errors.size &&
                    errors[i].isFinite() && errors[i] < 35f &&
                    points[i].x >= 2 && points[i].y >= 2 &&
                    points[i].x < current.cols() - 2 && points[i].y < current.rows() - 2
            }
            if (valid.size < 8) return emptyList()
            val previousPoints = MatOfPoint2f()
            val currentPoints = MatOfPoint2f()
            val fundamentalMask = Mat()
            var fundamental: Mat? = null
            try {
                previousPoints.fromList(valid.map { features[it].point })
                currentPoints.fromList(valid.map { points[it] })
                fundamental = Calib3d.findFundamentalMat(
                    previousPoints, currentPoints, Calib3d.FM_RANSAC, 1.5, 0.99, fundamentalMask
                )
                if (fundamental.empty() || fundamentalMask.total().toInt() != valid.size) {
                    return valid.map { index -> Feature(features[index].id, points[index]) }
                }
                return valid.mapIndexedNotNull { index, original ->
                    val keep = if (fundamentalMask.rows() == 1) fundamentalMask.get(0, index)
                        else fundamentalMask.get(index, 0)
                    if (keep?.firstOrNull()?.toInt() == 0) null
                    else Feature(features[original].id, points[original])
                }
            } catch (_: Exception) {
                return valid.map { index -> Feature(features[index].id, points[index]) }
            } finally {
                previousPoints.release()
                currentPoints.release()
                fundamentalMask.release()
                fundamental?.release()
            }
        } finally {
            input.release()
            forward.release()
            status.release()
            error.release()
        }
    }

    private fun detect(gray: Mat, existing: List<Feature>, count: Int): List<Point> {
        if (count <= 0) return emptyList()
        val mask = Mat(gray.rows(), gray.cols(), CvType.CV_8UC1, org.opencv.core.Scalar(255.0))
        val selected = ArrayList<Point>(count)
        try {
            existing.forEach { Imgproc.circle(mask, it.point, 8, org.opencv.core.Scalar(0.0), -1) }
            // Detect independently in a 4x4 grid so textured regions cannot consume
            // the entire feature budget and leave other image areas unconstrained.
            val cells = 4
            val perCell = kotlin.math.ceil(count.toDouble() / (cells * cells)).toInt().coerceAtLeast(1)
            for (row in 0 until cells) {
                for (column in 0 until cells) {
                    if (selected.size >= count) break
                    val left = column * gray.cols() / cells
                    val top = row * gray.rows() / cells
                    val right = (column + 1) * gray.cols() / cells
                    val bottom = (row + 1) * gray.rows() / cells
                    if (right - left < 12 || bottom - top < 12) continue
                    val rect = Rect(left, top, right - left, bottom - top)
                    val grayCell = gray.submat(rect)
                    val maskCell = mask.submat(rect)
                    val corners = MatOfPoint()
                    try {
                        Imgproc.goodFeaturesToTrack(
                            grayCell, corners, min(perCell, count - selected.size),
                            0.01, 7.0, maskCell, 7, false, 0.04
                        )
                        corners.toList().forEach { point ->
                            if (selected.size < count) selected += Point(point.x + left, point.y + top)
                        }
                    } finally {
                        grayCell.release()
                        maskCell.release()
                        corners.release()
                    }
                }
            }
            // Fill any remaining quota with a global pass, still respecting the
            // exclusion mask and the already selected points.
            if (selected.size < count) {
                selected.forEach { Imgproc.circle(mask, it, 7, org.opencv.core.Scalar(0.0), -1) }
                val corners = MatOfPoint()
                try {
                    Imgproc.goodFeaturesToTrack(
                        gray, corners, count - selected.size, 0.01, 7.0, mask, 7, false, 0.04
                    )
                    selected += corners.toList()
                } finally {
                    corners.release()
                }
            }
            return selected
        } finally {
            mask.release()
        }
    }

    private fun gray(source: Mat): Mat {
        val fullGray = Mat()
        when (source.channels()) {
            1 -> source.copyTo(fullGray)
            3 -> Imgproc.cvtColor(source, fullGray, Imgproc.COLOR_RGB2GRAY)
            4 -> Imgproc.cvtColor(source, fullGray, Imgproc.COLOR_RGBA2GRAY)
            else -> {
                fullGray.release()
                error("Unsupported tracking frame channel count: ${source.channels()}")
            }
        }
        val largest = maxOf(fullGray.cols(), fullGray.rows())
        // Use the reference FAST proxy on small heaps (typical API 27 phones),
        // while allowing 960px tracking on devices with a larger app heap.
        val targetDimension = if (Runtime.getRuntime().maxMemory() <= 256L * 1024L * 1024L) {
            minOf(proxyMaxDimension, 640)
        } else proxyMaxDimension
        if (largest <= targetDimension) return fullGray
        val scale = targetDimension.toDouble() / largest
        val proxy = Mat()
        try {
            Imgproc.resize(
                fullGray, proxy,
                Size(
                    (fullGray.cols() * scale).toInt().coerceAtLeast(1).toDouble(),
                    (fullGray.rows() * scale).toInt().coerceAtLeast(1).toDouble()
                ),
                0.0, 0.0, Imgproc.INTER_AREA
            )
            return proxy
        } finally {
            fullGray.release()
        }
    }

    private fun accumulateFeatureColors(
        source: Mat,
        features: List<Feature>,
        scaleX: Double,
        scaleY: Double,
        sumsByTrack: MutableMap<Int, LongArray>,
        pixels: ByteArray
    ) {
        if (features.isEmpty() || source.empty()) return
        val channels = source.channels()
        if (channels !in 1..4) return
        if (pixels.size < (source.total() * channels).toInt() || source.get(0, 0, pixels) <= 0) return
        val width = source.cols()
        val height = source.rows()
        for (feature in features) {
            val x = (feature.point.x * scaleX).toInt().coerceIn(0, width - 1)
            val y = (feature.point.y * scaleY).toInt().coerceIn(0, height - 1)
            val offset = (y * width + x) * channels
            val red: Int
            val green: Int
            val blue: Int
            if (channels == 1) {
                red = pixels[offset].toInt() and 0xff
                green = red
                blue = red
            } else {
                red = pixels[offset].toInt() and 0xff
                green = pixels[offset + 1].toInt() and 0xff
                blue = pixels[offset + 2].toInt() and 0xff
            }
            val sums = sumsByTrack.getOrPut(feature.id) { LongArray(4) }
            sums[0] += red.toLong()
            sums[1] += green.toLong()
            sums[2] += blue.toLong()
            sums[3]++
        }
    }

    private fun interpolatePoseTimeline(
        poses: Array<CameraPose?>,
        frameCount: Int
    ): List<CameraPose> {
        val valid = poses.filterNotNull().sortedBy { it.frameIndex }
        if (valid.isEmpty()) return (0 until frameCount).map { frame ->
            CameraPose(frame, identity(), doubleArrayOf(0.0, 0.0, 0.0), CameraPoseStatus.UNREGISTERED)
        }
        val byFrame = valid.associateBy { it.frameIndex }
        return (0 until frameCount).map { frame ->
            byFrame[frame] ?: run {
                val before = valid.lastOrNull { it.frameIndex < frame }
                val after = valid.firstOrNull { it.frameIndex > frame }
                if (before == null || after == null) {
                    val nearest = before ?: after!!
                    nearest.copy(
                        frameIndex = frame,
                        rotation = nearest.rotation.copyOf(),
                        translation = nearest.translation.copyOf(),
                        status = CameraPoseStatus.HELD_LAST_VALID
                    )
                } else {
                    val t = (frame - before.frameIndex).toDouble() /
                        (after.frameIndex - before.frameIndex).coerceAtLeast(1)
                    val rotation = quaternionToRotation(
                        slerp(rotationToQuaternion(before.rotation), rotationToQuaternion(after.rotation), t)
                    )
                    val firstCenter = CameraPoseGeometry.cameraCenterWorld(before)
                    val secondCenter = CameraPoseGeometry.cameraCenterWorld(after)
                    val center = DoubleArray(3) { axis ->
                        firstCenter[axis] * (1.0 - t) + secondCenter[axis] * t
                    }
                    val translation = doubleArrayOf(
                        -(rotation[0] * center[0] + rotation[1] * center[1] + rotation[2] * center[2]),
                        -(rotation[3] * center[0] + rotation[4] * center[1] + rotation[5] * center[2]),
                        -(rotation[6] * center[0] + rotation[7] * center[1] + rotation[8] * center[2])
                    )
                    CameraPose(frame, rotation, translation, CameraPoseStatus.INTERPOLATED)
                }
            }
        }
    }

    private fun rotationToQuaternion(m: DoubleArray): DoubleArray {
        val trace = m[0] + m[4] + m[8]
        val q = DoubleArray(4)
        if (trace > 0.0) {
            val s = kotlin.math.sqrt(trace + 1.0) * 2.0
            q[0] = 0.25 * s
            q[1] = (m[7] - m[5]) / s
            q[2] = (m[2] - m[6]) / s
            q[3] = (m[3] - m[1]) / s
        } else if (m[0] > m[4] && m[0] > m[8]) {
            val s = kotlin.math.sqrt(1.0 + m[0] - m[4] - m[8]) * 2.0
            q[0] = (m[7] - m[5]) / s
            q[1] = 0.25 * s
            q[2] = (m[1] + m[3]) / s
            q[3] = (m[2] + m[6]) / s
        } else if (m[4] > m[8]) {
            val s = kotlin.math.sqrt(1.0 + m[4] - m[0] - m[8]) * 2.0
            q[0] = (m[2] - m[6]) / s
            q[1] = (m[1] + m[3]) / s
            q[2] = 0.25 * s
            q[3] = (m[5] + m[7]) / s
        } else {
            val s = kotlin.math.sqrt(1.0 + m[8] - m[0] - m[4]) * 2.0
            q[0] = (m[3] - m[1]) / s
            q[1] = (m[2] + m[6]) / s
            q[2] = (m[5] + m[7]) / s
            q[3] = 0.25 * s
        }
        val norm = kotlin.math.sqrt(q.sumOf { it * it }).coerceAtLeast(1e-12)
        return DoubleArray(4) { q[it] / norm }
    }

    private fun slerp(a: DoubleArray, bInput: DoubleArray, t: Double): DoubleArray {
        var b = bInput.copyOf()
        var dot = a.indices.sumOf { a[it] * b[it] }
        if (dot < 0.0) {
            b = DoubleArray(4) { -b[it] }
            dot = -dot
        }
        if (dot > 0.9995) {
            val result = DoubleArray(4) { a[it] + (b[it] - a[it]) * t }
            val norm = kotlin.math.sqrt(result.sumOf { it * it }).coerceAtLeast(1e-12)
            return DoubleArray(4) { result[it] / norm }
        }
        val theta = kotlin.math.acos(dot.coerceIn(-1.0, 1.0))
        val sinTheta = kotlin.math.sin(theta)
        val firstWeight = kotlin.math.sin((1.0 - t) * theta) / sinTheta
        val secondWeight = kotlin.math.sin(t * theta) / sinTheta
        return DoubleArray(4) { firstWeight * a[it] + secondWeight * b[it] }
    }

    private fun quaternionToRotation(q: DoubleArray): DoubleArray {
        val w = q[0]; val x = q[1]; val y = q[2]; val z = q[3]
        return doubleArrayOf(
            1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w),
            2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
            2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)
        )
    }

    private fun identity() = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
}
