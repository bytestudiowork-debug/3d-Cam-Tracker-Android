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
    private val maxFeatures: Int = 1200,
    private val flowWindow: Int = 21,
    private val pyramidLevels: Int = 3
) : ReconstructionEngine {
    init {
        require(maxFeatures in 300..2400)
        require(flowWindow in 15..41 && flowWindow % 2 == 1)
        require(pyramidLevels in 1..5)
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
        val tracks = linkedMapOf<Int, MutableList<CameraFeatureObservation>>()
        val activeCounts = IntArray(frameCount)
        var active = emptyList<Feature>()
        var previous: Mat? = null
        var nextId = 0

        try {
            for (frame in 0 until frameCount) {
                currentCoroutineContext().ensureActive()
                val source = frameProvider(frame)
                    ?: error("Unable to decode frame ${frame + 1}.")
                val gray = try { gray(source) } finally { source.release() }
                try {
                    if (frame == 0) {
                        active = detect(gray, emptyList(), featureBudget).map { point ->
                            val id = nextId++
                            tracks[id] = mutableListOf(CameraFeatureObservation(0, point.x, point.y, id))
                            Feature(id, point)
                        }
                        require(active.size >= 80) {
                            "Not enough visual features were found in the first frame."
                        }
                    } else {
                        active = follow(previous!!, gray, active).onEach { feature ->
                            tracks[feature.id]?.add(
                                CameraFeatureObservation(frame, feature.point.x, feature.point.y, feature.id)
                            )
                        }
                        if (active.size < featureBudget * 0.55) {
                            val additions = detect(gray, active, featureBudget - active.size)
                            active = active + additions.map { point ->
                                val id = nextId++
                                tracks[id] = mutableListOf(CameraFeatureObservation(frame, point.x, point.y, id))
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
                    activeCounts[frame] = active.size
                    onProgress(
                        CameraTrackingProgress(
                            frame + 1, frameCount, "Tracking features · pyramidal Lucas–Kanade",
                            0.42f * (frame + 1) / frameCount, frame + 1, frameCount
                        )
                    )
                } finally {
                    previous?.release()
                    previous = gray
                }
            }

            val allTracks = tracks.mapNotNull { (id, observations) ->
                if (observations.size >= 2) CameraFeatureTrack(id, observations.toList()) else null
            }
            val seed = findSeed(allTracks, frameCount, k, previous!!.cols(), previous!!.rows())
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

            for (frame in 0 until frameCount) {
                currentCoroutineContext().ensureActive()
                if (frame != seed.referenceFrame && frame != seed.frame) {
                    onProgress(
                        CameraTrackingProgress(
                            frame + 1, frameCount,
                            "Registering camera ${frame + 1}/$frameCount · PnP RANSAC",
                            0.42f + 0.36f * frame / frameCount, frame + 1, frameCount
                        )
                    )
                    poses[frame] = registerPnp(frame, pnpObservationsByFrame[frame], k, distortion)
                }
                onProgress(
                    CameraTrackingProgress(
                        frame + 1, frameCount, "Registering cameras · PnP RANSAC",
                        0.42f + 0.36f * (frame + 1) / frameCount, frame + 1, frameCount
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
                    grayWidth = previous?.cols() ?: 0,
                    grayHeight = previous?.rows() ?: 0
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
            val finalLandmarks = refined.filter { it.trackId in finalTrackIds }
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
            val diagnostics = (0 until frameCount).map { frame ->
                FrameTrackingDiagnostic(
                    frame, activeCounts[frame], visibleTrackCounts[frame],
                    registeredTrackCounts[frame],
                    when {
                        frame == seed.referenceFrame -> "Reference frame · initial pair"
                        frame == seed.frame -> "Initial pair · essential matrix"
                        frame in registeredIds -> "PnP registered"
                        else -> "Unregistered"
                    }
                )
            }
            onProgress(CameraTrackingProgress(frameCount, frameCount, "Camera solve complete", 1f, frameCount, frameCount))

            CameraTrackingResult(
                poses = (0 until frameCount).map { index ->
                    poses[index] ?: CameraPose(index, identity(), doubleArrayOf(0.0, 0.0, 0.0), CameraPoseStatus.UNREGISTERED)
                },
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
        val anchors = InitialPairSelector.uniformFrameSamples(frameCount, minOf(8, frameCount))
        val offsets = listOf(3, 6, 10, 16, 24, 36, 52, 72, 96)
        val candidatePairs = linkedSetOf<Pair<Int, Int>>()
        for (anchor in anchors) {
            for (offset in offsets) {
                val target = anchor + offset
                if (target < frameCount) candidatePairs += anchor to target
                if (candidatePairs.size >= 64) break
            }
            if (candidatePairs.size >= 64) break
        }
        val candidates = candidatePairs.mapNotNull { (referenceFrame, frame) ->
            val common = tracks.mapNotNull { track ->
                val a = byFrame[track.id]?.get(referenceFrame) ?: return@mapNotNull null
                val b = byFrame[track.id]?.get(frame) ?: return@mapNotNull null
                Triple(track, a, b)
            }
            if (common.size < 45) return@mapNotNull null
            val flow = common.map { (_, a, b) -> hypot(b.x - a.x, b.y - a.y) }.sorted()
            val median = flow[flow.size / 2]
            if (median < 1.0 || median > 220.0) return@mapNotNull null
            Triple(referenceFrame, frame, common) to (common.size * min(median, 55.0) / 55.0)
        }.sortedByDescending { it.second }

        var bestSeed: Seed? = null
        var bestSeedScore = Double.NEGATIVE_INFINITY
        for ((pair, _) in candidates.take(32)) {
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
                if (homographyInliers >= 45 && homographyInliers.toDouble() / common.size >= 0.93) continue
                val inlierCount = Calib3d.recoverPose(essential, p0, p1, k, r, t, mask)
                if (inlierCount < 45) continue
                if (fundamentalInliers >= 45 && inlierCount.toDouble() / fundamentalInliers < 0.45) continue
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
                if (initial.landmarks.size >= 30 && imageWidth > 0 && imageHeight > 0) {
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
                        minimumInliers = 45,
                        minimumInlierRatio = 0.20,
                        minimumCoveredGridCells = 4,
                        minimumMedianParallaxDegrees = 0.35,
                        minimumUpperQuartileParallaxDegrees = 1.0,
                        minimumCheiralityRatio = 0.50,
                        maximumForwardMotionRatio = 0.985,
                        minimumEssentialToFundamentalInlierRatio = 0.45,
                        planarDominanceRatio = 0.93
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
        val backward = MatOfPoint2f()
        val backStatus = MatOfByte()
        val backError = MatOfFloat()
        try {
            input.fromList(features.map { it.point })
            val criteria = TermCriteria(TermCriteria.COUNT or TermCriteria.EPS, 30, 0.01)
            val window = Size(flowWindow.toDouble(), flowWindow.toDouble())
            Video.calcOpticalFlowPyrLK(previous, current, input, forward, status, error, window, pyramidLevels, criteria)
            val points = forward.toArray()
            val states = status.toArray()
            val errors = error.toArray()
            val candidates = points.indices.filter { i ->
                i < states.size && states[i].toInt() != 0 && i < errors.size &&
                    errors[i].isFinite() && errors[i] < 35f &&
                    points[i].x >= 2 && points[i].y >= 2 &&
                    points[i].x < current.cols() - 2 && points[i].y < current.rows() - 2
            }
            if (candidates.isEmpty()) return emptyList()
            val validPoints = MatOfPoint2f()
            try {
                validPoints.fromList(candidates.map { points[it] })
                Video.calcOpticalFlowPyrLK(current, previous, validPoints, backward, backStatus, backError, window, pyramidLevels, criteria)
                val back = backward.toArray()
                val backStates = backStatus.toArray()
                val forwardBackwardValid = candidates.mapIndexedNotNull { j, original ->
                    if (j !in back.indices || j !in backStates.indices || backStates[j].toInt() == 0) return@mapIndexedNotNull null
                    val distance = hypot(back[j].x - features[original].point.x, back[j].y - features[original].point.y)
                    if (distance > 1.5) null else original
                }
                if (forwardBackwardValid.size < 8) return emptyList()
                // Fundamental-matrix consensus removes coherent LK drift and independently
                // moving outliers before observations are added to the long-lived tracks.
                val previousPoints = MatOfPoint2f()
                val currentPoints = MatOfPoint2f()
                val fundamentalMask = Mat()
                var fundamental: Mat? = null
                try {
                    previousPoints.fromList(forwardBackwardValid.map { features[it].point })
                    currentPoints.fromList(forwardBackwardValid.map { points[it] })
                    fundamental = Calib3d.findFundamentalMat(
                        previousPoints, currentPoints, Calib3d.FM_RANSAC, 1.5, 0.99, fundamentalMask
                    )
                    if (fundamental.empty() || fundamentalMask.total().toInt() != forwardBackwardValid.size) {
                        return forwardBackwardValid.map { index -> Feature(features[index].id, points[index]) }
                    }
                    return forwardBackwardValid.mapIndexedNotNull { index, original ->
                        val keep = if (fundamentalMask.rows() == 1) fundamentalMask.get(0, index)
                            else fundamentalMask.get(index, 0)
                        if (keep?.firstOrNull()?.toInt() == 0) null
                        else Feature(features[original].id, points[original])
                    }
                } catch (_: Exception) {
                    return forwardBackwardValid.map { index -> Feature(features[index].id, points[index]) }
                } finally {
                    previousPoints.release()
                    currentPoints.release()
                    fundamentalMask.release()
                    fundamental?.release()
                }
            } finally {
                validPoints.release()
            }
        } finally {
            input.release()
            forward.release()
            status.release()
            error.release()
            backward.release()
            backStatus.release()
            backError.release()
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
        val result = Mat()
        when (source.channels()) {
            1 -> source.copyTo(result)
            3 -> Imgproc.cvtColor(source, result, Imgproc.COLOR_RGB2GRAY)
            4 -> Imgproc.cvtColor(source, result, Imgproc.COLOR_RGBA2GRAY)
            else -> {
                result.release()
                error("Unsupported tracking frame channel count: ${source.channels()}")
            }
        }
        return result
    }

    private fun identity() = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
}
