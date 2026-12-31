package com.trackstudio.app.tracking

import kotlin.math.sqrt

/** Geometry gates and sanity bounds for mobile focal-length self-calibration. */
internal object FocalLengthRefinementPolicy {
    private const val MIN_REGISTERED_FRAMES = 4
    private const val MIN_LANDMARKS = 50
    private const val MIN_MULTI_VIEW_TRACKS = 30
    private const val MIN_MULTI_VIEW_OBSERVATIONS = 150
    private const val MIN_BASELINE_TO_DEPTH_RATIO = 0.025
    private const val MIN_FOCAL_SCALE = 0.55
    private const val MAX_FOCAL_SCALE = 1.8

    fun isObservable(
        poses: List<CameraPose>,
        landmarks: List<CameraLandmark>,
        tracks: List<CameraFeatureTrack>,
        imageWidth: Int,
        imageHeight: Int
    ): Boolean {
        if (imageWidth <= 0 || imageHeight <= 0 || landmarks.size < MIN_LANDMARKS) return false
        val validPoses = poses.filter {
            it.status != CameraPoseStatus.UNREGISTERED &&
                it.status != CameraPoseStatus.HELD_LAST_VALID
        }
        if (validPoses.size < MIN_REGISTERED_FRAMES) return false
        val frameIds = validPoses.mapTo(hashSetOf()) { it.frameIndex }
        val multiViewTracks = tracks.filter { track ->
            track.observations.count { it.frameIndex in frameIds } >= 3
        }
        if (multiViewTracks.size < MIN_MULTI_VIEW_TRACKS ||
            multiViewTracks.sumOf { track ->
                track.observations.count { it.frameIndex in frameIds }
            } < MIN_MULTI_VIEW_OBSERVATIONS
        ) return false

        val centers = validPoses.map(CameraPoseGeometry::cameraCenterWorld)
        val origin = centers.first()
        val maximumBaseline = centers.maxOf { center ->
            distance(center, origin)
        }
        if (!maximumBaseline.isFinite() || maximumBaseline <= 1e-9) return false

        val depths = landmarks.mapNotNull { landmark ->
            val point = doubleArrayOf(
                landmark.position.x, landmark.position.y, landmark.position.z
            )
            distance(point, origin).takeIf { it.isFinite() && it > 1e-8 }
        }.sorted()
        if (depths.isEmpty()) return false
        val medianDepth = depths[depths.size / 2]
        return maximumBaseline / medianDepth >= MIN_BASELINE_TO_DEPTH_RATIO
    }

    fun isPlausible(
        initial: CameraIntrinsics,
        refined: CameraIntrinsics
    ): Boolean {
        val initialValues = listOf(initial.fx, initial.fy)
        val refinedValues = listOf(refined.fx, refined.fy)
        if (initialValues.any { !it.isFinite() || it <= 0.0 } ||
            refinedValues.any { !it.isFinite() || it <= 0.0 } ||
            !initial.skew.isFinite() || !refined.skew.isFinite() ||
            !initial.cx.isFinite() || !initial.cy.isFinite() ||
            !refined.cx.isFinite() || !refined.cy.isFinite()
        ) return false
        val fxScale = refined.fx / initial.fx
        val fyScale = refined.fy / initial.fy
        if (fxScale !in MIN_FOCAL_SCALE..MAX_FOCAL_SCALE ||
            fyScale !in MIN_FOCAL_SCALE..MAX_FOCAL_SCALE
        ) return false
        // The reference solver uses one shared focal. Reject an optimizer result
        // that changes horizontal and vertical focal scales inconsistently.
        return kotlin.math.abs(fxScale - fyScale) <= 0.10 * maxOf(fxScale, fyScale)
    }

    private fun distance(first: DoubleArray, second: DoubleArray): Double = sqrt(
        (first[0] - second[0]) * (first[0] - second[0]) +
            (first[1] - second[1]) * (first[1] - second[1]) +
            (first[2] - second[2]) * (first[2] - second[2])
    )
}
