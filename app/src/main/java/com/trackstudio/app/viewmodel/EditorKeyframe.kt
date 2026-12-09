package com.trackstudio.app.viewmodel

import com.trackstudio.app.motion.model.MotionPoint
import com.trackstudio.app.motion.model.MotionTrackObservation
import com.trackstudio.app.motion.model.MotionTrackStatus
import com.trackstudio.app.tracking.PlanarPoint

/** Project-level keyframe shared by manual and automatic trackers. */
data class EditorKeyframe(
    val id: String,
    val frameIndex: Int,
    val targetId: String,
    val targetType: String,
    val values: List<Float>,
    val source: String = "MANUAL",
    val locked: Boolean = false,
    val confidence: Float = 1f
)

/** Linear interpolation for compatible numeric keyframe payloads. */
object EditorKeyframeInterpolator {
    fun interpolate(before: EditorKeyframe, after: EditorKeyframe, frame: Int): List<Float>? {
        if (before.targetId != after.targetId || before.targetType != after.targetType ||
            before.values.size != after.values.size || after.frameIndex <= before.frameIndex) return null
        val t = ((frame - before.frameIndex).toFloat() /
            (after.frameIndex - before.frameIndex).toFloat()).coerceIn(0f, 1f)
        return before.values.indices.map { i -> before.values[i] + (after.values[i] - before.values[i]) * t }
    }
}

/**
 * Resolves a safe Motion Tracker seed at a user-selected restart frame.
 *
 * An exact manual/locked keyframe is authoritative over a stale LOST observation.
 * A LOST observation is never used as a fresh seed. Static model coordinates are
 * used only for points that have no tracking history yet.
 */
object MotionTrackSeedResolver {
    fun resolve(
        point: MotionPoint,
        observation: MotionTrackObservation?,
        keyframes: List<EditorKeyframe>,
        frameIndex: Int,
        hasTrackingHistory: Boolean
    ): MotionPoint? {
        if (frameIndex < 0) return null
        val manualKeyframe = keyframes.firstOrNull {
            it.targetId == point.id &&
                it.targetType == "MOTION_POINT" &&
                it.frameIndex == frameIndex &&
                (it.source.equals("MANUAL", ignoreCase = true) || it.locked)
        }
        val coordinates = when {
            manualKeyframe != null && manualKeyframe.values.size >= 2 ->
                manualKeyframe.values[0] to manualKeyframe.values[1]
            observation?.status == MotionTrackStatus.TRACKED ->
                observation.x to observation.y
            observation?.status == MotionTrackStatus.LOST -> return null
            hasTrackingHistory -> return null
            else -> point.x to point.y
        }
        val (x, y) = coordinates
        if (!x.isFinite() || !y.isFinite() || x < 0f || y < 0f) return null
        return point.copy(x = x, y = y)
    }
}

/**
 * Resolves a planar restart seed from the editor's authoritative data.
 *
 * Exact manual/locked keyframes take priority over cached frame samples. A frame sample
 * is trusted only when the tracker actually produced it; lost frames are not cached.
 * If the current frame has no sample, compatible surrounding keyframes are interpolated.
 */
object PlanarTrackSeedResolver {
    fun resolve(
        frameIndex: Int,
        frameBoundaries: Map<Int, List<PlanarPoint>>,
        keyframes: List<EditorKeyframe>,
        minimumPointCount: Int = 3
    ): List<PlanarPoint>? {
        if (frameIndex < 0 || minimumPointCount < 1) return null
        fun decode(values: List<Float>): List<PlanarPoint>? {
            if (values.size < minimumPointCount * 2 || values.size % 2 != 0 ||
                values.any { !it.isFinite() || it < 0f }
            ) return null
            return values.chunked(2).map { pair ->
                PlanarPoint(pair[0].toDouble(), pair[1].toDouble())
            }
        }

        val planarKeyframes = keyframes.filter {
            it.targetType == "PLANAR_SURFACE" && it.targetId == "planar-surface"
        }
        val exactManual = planarKeyframes.firstOrNull {
            it.frameIndex == frameIndex &&
                (it.source.equals("MANUAL", ignoreCase = true) || it.locked)
        }
        decode(exactManual?.values.orEmpty())?.let { return it }

        frameBoundaries[frameIndex]?.takeIf { points ->
            points.size >= minimumPointCount && points.all { it.x.isFinite() && it.y.isFinite() && it.x >= 0.0 && it.y >= 0.0 }
        }?.let { return it.toList() }

        val ordered = planarKeyframes.sortedBy { it.frameIndex }
        val before = ordered.lastOrNull { it.frameIndex <= frameIndex }
        val after = ordered.firstOrNull { it.frameIndex >= frameIndex }
        val values = when {
            before != null && after != null && before.frameIndex != after.frameIndex ->
                EditorKeyframeInterpolator.interpolate(before, after, frameIndex) ?: before.values
            before != null -> before.values
            after != null -> after.values
            else -> return null
        }
        return decode(values)
    }
}


/**
 * Resolves the points shown/edited at the current frame.
 *
 * Per-frame tracking output is authoritative regardless of the transient tracking
 * job/completion flags. Those flags can be reset when the editor restores or changes
 * state, but that must not cause the UI to fall back to the original frame-1 seeds.
 * For frames without a successful sample, use the keyframed trajectory (including
 * interpolation/hold) before falling back to the original editable seed collection.
 */
object PlanarTrackDisplayResolver {
    fun resolve(
        frameIndex: Int,
        frameBoundaries: Map<Int, List<PlanarPoint>>,
        keyframes: List<EditorKeyframe>,
        manualSeedPoints: List<PlanarPoint>
    ): List<PlanarPoint> {
        if (frameIndex < 0) return emptyList()
        val framePoints = frameBoundaries[frameIndex]?.takeIf { it.isNotEmpty() }
        val keyedPoints = PlanarTrackSeedResolver.resolve(
            frameIndex = frameIndex,
            frameBoundaries = frameBoundaries,
            keyframes = keyframes,
            minimumPointCount = 1
        )
        return framePoints ?: keyedPoints ?: manualSeedPoints.takeIf { it.isNotEmpty() } ?: emptyList()
    }
}
