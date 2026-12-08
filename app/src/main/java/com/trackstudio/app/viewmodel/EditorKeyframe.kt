package com.trackstudio.app.viewmodel

import com.trackstudio.app.motion.model.MotionPoint
import com.trackstudio.app.motion.model.MotionTrackObservation
import com.trackstudio.app.motion.model.MotionTrackStatus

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
