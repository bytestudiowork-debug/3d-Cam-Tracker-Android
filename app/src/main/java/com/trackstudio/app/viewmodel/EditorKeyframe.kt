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

    /**
     * Time-aware cubic interpolation when neighboring keys exist. With only two keys,
     * linear interpolation remains the deterministic fallback; no curve can be inferred
     * reliably from two samples alone.
     */
    fun interpolate(keyframes: List<EditorKeyframe>, frame: Int): List<Float>? {
        val ordered = keyframes.sortedBy { it.frameIndex }
        val beforeIndex = ordered.indexOfLast { it.frameIndex <= frame }
        val afterIndex = ordered.indexOfFirst { it.frameIndex >= frame }
        if (beforeIndex < 0) return ordered.firstOrNull()?.values
        if (afterIndex < 0) return ordered.lastOrNull()?.values
        val before = ordered[beforeIndex]
        val after = ordered[afterIndex]
        if (before.frameIndex == after.frameIndex) return before.values
        if (before.targetId != after.targetId || before.targetType != after.targetType ||
            before.values.size != after.values.size) return null
        val previous = ordered.getOrNull(beforeIndex - 1)?.takeIf {
            it.targetId == before.targetId && it.targetType == before.targetType &&
                it.values.size == before.values.size && it.frameIndex < before.frameIndex
        }
        val next = ordered.getOrNull(afterIndex + 1)?.takeIf {
            it.targetId == after.targetId && it.targetType == after.targetType &&
                it.values.size == after.values.size && it.frameIndex > after.frameIndex
        }
        if (previous == null && next == null) return interpolate(before, after, frame)
        val span = (after.frameIndex - before.frameIndex).toFloat()
        val t = ((frame - before.frameIndex).toFloat() / span).coerceIn(0f, 1f)
        val t2 = t * t
        val t3 = t2 * t
        val h00 = 2f * t3 - 3f * t2 + 1f
        val h10 = t3 - 2f * t2 + t
        val h01 = -2f * t3 + 3f * t2
        val h11 = t3 - t2
        return before.values.indices.map { i ->
            val p1 = before.values[i]
            val p2 = after.values[i]
            val m1 = if (previous != null) {
                (p2 - previous.values[i]) / (after.frameIndex - previous.frameIndex).toFloat() * span
            } else p2 - p1
            val m2 = if (next != null) {
                (next.values[i] - p1) / (next.frameIndex - before.frameIndex).toFloat() * span
            } else p2 - p1
            h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2
        }
    }
}

/**
 * Applies a user drag as an authoritative Motion Tracker correction.
 * Stale automatic samples at and after the correction frame are removed, while
 * later manual/locked anchors are preserved for the next tracking interval.
 */
object MotionTrackKeyframeEditor {
    fun correctPointAtFrame(
        keyframes: List<EditorKeyframe>,
        pointId: String,
        frameIndex: Int,
        x: Float,
        y: Float,
        newKeyframeId: String
    ): List<EditorKeyframe> {
        if (pointId.isBlank() || frameIndex < 0 || !x.isFinite() || !y.isFinite()) return keyframes
        val existingAtFrame = keyframes.firstOrNull {
            it.targetType == "MOTION_POINT" && it.targetId == pointId && it.frameIndex == frameIndex
        }
        val withoutStaleAuto = keyframes.filterNot {
            it.targetType == "MOTION_POINT" &&
                it.targetId == pointId &&
                it.frameIndex >= frameIndex &&
                it.source.equals("AUTO", ignoreCase = true) &&
                !it.locked
        }
        val corrected = EditorKeyframe(
            id = existingAtFrame?.id ?: newKeyframeId,
            frameIndex = frameIndex,
            targetId = pointId,
            targetType = "MOTION_POINT",
            values = listOf(x, y),
            source = "MANUAL",
            locked = existingAtFrame?.locked ?: false,
            confidence = 1f
        )
        return (withoutStaleAuto.filterNot {
            it.targetType == "MOTION_POINT" && it.targetId == pointId && it.frameIndex == frameIndex
        } + corrected).sortedWith(compareBy<EditorKeyframe> { it.frameIndex }.thenBy { it.targetId })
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
                EditorKeyframeInterpolator.interpolate(ordered, frameIndex) ?: before.values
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


/** Selects the reference plane for the active planar tracking segment. */
object PlanarTrackReferenceResolver {
    fun resolve(
        frameIndex: Int,
        frameBoundaries: Map<Int, List<PlanarPoint>>,
        keyframes: List<EditorKeyframe>,
        fallback: List<PlanarPoint> = emptyList()
    ): List<PlanarPoint> {
        if (frameIndex < 0) return emptyList()
        val manualReference = keyframes.asSequence()
            .filter {
                it.targetType == "PLANAR_SURFACE" &&
                    it.targetId == "planar-surface" &&
                    it.frameIndex <= frameIndex &&
                    (it.source.equals("MANUAL", ignoreCase = true) || it.locked)
            }
            // The logo's local coordinates are defined by the first manual plane.
            // Later manual corrections are destinations/constraints, not new origins.
            .minByOrNull { it.frameIndex }
            ?.values
            ?.takeIf { it.size >= 8 && it.size % 2 == 0 && it.all { value -> value.isFinite() && value >= 0f } }
            ?.chunked(2)
            ?.map { PlanarPoint(it[0].toDouble(), it[1].toDouble()) }
        if (!manualReference.isNullOrEmpty()) return manualReference
        return frameBoundaries.minByOrNull { it.key }?.value
            ?.takeIf { it.size >= 4 }
            ?: fallback
    }
}
