package com.trackstudio.app.viewmodel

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
