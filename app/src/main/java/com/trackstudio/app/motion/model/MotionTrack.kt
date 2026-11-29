package com.trackstudio.app.motion.model

/**
 * A user-selected image-space point. Coordinates are expressed in source-frame pixels.
 */
data class MotionPoint(
    val id: String,
    val x: Float,
    val y: Float,
    val searchRadiusPx: Float = 36f
) {
    init {
        require(id.isNotBlank()) { "A motion point must have an identifier." }
        require(x.isFinite() && y.isFinite() && x >= 0f && y >= 0f) {
            "Motion point coordinates must be finite and non-negative."
        }
        require(searchRadiusPx.isFinite() && searchRadiusPx in 12f..240f) {
            "Motion point search radius must be between 12 and 240 pixels."
        }
    }
}

enum class MotionTrackStatus {
    TRACKED,
    LOST
}

/**
 * One point's position at a particular frame. A lost point retains its last known position.
 */
data class MotionTrackObservation(
    val pointId: String,
    val frameIndex: Int,
    val x: Float,
    val y: Float,
    val confidence: Float,
    val status: MotionTrackStatus
) {
    init {
        require(pointId.isNotBlank())
        require(frameIndex >= 0)
        require(x.isFinite() && y.isFinite())
        require(confidence.isFinite() && confidence in 0f..1f)
    }
}

data class MotionTrackingResult(
    val frameIndex: Int,
    val observations: List<MotionTrackObservation>
) {
    init {
        require(frameIndex >= 0)
        require(observations.all { it.frameIndex == frameIndex })
        require(observations.map { it.pointId }.distinct().size == observations.size) {
            "A result can contain only one observation per selected point."
        }
    }

    val trackedCount: Int
        get() = observations.count { it.status == MotionTrackStatus.TRACKED }

    val lostCount: Int
        get() = observations.size - trackedCount
}
