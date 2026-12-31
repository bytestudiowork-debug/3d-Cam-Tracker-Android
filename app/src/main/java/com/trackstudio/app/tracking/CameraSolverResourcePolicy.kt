package com.trackstudio.app.tracking

/** Conservative feature and track-history limits for long mobile clips. */
internal object CameraSolverResourcePolicy {
    fun featureBudget(
        requestedFeatures: Int,
        frameCount: Int,
        maxHeapBytes: Long
    ): Int {
        require(requestedFeatures >= 300)
        require(frameCount > 0)
        require(maxHeapBytes > 0L)
        val lowHeap = maxHeapBytes <= 256L * 1024L * 1024L
        val clipLimit = when {
            frameCount >= 360 -> if (lowHeap) 650 else 850
            frameCount >= 180 -> if (lowHeap) 800 else 1_000
            frameCount >= 90 -> if (lowHeap) 950 else 1_150
            else -> requestedFeatures
        }
        return minOf(requestedFeatures, clipLimit).coerceAtLeast(300)
    }

    fun maxRetainedTracks(featureBudget: Int): Int {
        require(featureBudget >= 300)
        return featureBudget * 4
    }
}
