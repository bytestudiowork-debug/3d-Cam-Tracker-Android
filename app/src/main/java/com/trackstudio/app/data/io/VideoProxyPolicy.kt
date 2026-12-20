package com.trackstudio.app.data.io

import com.trackstudio.app.data.model.ProxyResolution

/**
 * Keeps video working frames at the same power-of-two decode size used for
 * imported image sequences. Original video media is never modified.
 */
object VideoProxyPolicy {
    fun recommendedViewerScale(width: Int, height: Int, trackingScale: Float): Float {
        val pixels = width.coerceAtLeast(0).toLong() * height.coerceAtLeast(0).toLong()
        val preferredViewerScale = when {
            pixels >= 8_000_000L -> 0.5f
            trackingScale <= 0.25f -> 0.5f
            else -> 0.75f
        }
        return maxOf(trackingScale.coerceIn(0.125f, 1f), preferredViewerScale)
    }

    /**
     * Mirrors ViewerViewModel.calculateSampleSize(): choose the same
     * power-of-two downsample factor as image-sequence footage.
     */
    fun recommendedTrackingScale(width: Int, height: Int, maxDimension: Int): Float {
        val longestSide = maxOf(width, height).coerceAtLeast(1)
        val target = maxDimension.coerceAtLeast(1)
        var sampleSize = 1
        while (longestSide / sampleSize > target) {
            sampleSize *= 2
        }
        return (1f / sampleSize).coerceIn(0.125f, 1f)
    }

    fun recommendedResolution(
        width: Int,
        height: Int,
        durationUs: Long,
        frameCount: Int,
        sizeBytes: Long
    ): ProxyResolution {
        val longestSide = maxOf(width.coerceAtLeast(0), height.coerceAtLeast(0))
        // The import default targets the same 1920px working dimension used
        // on devices with a normal heap. Runtime selection is refined to the
        // actual device limit when the viewer opens the project.
        return when {
            longestSide > 3840 -> ProxyResolution.QUARTER
            longestSide > 1920 -> ProxyResolution.HALF
            else -> ProxyResolution.FULL
        }
    }
}
