package com.trackstudio.app.data.io

import android.content.Context
import android.app.ActivityManager
import android.os.Build
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Resolution selection is constrained by the project preset and the actual
 * per-pipeline memory budget. It deliberately returns independent working
 * sizes for preview, tracking and stabilization.
 */
object VideoWorkingResolutionPolicy {
    enum class Preset(val longestEdge: Int) {
        P480(854), P720(1280), P1080(1920), P1440(2560), P4K(3840)
    }

    data class Size(val width: Int, val height: Int) {
        val pixels: Long get() = width.toLong() * height.toLong()
    }

    data class Budgets(
        val maxFrameBytes: Long,
        val maxPixels: Long,
        val maxFramesInFlight: Int
    )

    data class WorkingSizes(
        val preview: Size,
        val tracking: Size,
        val stabilization: Size
    )

    fun budgets(context: Context, pipeline: Pipeline): Budgets {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val memoryClassMb = am.memoryClass.coerceAtLeast(64)
        val lowRam = if (Build.VERSION.SDK_INT >= 19) am.isLowRamDevice else true
        val availableBudget = (memoryClassMb.toLong() * 1024L * 1024L) /
            if (lowRam) 12L else 8L
        val pipelineShare = when (pipeline) {
            Pipeline.PREVIEW -> 1L
            Pipeline.TRACKING -> 2L
            Pipeline.STABILIZATION -> 3L
        }
        val maxBytes = (availableBudget / pipelineShare).coerceIn(2L * 1024L * 1024L, 48L * 1024L * 1024L)
        val bytesPerPixel = 4L
        val framesInFlight = if (lowRam) 2 else 4
        // maxBytes is the whole pipeline allowance, not a per-frame allowance.
        return Budgets(
            maxFrameBytes = maxBytes,
            maxPixels = maxBytes / bytesPerPixel / framesInFlight,
            maxFramesInFlight = framesInFlight
        )
    }

    fun workingSizes(
        sourceWidth: Int,
        sourceHeight: Int,
        preset: Preset,
        previewBudget: Budgets,
        trackingBudget: Budgets,
        stabilizationBudget: Budgets
    ): WorkingSizes {
        val base = fit(sourceWidth, sourceHeight, preset.longestEdge)
        return WorkingSizes(
            preview = clamp(base, previewBudget),
            tracking = clamp(base, trackingBudget),
            stabilization = clamp(base, stabilizationBudget)
        )
    }

    private fun fit(width: Int, height: Int, longestEdge: Int): Size {
        val w = width.coerceAtLeast(1)
        val h = height.coerceAtLeast(1)
        val scale = min(1f, longestEdge.toFloat() / max(w, h).toFloat())
        return Size(
            max(1, (w * scale).roundToInt()),
            max(1, (h * scale).roundToInt())
        )
    }

    private fun clamp(size: Size, budget: Budgets): Size {
        if (size.pixels <= budget.maxPixels) return size
        val scale = kotlin.math.sqrt(budget.maxPixels.toDouble() / size.pixels.toDouble()).toFloat()
        return Size(
            max(1, (size.width * scale).roundToInt()),
            max(1, (size.height * scale).roundToInt())
        )
    }

    enum class Pipeline { PREVIEW, TRACKING, STABILIZATION }
}
