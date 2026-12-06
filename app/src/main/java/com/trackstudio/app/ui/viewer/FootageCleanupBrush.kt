package com.trackstudio.app.ui.viewer

import android.graphics.Bitmap
import android.graphics.PointF
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Non-destructive, frame-local cleanup operations. Source pixels are sampled from
 * the original frame snapshot so a clone stroke does not recursively smear itself.
 */
internal object FootageCleanupBrush {
    fun sampleColor(bitmap: Bitmap, point: PointF): Int {
        val x = point.x.toInt().coerceIn(0, bitmap.width - 1)
        val y = point.y.toInt().coerceIn(0, bitmap.height - 1)
        return bitmap.getPixel(x, y)
    }

    fun paintColor(bitmap: Bitmap, points: List<PointF>, radius: Float, color: Int): Bitmap {
        return applyStroke(bitmap, bitmap, points, radius, color, null)
    }

    fun cloneTexture(
        bitmap: Bitmap,
        sourceSnapshot: Bitmap,
        points: List<PointF>,
        source: PointF,
        radius: Float
    ): Bitmap {
        if (points.isEmpty()) return bitmap
        return applyStroke(bitmap, sourceSnapshot, points, radius, null, source)
    }

    private fun applyStroke(
        bitmap: Bitmap,
        sampleBitmap: Bitmap,
        points: List<PointF>,
        radiusPx: Float,
        color: Int?,
        cloneSource: PointF?
    ): Bitmap {
        if (points.isEmpty() || bitmap.width <= 0 || bitmap.height <= 0) return bitmap
        val output = bitmap.copy(Bitmap.Config.ARGB_8888, true) ?: return bitmap
        val width = bitmap.width
        val height = bitmap.height
        val pixels = IntArray(width * height)
        val samples = IntArray(sampleBitmap.width * sampleBitmap.height)
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height)
        sampleBitmap.getPixels(samples, 0, sampleBitmap.width, 0, 0, sampleBitmap.width, sampleBitmap.height)
        val radius = radiusPx.coerceIn(2f, 180f)
        val first = points.first()
        val offsetX = (cloneSource?.x ?: 0f) - first.x
        val offsetY = (cloneSource?.y ?: 0f) - first.y
        val step = max(1f, radius * 0.28f)
        val centers = ArrayList<PointF>()
        centers.add(points.first())
        for (i in 1 until points.size) {
            val a = points[i - 1]
            val b = points[i]
            val distance = sqrt((b.x - a.x) * (b.x - a.x) + (b.y - a.y) * (b.y - a.y))
            val count = max(1, ceil(distance / step).toInt())
            for (n in 1..count) {
                val t = n.toFloat() / count
                centers.add(PointF(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t))
            }
        }
        for (center in centers) {
            val left = max(0, (center.x - radius).toInt())
            val right = min(width - 1, (center.x + radius).toInt())
            val top = max(0, (center.y - radius).toInt())
            val bottom = min(height - 1, (center.y + radius).toInt())
            for (y in top..bottom) for (x in left..right) {
                val distance = sqrt((x - center.x) * (x - center.x) + (y - center.y) * (y - center.y))
                if (distance >= radius) continue
                val alpha = ((1f - distance / radius) * 255f).toInt().coerceIn(0, 255)
                val target = if (color != null) color else {
                    val sx = (x + offsetX).toInt()
                    val sy = (y + offsetY).toInt()
                    if (sx !in 0 until sampleBitmap.width || sy !in 0 until sampleBitmap.height) continue
                    samples[sy * sampleBitmap.width + sx]
                }
                val index = y * width + x
                val old = pixels[index]
                val inv = 255 - alpha
                val a = (((target ushr 24) * alpha + (old ushr 24) * inv) / 255)
                val r = ((((target shr 16) and 255) * alpha + ((old shr 16) and 255) * inv) / 255)
                val g = ((((target shr 8) and 255) * alpha + ((old shr 8) and 255) * inv) / 255)
                val b = (((target and 255) * alpha + (old and 255) * inv) / 255)
                pixels[index] = (a shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        output.setPixels(pixels, 0, width, 0, 0, width, height)
        return output
    }
}
