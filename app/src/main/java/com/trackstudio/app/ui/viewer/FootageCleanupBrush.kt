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

    fun transformPoints(
        reference: List<PointF>,
        current: List<PointF>,
        points: List<PointF>,
        imageWidth: Int,
        imageHeight: Int
    ): List<PointF> {
        if (reference.isEmpty() || reference.size != current.size || points.isEmpty()) return points
        val width = imageWidth.coerceAtLeast(1).toFloat()
        val height = imageHeight.coerceAtLeast(1).toFloat()
        if (reference.size >= 4) {
            val normalizedReference = reference.map { PointF(it.x / width, it.y / height) }
            val normalizedCurrent = current.map { PointF(it.x / width, it.y / height) }
            val homography = fitHomography(normalizedReference, normalizedCurrent)
            if (homography != null) {
                return points.map { point ->
                    val u = point.x / width
                    val v = point.y / height
                    val denominator = homography[6] * u + homography[7] * v + homography[8]
                    if (!denominator.isFinite() || kotlin.math.abs(denominator) < 1e-9) point else {
                        val x = (homography[0] * u + homography[1] * v + homography[2]) / denominator
                        val y = (homography[3] * u + homography[4] * v + homography[5]) / denominator
                        if (x.isFinite() && y.isFinite()) PointF((x * width).toFloat(), (y * height).toFloat()) else point
                    }
                }
            }
        }

        // With fewer than four matches, use a least-squares similarity transform
        // from every available correspondence (translation, rotation and scale).
        val refX = reference.map { it.x }.average().toFloat()
        val refY = reference.map { it.y }.average().toFloat()
        val curX = current.map { it.x }.average().toFloat()
        val curY = current.map { it.y }.average().toFloat()
        var a = 0.0
        var b = 0.0
        var denominator = 0.0
        for (i in reference.indices) {
            val rx = (reference[i].x - refX).toDouble()
            val ry = (reference[i].y - refY).toDouble()
            val cx = (current[i].x - curX).toDouble()
            val cy = (current[i].y - curY).toDouble()
            a += rx * cx + ry * cy
            b += rx * cy - ry * cx
            denominator += rx * rx + ry * ry
        }
        val magnitude = kotlin.math.hypot(a, b)
        val scale = if (denominator > 1e-8) (magnitude / denominator).toFloat() else 1f
        val cosine = if (magnitude > 1e-8) (a / magnitude).toFloat() else 1f
        val sine = if (magnitude > 1e-8) (b / magnitude).toFloat() else 0f
        return points.map { point ->
            val dx = point.x - refX
            val dy = point.y - refY
            PointF(
                curX + scale * (cosine * dx - sine * dy),
                curY + scale * (sine * dx + cosine * dy)
            )
        }
    }

    private fun fitHomography(reference: List<PointF>, current: List<PointF>): DoubleArray? {
        if (reference.size != current.size || reference.size < 4) return null
        val weights = DoubleArray(reference.size) { 1.0 }
        var solution: DoubleArray? = null
        repeat(4) {
            val normal = Array(8) { DoubleArray(8) }
            val rhs = DoubleArray(8)
            fun accumulate(row: DoubleArray, target: Double, weight: Double) {
                for (r in 0 until 8) {
                    rhs[r] += weight * row[r] * target
                    for (col in 0 until 8) normal[r][col] += weight * row[r] * row[col]
                }
            }
            for (i in reference.indices) {
                val u = reference[i].x.toDouble()
                val v = reference[i].y.toDouble()
                val x = current[i].x.toDouble()
                val y = current[i].y.toDouble()
                val w = weights[i]
                accumulate(doubleArrayOf(u, v, 1.0, 0.0, 0.0, 0.0, -u * x, -v * x), x, w)
                accumulate(doubleArrayOf(0.0, 0.0, 0.0, u, v, 1.0, -u * y, -v * y), y, w)
            }
            val augmented = Array(8) { row -> DoubleArray(9) { col -> if (col == 8) rhs[row] else normal[row][col] } }
            for (column in 0 until 8) {
                var pivot = column
                for (row in column + 1 until 8) {
                    if (kotlin.math.abs(augmented[row][column]) > kotlin.math.abs(augmented[pivot][column])) pivot = row
                }
                if (kotlin.math.abs(augmented[pivot][column]) < 1e-10) return null
                val swap = augmented[column]
                augmented[column] = augmented[pivot]
                augmented[pivot] = swap
                val divisor = augmented[column][column]
                for (col in column until 9) augmented[column][col] /= divisor
                for (row in 0 until 8) {
                    if (row == column) continue
                    val factor = augmented[row][column]
                    for (col in column until 9) augmented[row][col] -= factor * augmented[column][col]
                }
            }
            val h = DoubleArray(9) { index -> if (index == 8) 1.0 else augmented[index][8] }
            solution = h
            val residuals = reference.indices.map { i ->
                val u = reference[i].x.toDouble()
                val v = reference[i].y.toDouble()
                val denominator = h[6] * u + h[7] * v + 1.0
                if (kotlin.math.abs(denominator) < 1e-10) Double.POSITIVE_INFINITY else {
                    val x = (h[0] * u + h[1] * v + h[2]) / denominator
                    val y = (h[3] * u + h[4] * v + h[5]) / denominator
                    kotlin.math.hypot(x - current[i].x, y - current[i].y)
                }
            }
            val finite = residuals.filter { it.isFinite() }.sorted()
            if (finite.isEmpty()) return null
            val cutoff = (finite[finite.size / 2].coerceAtLeast(0.001)) * 1.5
            for (i in weights.indices) {
                val residual = residuals[i]
                weights[i] = if (!residual.isFinite()) 0.0 else if (residual <= cutoff) 1.0 else cutoff / residual
            }
        }
        return solution
    }

    fun paintColor(bitmap: Bitmap, points: List<PointF>, radius: Float, color: Int): Bitmap {
        return applyStroke(bitmap, bitmap, points, radius, color, null)
    }

    /** Applies a paint stroke to a frame buffer already owned by the caller. */
    fun paintColorInPlace(bitmap: Bitmap, points: List<PointF>, radius: Float, color: Int) {
        applyStroke(bitmap, bitmap, points, radius, color, null, copyOutput = false)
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
        cloneSource: PointF?,
        copyOutput: Boolean = true
    ): Bitmap {
        if (points.isEmpty() || bitmap.width <= 0 || bitmap.height <= 0) return bitmap
        val width = bitmap.width
        val height = bitmap.height
        val radius = radiusPx.coerceIn(2f, 180f)
        val first = points.first()
        val offsetX = (cloneSource?.x ?: 0f) - first.x
        val offsetY = (cloneSource?.y ?: 0f) - first.y
        val step = max(1f, radius * 0.28f)
        val centers = ArrayList<PointF>()
        centers.add(first)
        for (i in 1 until points.size) {
            val a = points[i - 1]
            val b = points[i]
            val dx = b.x - a.x
            val dy = b.y - a.y
            val distance = sqrt(dx * dx + dy * dy)
            val count = max(1, ceil(distance / step).toInt())
            for (n in 1..count) {
                val t = n.toFloat() / count
                centers.add(PointF(a.x + dx * t, a.y + dy * t))
            }
        }

        // Process only the stroke's bounding rectangle. The previous implementation
        // copied and read every pixel in the entire frame for each stroke.
        val left = max(0, centers.minOf { it.x }.minus(radius).toInt())
        val top = max(0, centers.minOf { it.y }.minus(radius).toInt())
        val right = min(width - 1, centers.maxOf { it.x }.plus(radius).toInt())
        val bottom = min(height - 1, centers.maxOf { it.y }.plus(radius).toInt())
        if (right < left || bottom < top) return bitmap
        val regionWidth = right - left + 1
        val regionHeight = bottom - top + 1
        val pixels = IntArray(regionWidth * regionHeight)
        bitmap.getPixels(pixels, 0, regionWidth, left, top, regionWidth, regionHeight)

        val sampleLeft = (left + offsetX.toInt()).coerceIn(0, sampleBitmap.width - 1)
        val sampleTop = (top + offsetY.toInt()).coerceIn(0, sampleBitmap.height - 1)
        val sampleRight = (right + offsetX.toInt()).coerceIn(0, sampleBitmap.width - 1)
        val sampleBottom = (bottom + offsetY.toInt()).coerceIn(0, sampleBitmap.height - 1)
        val sampleWidth = max(0, sampleRight - sampleLeft + 1)
        val sampleHeight = max(0, sampleBottom - sampleTop + 1)
        val samples = if (color == null && sampleWidth > 0 && sampleHeight > 0) {
            IntArray(sampleWidth * sampleHeight).also {
                sampleBitmap.getPixels(it, 0, sampleWidth, sampleLeft, sampleTop, sampleWidth, sampleHeight)
            }
        } else IntArray(0)

        val radiusSquared = radius * radius
        // Build a feathered alpha mask from all interpolated stroke centres.
        // Overlapping brush dabs keep the strongest coverage instead of repeatedly
        // blending the same pixel, which avoids dark blobs and uneven edges.
        val alphaMask = IntArray(regionWidth * regionHeight)
        for (center in centers) {
            val minY = max(top, (center.y - radius).toInt())
            val maxY = min(bottom, (center.y + radius).toInt())
            val minX = max(left, (center.x - radius).toInt())
            val maxX = min(right, (center.x + radius).toInt())
            for (y in minY..maxY) for (x in minX..maxX) {
                val dx = x - center.x
                val dy = y - center.y
                val distanceSquared = dx * dx + dy * dy
                if (distanceSquared >= radiusSquared) continue
                val alpha = ((1f - sqrt(distanceSquared) / radius) * 255f).toInt().coerceIn(0, 255)
                val index = (y - top) * regionWidth + (x - left)
                if (alpha > alphaMask[index]) alphaMask[index] = alpha
            }
        }
        for (index in alphaMask.indices) {
            val alpha = alphaMask[index]
            if (alpha <= 0) continue
            val x = left + index % regionWidth
            val y = top + index / regionWidth
            val target = if (color != null) color else {
                val sx = (x + offsetX).toInt()
                val sy = (y + offsetY).toInt()
                if (sx !in 0 until sampleBitmap.width || sy !in 0 until sampleBitmap.height) continue
                val sampleX = sx - sampleLeft
                val sampleY = sy - sampleTop
                if (sampleX !in 0 until sampleWidth || sampleY !in 0 until sampleHeight) continue
                samples[sampleY * sampleWidth + sampleX]
            }
            val old = pixels[index]
            val inverse = 255 - alpha
            val a = (((target ushr 24) * alpha + (old ushr 24) * inverse) / 255)
            val r = ((((target shr 16) and 255) * alpha + ((old shr 16) and 255) * inverse) / 255)
            val g = ((((target shr 8) and 255) * alpha + ((old shr 8) and 255) * inverse) / 255)
            val b = (((target and 255) * alpha + (old and 255) * inverse) / 255)
            pixels[index] = (a shl 24) or (r shl 16) or (g shl 8) or b
        }
        val output = if (copyOutput) bitmap.copy(Bitmap.Config.ARGB_8888, true) ?: return bitmap else bitmap
        output.setPixels(pixels, 0, regionWidth, left, top, regionWidth, regionHeight)
        return output
    }
}
