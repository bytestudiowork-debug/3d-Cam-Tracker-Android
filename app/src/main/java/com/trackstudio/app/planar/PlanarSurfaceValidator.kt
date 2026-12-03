package com.trackstudio.app.planar

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max

/** Rejects implausible transforms before they can move the displayed planar surface. */
internal object PlanarSurfaceValidator {
    private const val MINIMUM_AREA_RATIO = 0.25
    private const val MAXIMUM_AREA_RATIO = 4.0
    private const val MINIMUM_EDGE_SCALE = 0.30
    private const val MAXIMUM_EDGE_SCALE = 3.30
    private const val MAXIMUM_FRAME_SHIFT_RATIO = 0.10
    private const val MINIMUM_FRAME_SHIFT_RATIO = 0.025
    private const val MAXIMUM_SURFACE_SHIFT_RATIO = 0.25
    private const val MAXIMUM_CORNER_SHIFT_MULTIPLIER = 1.75
    private const val FRAME_MARGIN = 0.05
    private const val EPSILON = 1e-7

    fun isPlausible(previous: SurfaceRegion, next: SurfaceRegion, frameWidth: Int, frameHeight: Int): Boolean {
        if (frameWidth <= 0 || frameHeight <= 0) return false
        val old = previous.vertices
        val current = next.vertices
        if (old.size < 3 || current.size != old.size || !isSimplePolygon(current)) return false
        val oldSignedArea = signedArea(old)
        val newSignedArea = signedArea(current)
        if (oldSignedArea * newSignedArea <= 0.0) return false
        val areaRatio = abs(newSignedArea / oldSignedArea)
        if (!areaRatio.isFinite() || areaRatio !in MINIMUM_AREA_RATIO..MAXIMUM_AREA_RATIO) return false

        val frameDiagonal = hypot(frameWidth.toDouble(), frameHeight.toDouble())
        val maximumCenterShift = minOf(
            frameDiagonal * MAXIMUM_FRAME_SHIFT_RATIO,
            max(frameDiagonal * MINIMUM_FRAME_SHIFT_RATIO, boundsDiagonal(old) * MAXIMUM_SURFACE_SHIFT_RATIO)
        )
        if (distance(centroid(old), centroid(current)) > maximumCenterShift) return false

        for (index in old.indices) {
            val oldEdge = distance(old[index], old[(index + 1) % old.size])
            val newEdge = distance(current[index], current[(index + 1) % current.size])
            if (oldEdge <= EPSILON) return false
            val scale = newEdge / oldEdge
            if (!scale.isFinite() || scale !in MINIMUM_EDGE_SCALE..MAXIMUM_EDGE_SCALE) return false
            if (distance(old[index], current[index]) > maximumCenterShift * MAXIMUM_CORNER_SHIFT_MULTIPLIER) return false
        }
        return current.all { point ->
            point.x >= -frameWidth * FRAME_MARGIN && point.x <= frameWidth * (1.0 + FRAME_MARGIN) &&
                point.y >= -frameHeight * FRAME_MARGIN && point.y <= frameHeight * (1.0 + FRAME_MARGIN)
        }
    }

    private fun centroid(points: List<SurfaceFeaturePoint>) = SurfaceFeaturePoint(
        points.map { it.x }.average(), points.map { it.y }.average()
    )
    private fun boundsDiagonal(points: List<SurfaceFeaturePoint>): Double =
        hypot(points.maxOf { it.x } - points.minOf { it.x }, points.maxOf { it.y } - points.minOf { it.y })
    private fun signedArea(points: List<SurfaceFeaturePoint>): Double =
        points.indices.sumOf { i ->
            val next = points[(i + 1) % points.size]
            points[i].x * next.y - next.x * points[i].y
        } * 0.5
    private fun distance(a: SurfaceFeaturePoint, b: SurfaceFeaturePoint): Double = hypot(a.x - b.x, a.y - b.y)

    private fun isSimplePolygon(points: List<SurfaceFeaturePoint>): Boolean {
        for (i in points.indices) for (j in i + 1 until points.size) {
            val iNext = (i + 1) % points.size
            val jNext = (j + 1) % points.size
            if (iNext == j || jNext == i) continue
            if (segmentsIntersect(points[i], points[iNext], points[j], points[jNext])) return false
        }
        return true
    }

    private fun segmentsIntersect(a: SurfaceFeaturePoint, b: SurfaceFeaturePoint, c: SurfaceFeaturePoint, d: SurfaceFeaturePoint): Boolean {
        fun orient(p: SurfaceFeaturePoint, q: SurfaceFeaturePoint, r: SurfaceFeaturePoint) =
            (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x)
        fun onSegment(p: SurfaceFeaturePoint, q: SurfaceFeaturePoint, r: SurfaceFeaturePoint) =
            q.x >= minOf(p.x, r.x) - EPSILON && q.x <= maxOf(p.x, r.x) + EPSILON &&
                q.y >= minOf(p.y, r.y) - EPSILON && q.y <= maxOf(p.y, r.y) + EPSILON
        val o1 = orient(a, b, c); val o2 = orient(a, b, d)
        val o3 = orient(c, d, a); val o4 = orient(c, d, b)
        if (((o1 > EPSILON && o2 < -EPSILON) || (o1 < -EPSILON && o2 > EPSILON)) &&
            ((o3 > EPSILON && o4 < -EPSILON) || (o3 < -EPSILON && o4 > EPSILON))) return true
        return (abs(o1) <= EPSILON && onSegment(a, c, b)) ||
            (abs(o2) <= EPSILON && onSegment(a, d, b)) ||
            (abs(o3) <= EPSILON && onSegment(c, a, d)) ||
            (abs(o4) <= EPSILON && onSegment(c, b, d))
    }
}
