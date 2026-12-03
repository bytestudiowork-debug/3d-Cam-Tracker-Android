package com.trackstudio.app.planar

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class SurfaceRegionTest {
    @Test
    fun acceptsPolygonAndComputesItsArea() {
        val polygon = SurfaceRegion(
            listOf(
                SurfaceFeaturePoint(0.0, 0.0),
                SurfaceFeaturePoint(100.0, 0.0),
                SurfaceFeaturePoint(100.0, 60.0),
                SurfaceFeaturePoint(0.0, 60.0)
            )
        )
        assertEquals(6000.0, SurfaceRegion.area(polygon.vertices), 0.001)
    }

    @Test
    fun rejectsTooFewVertices() {
        assertThrows(IllegalArgumentException::class.java) {
            SurfaceRegion(listOf(SurfaceFeaturePoint(0.0, 0.0), SurfaceFeaturePoint(10.0, 0.0)))
        }
    }

    @Test
    fun rejectsDegeneratePolygon() {
        assertThrows(IllegalArgumentException::class.java) {
            SurfaceRegion(
                listOf(
                    SurfaceFeaturePoint(0.0, 0.0),
                    SurfaceFeaturePoint(10.0, 0.0),
                    SurfaceFeaturePoint(20.0, 0.0)
                )
            )
        }
    }

    @Test
    fun rejectsNonFiniteCoordinates() {
        assertThrows(IllegalArgumentException::class.java) {
            SurfaceFeaturePoint(Double.NaN, 2.0)
        }
    }
}
