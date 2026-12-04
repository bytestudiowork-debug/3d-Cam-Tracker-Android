package com.trackstudio.app.tracking

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class PlanarSurfacePointInitializationTest {

    @Test
    fun convexHullUsesDistributedManualPointsAndDropsInteriorPoints() {
        val surface = PlanarSurface.fromPoints(
            listOf(
                PlanarPoint(10.0, 10.0),
                PlanarPoint(110.0, 10.0),
                PlanarPoint(110.0, 90.0),
                PlanarPoint(10.0, 90.0),
                PlanarPoint(55.0, 45.0),
                PlanarPoint(60.0, 30.0)
            )
        )

        assertEquals(4, surface.boundary.size)
        assertTrue(surface.boundary.any { it == PlanarPoint(10.0, 10.0) })
        assertTrue(surface.boundary.any { it == PlanarPoint(110.0, 10.0) })
        assertTrue(surface.boundary.any { it == PlanarPoint(110.0, 90.0) })
        assertTrue(surface.boundary.any { it == PlanarPoint(10.0, 90.0) })
    }

    @Test
    fun pointInitializationRejectsFewerThanFourPoints() {
        assertThrows(IllegalArgumentException::class.java) {
            PlanarSurface.fromPoints(
                listOf(PlanarPoint(0.0, 0.0), PlanarPoint(100.0, 0.0), PlanarPoint(0.0, 100.0))
            )
        }
    }

    @Test
    fun pointInitializationRejectsCollinearPoints() {
        assertThrows(IllegalArgumentException::class.java) {
            PlanarSurface.fromPoints(
                listOf(
                    PlanarPoint(0.0, 0.0),
                    PlanarPoint(10.0, 10.0),
                    PlanarPoint(20.0, 20.0),
                    PlanarPoint(30.0, 30.0)
                )
            )
        }
    }
}
