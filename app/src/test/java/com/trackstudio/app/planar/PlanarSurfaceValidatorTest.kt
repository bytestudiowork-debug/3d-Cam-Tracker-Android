package com.trackstudio.app.planar

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class PlanarSurfaceValidatorTest {
    private fun rectangle(l: Double, t: Double, r: Double, b: Double) = SurfaceRegion(
        listOf(SurfaceFeaturePoint(l, t), SurfaceFeaturePoint(r, t), SurfaceFeaturePoint(r, b), SurfaceFeaturePoint(l, b))
    )

    @Test fun acceptsSmallTranslation() {
        assertTrue(PlanarSurfaceValidator.isPlausible(rectangle(100.0,100.0,300.0,250.0), rectangle(125.0,110.0,325.0,260.0), 640, 480))
    }

    @Test fun rejectsSuddenLargeJump() {
        assertFalse(PlanarSurfaceValidator.isPlausible(rectangle(100.0,100.0,300.0,250.0), rectangle(420.0,100.0,620.0,250.0), 640, 480))
    }

    @Test fun rejectsExtremeScaleChange() {
        assertFalse(PlanarSurfaceValidator.isPlausible(rectangle(100.0,100.0,200.0,180.0), rectangle(100.0,100.0,430.0,364.0), 640, 480))
    }

    @Test fun rejectsSelfIntersectingBoundary() {
        val bowTie = SurfaceRegion(listOf(
            SurfaceFeaturePoint(100.0,100.0), SurfaceFeaturePoint(300.0,250.0),
            SurfaceFeaturePoint(250.0,100.0), SurfaceFeaturePoint(100.0,250.0)
        ))
        assertFalse(PlanarSurfaceValidator.isPlausible(rectangle(100.0,100.0,300.0,250.0), bowTie, 640, 480))
    }
}
