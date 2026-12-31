package com.trackstudio.app.tracking

import org.junit.Assert.assertArrayEquals
import org.junit.Test

class CameraPoseGeometryTest {

    @Test
    fun cameraCenterIsNegativeInverseRotationTimesTranslation() {
        // 90-degree rotation around Z, with camera center (2, 3, 4).
        val rotation = doubleArrayOf(
            0.0, -1.0, 0.0,
            1.0, 0.0, 0.0,
            0.0, 0.0, 1.0
        )
        val translation = doubleArrayOf(3.0, -2.0, -4.0)
        val pose = CameraPose(
            frameIndex = 7,
            rotation = rotation,
            translation = translation,
            status = CameraPoseStatus.PNP_REGISTERED
        )

        assertArrayEquals(
            doubleArrayOf(2.0, 3.0, 4.0),
            CameraPoseGeometry.cameraCenterWorld(pose),
            1e-9
        )
    }

    @Test
    fun cameraVectorToWorldUsesTransposeOfWorldToCameraRotation() {
        val rotation = doubleArrayOf(
            0.0, -1.0, 0.0,
            1.0, 0.0, 0.0,
            0.0, 0.0, 1.0
        )

        assertArrayEquals(
            doubleArrayOf(2.0, -1.0, 3.0),
            CameraPoseGeometry.cameraVectorToWorld(rotation, 1.0, 2.0, 3.0),
            1e-9
        )
    }
}
