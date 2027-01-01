package com.trackstudio.app.tracking

internal data class PinholeIntrinsics(
    val fx: Double,
    val fy: Double,
    val skew: Double,
    val cx: Double,
    val cy: Double
) {
    fun toRowMajorMatrix(): DoubleArray = doubleArrayOf(
        fx, skew, cx,
        0.0, fy, cy,
        0.0, 0.0, 1.0
    )
}

internal object CameraProjectionMath {
    fun pixelToNormalized(x: Double, y: Double, intrinsics: PinholeIntrinsics): DoubleArray {
        val normalizedY = (y - intrinsics.cy) / intrinsics.fy
        val normalizedX = (x - intrinsics.cx - intrinsics.skew * normalizedY) / intrinsics.fx
        return doubleArrayOf(normalizedX, normalizedY, 1.0)
    }

    fun project(point: DoubleArray, intrinsics: PinholeIntrinsics): DoubleArray {
        val inverseZ = 1.0 / point[2]
        return doubleArrayOf(
            (intrinsics.fx * point[0] + intrinsics.skew * point[1]) * inverseZ + intrinsics.cx,
            intrinsics.fy * point[1] * inverseZ + intrinsics.cy
        )
    }

    fun projectWorldPoint(
        worldX: Double,
        worldY: Double,
        worldZ: Double,
        pose: CameraPose,
        intrinsics: CameraIntrinsics
    ): DoubleArray? {
        if (pose.rotation.size != 9 || pose.translation.size != 3 ||
            !worldX.isFinite() || !worldY.isFinite() || !worldZ.isFinite() ||
            pose.rotation.any { !it.isFinite() } || pose.translation.any { !it.isFinite() } ||
            !intrinsics.fx.isFinite() || intrinsics.fx <= 0.0 ||
            !intrinsics.fy.isFinite() || intrinsics.fy <= 0.0 ||
            !intrinsics.skew.isFinite() || !intrinsics.cx.isFinite() || !intrinsics.cy.isFinite()
        ) return null
        val r = pose.rotation
        val t = pose.translation
        val cameraX = r[0] * worldX + r[1] * worldY + r[2] * worldZ + t[0]
        val cameraY = r[3] * worldX + r[4] * worldY + r[5] * worldZ + t[1]
        val cameraZ = r[6] * worldX + r[7] * worldY + r[8] * worldZ + t[2]
        if (!cameraZ.isFinite() || cameraZ <= 1e-6) return null
        val pixel = project(
            doubleArrayOf(cameraX, cameraY, cameraZ),
            PinholeIntrinsics(intrinsics.fx, intrinsics.fy, intrinsics.skew, intrinsics.cx, intrinsics.cy)
        )
        return pixel.takeIf { it.all(Double::isFinite) }
    }

    fun reprojectionError(
        cameraX: Double,
        cameraY: Double,
        cameraZ: Double,
        observedX: Double,
        observedY: Double,
        intrinsics: PinholeIntrinsics
    ): Double? {
        if (!cameraZ.isFinite() || cameraZ <= 1e-6) return null
        val dx = (intrinsics.fx * cameraX + intrinsics.skew * cameraY) / cameraZ +
            intrinsics.cx - observedX
        val dy = intrinsics.fy * cameraY / cameraZ + intrinsics.cy - observedY
        return kotlin.math.sqrt(dx * dx + dy * dy).takeIf { it.isFinite() }
    }

    fun jacobian(point: DoubleArray, intrinsics: PinholeIntrinsics): Array<DoubleArray> {
        val inverseZ = 1.0 / point[2]
        val inverseZSquared = inverseZ * inverseZ
        return arrayOf(
            doubleArrayOf(
                intrinsics.fx * inverseZ,
                intrinsics.skew * inverseZ,
                -(intrinsics.fx * point[0] + intrinsics.skew * point[1]) * inverseZSquared
            ),
            doubleArrayOf(
                0.0,
                intrinsics.fy * inverseZ,
                -intrinsics.fy * point[1] * inverseZSquared
            )
        )
    }
}
