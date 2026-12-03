package com.trackstudio.app.viewmodel

import android.content.Context
import com.trackstudio.app.motion.model.MotionPoint
import com.trackstudio.app.motion.model.MotionSearchMode
import com.trackstudio.app.motion.model.MotionTrackObservation
import com.trackstudio.app.motion.model.MotionTrackStatus
import com.trackstudio.app.tracking.PlanarPoint
import com.trackstudio.app.util.FileUtils
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/** Durable, project-scoped storage for editable Motion and Planar tracking data. */
internal object EditorTrackingResultStore {
    data class Snapshot(
        val motionPoints: List<MotionPoint>,
        val motionObservationsByFrame: Map<Int, List<MotionTrackObservation>>,
        val motionStartFrame: Int,
        val motionTrackingProgress: Float,
        val planarTrackingProgress: Float,
        val lastCompletedTrackingMode: String?,
        val planarBoundariesByFrame: Map<Int, List<PlanarPoint>>,
        val planarDraftPoints: List<PlanarPoint>,
        val planarManualPoints: List<PlanarPoint>,
        val planarObjectOffsetXDp: Float,
        val planarObjectOffsetYDp: Float,
        val planarObjectRotationX: Float,
        val planarObjectRotationY: Float
    )

    private fun file(context: Context, projectId: String) =
        File(FileUtils.projectCacheDir(context, projectId), "editor_tracking.json")

    @Synchronized
    fun save(context: Context, projectId: String, snapshot: Snapshot) {
        if (projectId.isBlank()) return
        val json = JSONObject().apply {
            put("version", 1)
            put("motionStartFrame", snapshot.motionStartFrame)
            put("motionTrackingProgress", snapshot.motionTrackingProgress.toDouble())
            put("planarTrackingProgress", snapshot.planarTrackingProgress.toDouble())
            put("lastCompletedTrackingMode", snapshot.lastCompletedTrackingMode ?: JSONObject.NULL)
            put("motionPoints", JSONArray().apply {
                snapshot.motionPoints.forEach { point ->
                    put(JSONObject().apply {
                        put("id", point.id)
                        put("x", point.x.toDouble())
                        put("y", point.y.toDouble())
                        put("radius", point.searchRadiusPx.toDouble())
                        put("mode", point.searchMode.name)
                    })
                }
            })
            put("motionObservations", JSONArray().apply {
                snapshot.motionObservationsByFrame.toSortedMap().forEach { (frame, observations) ->
                    observations.forEach { observation ->
                        put(JSONObject().apply {
                            put("frame", frame)
                            put("id", observation.pointId)
                            put("x", observation.x.toDouble())
                            put("y", observation.y.toDouble())
                            put("confidence", observation.confidence.toDouble())
                            put("status", observation.status.name)
                        })
                    }
                }
            })
            fun points(values: List<PlanarPoint>) = JSONArray().apply {
                values.forEach { put(JSONArray().put(it.x).put(it.y)) }
            }
            put("planarBoundaries", JSONArray().apply {
                snapshot.planarBoundariesByFrame.toSortedMap().forEach { (frame, boundary) ->
                    put(JSONObject().put("frame", frame).put("points", points(boundary)))
                }
            })
            put("planarDraft", points(snapshot.planarDraftPoints))
            put("planarManual", points(snapshot.planarManualPoints))
            put("objectTransform", JSONObject().apply {
                put("x", snapshot.planarObjectOffsetXDp.toDouble())
                put("y", snapshot.planarObjectOffsetYDp.toDouble())
                put("rotationX", snapshot.planarObjectRotationX.toDouble())
                put("rotationY", snapshot.planarObjectRotationY.toDouble())
            })
        }
        val destination = file(context, projectId)
        destination.parentFile?.mkdirs()
        val temporary = File(destination.parentFile, destination.name + ".tmp")
        val backup = File(destination.parentFile, destination.name + ".bak")
        temporary.writeText(json.toString())
        if (backup.exists() && !backup.delete()) {
            temporary.delete()
            error("Could not clear the previous editor tracking backup.")
        }
        if (destination.exists() && !destination.renameTo(backup)) {
            temporary.delete()
            error("Could not preserve the previous editor tracking data.")
        }
        if (!temporary.renameTo(destination)) {
            temporary.delete()
            if (backup.exists()) backup.renameTo(destination)
            error("Could not save editor tracking data.")
        }
        backup.delete()
    }

    @Synchronized
    fun load(context: Context, projectId: String): Snapshot? {
        if (projectId.isBlank()) return null
        val source = file(context, projectId)
        val backup = File(source.parentFile, source.name + ".bak")
        if (!source.isFile && backup.isFile) backup.renameTo(source)
        if (!source.isFile) return null
        return runCatching {
            val json = JSONObject(source.readText())
            require(json.optInt("version", 0) == 1)
            val motionPoints = mutableListOf<MotionPoint>()
            val pointArray = json.optJSONArray("motionPoints") ?: JSONArray()
            for (i in 0 until pointArray.length()) {
                val point = pointArray.getJSONObject(i)
                motionPoints += MotionPoint(
                    id = point.getString("id"),
                    x = point.getDouble("x").toFloat(),
                    y = point.getDouble("y").toFloat(),
                    searchRadiusPx = point.optDouble("radius", 36.0).toFloat(),
                    searchMode = runCatching {
                        MotionSearchMode.valueOf(point.optString("mode", MotionSearchMode.POINT.name))
                    }.getOrDefault(MotionSearchMode.POINT)
                )
            }
            val observations = linkedMapOf<Int, MutableList<MotionTrackObservation>>()
            val observationArray = json.optJSONArray("motionObservations") ?: JSONArray()
            for (i in 0 until observationArray.length()) {
                val item = observationArray.getJSONObject(i)
                val frame = item.getInt("frame")
                observations.getOrPut(frame) { mutableListOf() } += MotionTrackObservation(
                    pointId = item.getString("id"),
                    frameIndex = frame,
                    x = item.getDouble("x").toFloat(),
                    y = item.getDouble("y").toFloat(),
                    confidence = item.optDouble("confidence", 1.0).toFloat().coerceIn(0f, 1f),
                    status = runCatching {
                        MotionTrackStatus.valueOf(item.optString("status", MotionTrackStatus.TRACKED.name))
                    }.getOrDefault(MotionTrackStatus.TRACKED)
                )
            }
            fun readPoints(array: JSONArray?): List<PlanarPoint> {
                val result = mutableListOf<PlanarPoint>()
                if (array == null) return result
                for (i in 0 until array.length()) {
                    val pair = array.getJSONArray(i)
                    result += PlanarPoint(pair.getDouble(0), pair.getDouble(1))
                }
                return result
            }
            val boundaries = linkedMapOf<Int, List<PlanarPoint>>()
            val boundaryArray = json.optJSONArray("planarBoundaries") ?: JSONArray()
            for (i in 0 until boundaryArray.length()) {
                val item = boundaryArray.getJSONObject(i)
                boundaries[item.getInt("frame")] = readPoints(item.optJSONArray("points"))
            }
            val transform = json.optJSONObject("objectTransform") ?: JSONObject()
            Snapshot(
                motionPoints = motionPoints,
                motionObservationsByFrame = observations.mapValues { it.value.toList() },
                motionStartFrame = json.optInt("motionStartFrame", 0),
                motionTrackingProgress = json.optDouble("motionTrackingProgress", 0.0).toFloat().coerceIn(0f, 1f),
                planarTrackingProgress = json.optDouble("planarTrackingProgress", 0.0).toFloat().coerceIn(0f, 1f),
                lastCompletedTrackingMode = json.optString("lastCompletedTrackingMode").takeIf { it.isNotBlank() && it != "null" },
                planarBoundariesByFrame = boundaries,
                planarDraftPoints = readPoints(json.optJSONArray("planarDraft")),
                planarManualPoints = readPoints(json.optJSONArray("planarManual")),
                planarObjectOffsetXDp = transform.optDouble("x", 0.0).toFloat(),
                planarObjectOffsetYDp = transform.optDouble("y", 0.0).toFloat(),
                planarObjectRotationX = transform.optDouble("rotationX", 0.0).toFloat(),
                planarObjectRotationY = transform.optDouble("rotationY", 0.0).toFloat()
            )
        }.getOrNull()
    }
}
