package com.trackstudio.app.viewmodel

import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.trackstudio.app.data.io.ImageSequenceImporter
import com.trackstudio.app.data.io.ImportProgress
import com.trackstudio.app.data.io.ProxyGenerator
import com.trackstudio.app.data.io.ProxyProgress
import com.trackstudio.app.data.io.VideoSourceProbe
import com.trackstudio.app.data.io.VideoImportSource
import com.trackstudio.app.data.io.VideoUriAccess
import com.trackstudio.app.data.io.VideoProxyGenerator
import com.trackstudio.app.data.io.VideoProxyPolicy
import com.trackstudio.app.data.io.VideoProjectMediaStore
import com.trackstudio.app.data.model.ProjectSettings
import com.trackstudio.app.data.repository.ProjectRepository
import com.trackstudio.app.util.FileUtils
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.util.UUID

class NewProjectViewModel(
    private val appContext: Context,
    private val importer: ImageSequenceImporter,
    private val proxyGenerator: ProxyGenerator,
    private val videoProxyGenerator: VideoProxyGenerator,
    private val repository: ProjectRepository
) : ViewModel() {

    private val _uiState =
        MutableStateFlow(NewProjectUiState())

    val uiState: StateFlow<NewProjectUiState> =
        _uiState.asStateFlow()

    private val pendingProjectId =
        UUID.randomUUID().toString()

    /**
     * The folder selected through SAF.
     *
     * Stored separately from FootageInfo because FootageInfo describes
     * the imported sequence, while this URI identifies its source.
     */
    private var selectedFolderUri: Uri? = null
    private var selectedVideoUri: Uri? = null
    private var selectedVideoSource: VideoImportSource? = null
    private var selectedVideoRotationDegrees: Int = 0
    private var selectedVideoMustBeCopied: Boolean = false
    private var importJob: Job? = null

    /**
     * Completed project configuration.
     *
     * MainActivity can use this to immediately open the Viewer.
     */
    private var completedProjectSettings: ProjectSettings? = null

    fun getCompletedProjectSettings(): ProjectSettings? {
        return completedProjectSettings
    }

    fun onEvent(event: NewProjectEvent) {

        when (event) {

            is NewProjectEvent.ProjectNameChanged ->
                _uiState.update {
                    it.copy(
                        projectName = event.name
                    )
                }

            is NewProjectEvent.FramesFolderSelected ->
                importFramesFolder(event.folderUri)

            is NewProjectEvent.VideoSelected ->
                importVideo(event.videoUri)

            NewProjectEvent.CancelImport ->
                cancelImport()

            is NewProjectEvent.ProxyEnabledChanged ->
                _uiState.update {
                    it.copy(
                        proxySettings =
                            it.proxySettings.copy(
                                // Video projects play and track directly from the original stream.
                                enabled = if (it.isVideoSource) false else event.enabled
                            )
                    )
                }

            is NewProjectEvent.ProxyResolutionChanged ->
                _uiState.update {
                    it.copy(
                        proxySettings =
                            it.proxySettings.copy(
                                resolution = event.resolution
                            )
                    )
                }

            is NewProjectEvent.ProxyQualityChanged ->
                _uiState.update {
                    it.copy(
                        proxySettings =
                            it.proxySettings.copy(
                                jpegQuality = event.quality
                            )
                    )
                }

            is NewProjectEvent.FrameRateChanged ->
                _uiState.update {
                    it.copy(
                        frameRate = event.fps
                    )
                }

            is NewProjectEvent.SensorWidthChanged ->
                _uiState.update {
                    it.copy(
                        sensorWidthMm = event.mm
                    )
                }

            is NewProjectEvent.ColorSpaceChanged ->
                _uiState.update {
                    it.copy(
                        colorSpace = event.colorSpace
                    )
                }

            NewProjectEvent.CreateProject ->
                createProject()

            NewProjectEvent.DismissError ->
                _uiState.update {
                    it.copy(
                        importError = null
                    )
                }
        }
    }

    private fun importFramesFolder(folderUri: Uri) {
        importJob?.cancel()
        selectedVideoUri = null
        selectedVideoSource = null
        selectedVideoRotationDegrees = 0
        selectedVideoMustBeCopied = false
        takePersistableReadPermission(folderUri)
        _uiState.update {
            it.copy(importPhase = ImportPhase.PROBING, isVideoSource = false, importError = null,
                probingProgress = 0 to 0, probingCurrentName = "")
        }
        importJob = viewModelScope.launch { probeFolder(folderUri) }
    }

    private fun importVideo(videoUri: Uri) {
        importJob?.cancel()
        val accessState = takePersistableVideoReadPermission(videoUri)
        selectedFolderUri = null
        selectedVideoUri = videoUri
        selectedVideoSource = VideoImportSource.fromUri(videoUri)
        selectedVideoMustBeCopied = videoUri.scheme.equals("content", true) &&
            !VideoUriAccess.hasPersistedReadAccess(appContext, videoUri)
        selectedVideoRotationDegrees = 0
        _uiState.update {
            it.copy(importPhase = ImportPhase.PROBING, footage = com.trackstudio.app.data.model.FootageInfo.EMPTY,
                isVideoSource = true, videoInfo = null, importError = null,
                probingProgress = 0 to 0, probingCurrentName = "Reading video stream metadata...")
        }
        importJob = viewModelScope.launch {
            try {
                check(accessState == VideoUriAccess.State.AVAILABLE) {
                    if (accessState == VideoUriAccess.State.DENIED) {
                        "TrackStudio cannot access this video. Please select it again."
                    } else {
                        "This video provider does not allow direct access. Please choose the video from device storage."
                    }
                }
                val info = withContext(Dispatchers.IO) {
                    VideoSourceProbe.probe(appContext, videoUri)
                }
                selectedVideoRotationDegrees = info.rotationDegrees
                val footage = com.trackstudio.app.data.model.FootageInfo(
                    frames = emptyList(), detectedPattern = "VIDEO",
                    width = info.width, height = info.height, frameCount = info.frameCount,
                    totalSizeBytes = info.sizeBytes, isResolutionConsistent = true
                )
                _uiState.update {
                    it.copy(importPhase = ImportPhase.PROBED, footage = footage, videoInfo = info,
                        frameRate = info.frameRate,
                        // Video remains a video source: no JPEG sequence or preview
                        // proxy is generated during import or project creation.
                        proxySettings = it.proxySettings.copy(
                            enabled = false,
                            resolution = VideoProxyPolicy.recommendedResolution(
                                width = info.width,
                                height = info.height,
                                durationUs = info.durationUs,
                                frameCount = info.frameCount,
                                sizeBytes = info.sizeBytes
                            )
                        ),
                        probingProgress = info.frameCount to info.frameCount,
                        probingCurrentName = "Video ready — original video stream will be used directly")
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                _uiState.update {
                    it.copy(importPhase = ImportPhase.FAILED,
                        importError = "Video import failed (${error.javaClass.simpleName}): " +
                            (generateSequence<Throwable>(error) { it.cause }.last().message ?: error.message ?: "Unable to read this video."))
                }
            }
        }
    }

    private suspend fun probeFolder(folderUri: Uri) {
        importer.probeFolder(folderUri).collect { progress ->
            when (progress) {
                is ImportProgress.Probing ->
                    _uiState.update {
                        it.copy(probingProgress = progress.done to progress.total,
                            probingCurrentName = progress.currentName)
                    }
                is ImportProgress.Done -> {
                    selectedFolderUri = folderUri
                    // Image-sequence preview proxies are opt-in. Import and
                    // validation complete without waiting for editor cache generation.
                    _uiState.update {
                        it.copy(importPhase = ImportPhase.PROBED, isVideoSource = false, footage = progress.footage,
                            proxySettings = it.proxySettings.copy(enabled = false))
                    }
                }
                is ImportProgress.Failed ->
                    _uiState.update {
                        it.copy(importPhase = ImportPhase.FAILED, importError = progress.reason)
                    }
            }
        }
    }

    private fun cancelImport() {
        importJob?.cancel()
        importJob = null
        if (selectedVideoUri != null) {
            selectedVideoUri = null
            selectedVideoSource = null
            selectedVideoRotationDegrees = 0
            selectedVideoMustBeCopied = false
            _uiState.update {
                it.copy(importPhase = ImportPhase.IDLE, footage = com.trackstudio.app.data.model.FootageInfo.EMPTY,
                    isVideoSource = false, videoInfo = null, importError = null,
                    probingProgress = 0 to 0, probingCurrentName = "", extractionCurrentName = "")
            }
            return
        }
        _uiState.update {
            it.copy(importPhase = if (it.footage.frameCount > 0) ImportPhase.PROBED else ImportPhase.IDLE,
                importError = null, extractionCurrentName = "", probingCurrentName = "")
        }
    }

    private fun takePersistableReadPermission(
        folderUri: Uri
    ) {
        try {
            appContext.contentResolver.takePersistableUriPermission(
                folderUri,
                Intent.FLAG_GRANT_READ_URI_PERMISSION
            )
        } catch (_: SecurityException) {
            // Keep the original image-sequence import permission behaviour.
        }
    }

    private fun takePersistableVideoReadPermission(videoUri: Uri): VideoUriAccess.State =
        VideoUriAccess.retainReadAccess(
            appContext,
            videoUri,
            Intent.FLAG_GRANT_READ_URI_PERMISSION
        )

    private fun createProject() {

        val state = _uiState.value
        val sourceUri = selectedFolderUri
        val videoUri = selectedVideoUri

        if (
            !state.canCreateProject ||
            (sourceUri == null && videoUri == null)
        ) {
            return
        }

        val settings =
            ProjectSettings(
                id = pendingProjectId,

                projectName =
                    state.projectName.trim(),

                sourceFolderUri =
                    sourceUri?.toString().orEmpty(),

                sourceVideoUri = selectedVideoUri?.toString().orEmpty(),
                videoRotationDegrees = selectedVideoRotationDegrees,

                footage =
                    state.footage,

                proxy =
                    state.proxySettings,

                frameRate =
                    state.frameRate,

                sensorWidthMm =
                    state.sensorWidthMm,

                colorSpace =
                    state.colorSpace
            )

        if (videoUri != null) {
            if (!selectedVideoMustBeCopied) {
                repository.saveProjectMetadata(settings)
                completedProjectSettings = settings
                _uiState.update { it.copy(creationPhase = CreationPhase.DONE, proxyWarning = null) }
                return
            }
            _uiState.update { it.copy(creationPhase = CreationPhase.COPYING_VIDEO, proxyWarning = null) }
            viewModelScope.launch {
                try {
                    val source = selectedVideoSource ?: VideoImportSource.fromUri(videoUri)
                    val displayName = withContext(Dispatchers.IO) {
                        FileUtils.queryNameAndSize(appContext.contentResolver, videoUri).first
                    }
                    val durableUri = VideoProjectMediaStore.copyIntoProject(
                        context = appContext, projectId = settings.id, source = source, displayName = displayName
                    )
                    val durableSettings = settings.copy(sourceVideoUri = durableUri.toString())
                    withContext(Dispatchers.IO) { repository.saveProjectMetadata(durableSettings) }
                    completedProjectSettings = durableSettings
                    _uiState.update { it.copy(creationPhase = CreationPhase.DONE, proxyWarning = null) }
                } catch (cancelled: CancellationException) {
                    throw cancelled
                } catch (error: Exception) {
                    _uiState.update {
                        it.copy(
                            creationPhase = CreationPhase.FAILED,
                            proxyWarning = "Could not store this shared video in the project: " +
                                (error.message ?: "Unknown storage error")
                        )
                    }
                }
            }
            return
        }

        if (!state.proxySettings.enabled) {

            repository.saveProjectMetadata(settings)

            completedProjectSettings = settings

            _uiState.update {
                it.copy(
                    creationPhase = CreationPhase.DONE,
                    proxyWarning = null
                )
            }

            return
        }

        _uiState.update {
            it.copy(
                creationPhase =
                    CreationPhase.GENERATING_PROXIES,

                creationProgress =
                    0 to state.footage.frameCount,
                proxyWarning = null
            )
        }

        // Persist the project before starting the optional proxy stage.
        // A proxy failure must never discard the imported original footage.
        repository.saveProjectMetadata(settings)

        viewModelScope.launch {

            val outputDir =
                FileUtils.proxyDir(
                    context = appContext,
                    projectId = settings.id,
                    subdir = settings.proxy.cacheSubdir
                )

            try {
                val proxyFlow = if (videoUri != null) {
                    videoProxyGenerator.generate(
                        uri = videoUri,
                        frameCount = settings.footage.frameCount,
                        rotationDegrees = settings.videoRotationDegrees,
                        scale = settings.proxy.resolution.scale,
                        jpegQuality = settings.proxy.jpegQuality,
                        outputDir = outputDir
                    )
                } else {
                    proxyGenerator.generate(
                        footage = settings.footage,
                        scale = settings.proxy.resolution.scale,
                        jpegQuality = settings.proxy.jpegQuality,
                        outputDir = outputDir
                    )
                }
                proxyFlow.collect { progress ->

                when (progress) {

                    is ProxyProgress.Generating ->
                        _uiState.update {
                            it.copy(
                                creationProgress =
                                    progress.done to
                                        progress.total
                            )
                        }

                    is ProxyProgress.Done -> {

                        repository.saveProjectMetadata(
                            settings
                        )

                        completedProjectSettings =
                            settings

                        _uiState.update {
                            it.copy(
                                creationPhase =
                                    CreationPhase.DONE
                            )
                        }
                    }

                    is ProxyProgress.Failed -> {
                        // Proxy generation is an optional playback optimization.
                        // Keep the original footage usable and let ViewerFrames fall back to it.
                        repository.saveProjectMetadata(settings)
                        completedProjectSettings = settings
                        _uiState.update {
                            it.copy(
                                creationPhase = CreationPhase.DONE,
                                proxyWarning = "Project created. Proxy generation failed; original footage will be used. ${progress.reason}"
                            )
                        }
                    }
                }
                }
            } catch (error: CancellationException) {
                throw error
            } catch (error: Exception) {
                repository.saveProjectMetadata(settings)
                completedProjectSettings = settings
                _uiState.update {
                    it.copy(
                        creationPhase = CreationPhase.DONE,
                        proxyWarning = "Project created. Proxy generation stopped; original footage will be used. ${error.message ?: "Unknown proxy error"}"
                    )
                }
            }
        }
    }

    class Factory(
        private val appContext: Context
    ) : androidx.lifecycle.ViewModelProvider.Factory {

        @Suppress("UNCHECKED_CAST")
        override fun <T : ViewModel> create(
            modelClass: Class<T>
        ): T {

            val resolver =
                appContext.contentResolver

            return NewProjectViewModel(
                appContext = appContext,

                importer = ImageSequenceImporter(resolver),
                proxyGenerator = ProxyGenerator(resolver),
                videoProxyGenerator = VideoProxyGenerator(appContext),
                repository =
                    ProjectRepository(
                        appContext
                    )
            ) as T
        }
    }
}