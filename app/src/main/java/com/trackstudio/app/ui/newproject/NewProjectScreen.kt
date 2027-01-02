package com.trackstudio.app.ui.newproject

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ArrowBack
import androidx.compose.material.icons.outlined.FolderOpen
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.VideoFile
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.trackstudio.app.data.model.ProjectSettings
import com.trackstudio.app.ui.newproject.components.FootagePanel
import com.trackstudio.app.ui.newproject.components.ProjectSettingsPanel
import com.trackstudio.app.ui.newproject.components.ProxyPanel
import com.trackstudio.app.ui.theme.AccentPrimary
import com.trackstudio.app.ui.theme.PanelBackground
import com.trackstudio.app.ui.theme.PanelBorder
import com.trackstudio.app.ui.theme.PanelSurface
import com.trackstudio.app.ui.theme.PanelSurfaceRaised
import com.trackstudio.app.ui.theme.TextDisabled
import com.trackstudio.app.ui.theme.TextPrimary
import com.trackstudio.app.ui.theme.TextSecondary
import com.trackstudio.app.viewmodel.CreationPhase
import com.trackstudio.app.viewmodel.NewProjectEvent
import com.trackstudio.app.viewmodel.NewProjectViewModel

private enum class ProjectTab(val label: String, val subtitle: String) {
    IMPORT("Import", "Choose a video or image sequence"),
    PROXY("Proxy", "Configure optional preview proxies"),
    PROJECT("Project", "Set the project details")
}

/** New-project flow with distinct Import, Proxy and Project tabs. */
@Composable
fun NewProjectScreen(
    viewModel: NewProjectViewModel,
    onCancel: () -> Unit,
    onProjectCreated: (ProjectSettings) -> Unit
) {
    val state by viewModel.uiState.collectAsState()
    var selectedTab by remember { mutableStateOf(ProjectTab.IMPORT) }

    LaunchedEffect(state.creationPhase) {
        if (state.creationPhase == CreationPhase.GENERATING_PROXIES) selectedTab = ProjectTab.PROXY
    }

    if (state.creationPhase == CreationPhase.DONE) {
        LaunchedEffect(Unit) {
            viewModel.getCompletedProjectSettings()?.let(onProjectCreated)
        }
    }

    val creating = state.creationPhase == CreationPhase.GENERATING_PROXIES ||
        state.creationPhase == CreationPhase.COPYING_VIDEO
    val canCreate = state.canCreateProject && !creating

    Column(modifier = Modifier.fillMaxSize().background(PanelBackground)) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 14.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(42.dp)
                    .clip(RoundedCornerShape(13.dp))
                    .background(PanelSurfaceRaised)
                    .border(BorderStroke(1.dp, PanelBorder), RoundedCornerShape(13.dp))
                    .clickable(onClick = onCancel),
                contentAlignment = Alignment.Center
            ) {
                Icon(Icons.Outlined.ArrowBack, contentDescription = "Back", tint = TextPrimary, modifier = Modifier.size(20.dp))
            }
            Column(Modifier.weight(1f)) {
                Text("New Project", color = TextPrimary, fontSize = 19.sp, fontWeight = FontWeight.Bold)
                Text(selectedTab.subtitle, color = TextSecondary, fontSize = 10.sp)
            }
            Text(
                "${ProjectTab.values().indexOf(selectedTab) + 1} / ${ProjectTab.values().size}",
                color = AccentPrimary,
                fontSize = 11.sp,
                fontWeight = FontWeight.Bold
            )
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp)
                .clip(RoundedCornerShape(13.dp))
                .background(PanelSurface)
                .border(1.dp, PanelBorder, RoundedCornerShape(13.dp))
                .padding(4.dp),
            horizontalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            ProjectTab.values().forEach { tab ->
                val selected = tab == selectedTab
                Row(
                    modifier = Modifier
                        .weight(1f)
                        .height(42.dp)
                        .clip(RoundedCornerShape(10.dp))
                        .background(if (selected) AccentPrimary else Color.Transparent)
                        .clickable { selectedTab = tab }
                        .padding(horizontal = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.Center
                ) {
                    val icon = when (tab) {
                        ProjectTab.IMPORT -> Icons.Outlined.VideoFile
                        ProjectTab.PROXY -> Icons.Outlined.FolderOpen
                        ProjectTab.PROJECT -> Icons.Outlined.Settings
                    }
                    Icon(icon, contentDescription = null, tint = if (selected) Color.White else TextSecondary, modifier = Modifier.size(15.dp))
                    Text(
                        tab.label,
                        color = if (selected) Color.White else TextSecondary,
                        fontSize = 10.sp,
                        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
                        modifier = Modifier.padding(start = 5.dp)
                    )
                }
            }
        }

        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp, vertical = 14.dp)
        ) {
            when (selectedTab) {
                ProjectTab.IMPORT -> FootagePanel(state = state, onEvent = viewModel::onEvent, modifier = Modifier.fillMaxWidth())
                ProjectTab.PROXY -> ProxyPanel(
                    state = state,
                    onEvent = viewModel::onEvent,
                    creationPhase = state.creationPhase,
                    creationProgress = state.creationProgress,
                    proxyWarning = state.proxyWarning,
                    modifier = Modifier.fillMaxWidth()
                )
                ProjectTab.PROJECT -> ProjectSettingsPanel(state = state, onEvent = viewModel::onEvent, modifier = Modifier.fillMaxWidth())
            }
        }

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(PanelBackground)
                .border(BorderStroke(1.dp, PanelBorder))
                .padding(horizontal = 16.dp, vertical = 12.dp)
        ) {
            if (creating) {
                Text(
                    if (state.creationPhase == CreationPhase.COPYING_VIDEO) "Copying the selected video into the project…" else "Generating preview proxies…",
                    color = TextSecondary,
                    fontSize = 10.sp,
                    modifier = Modifier.padding(bottom = 9.dp)
                )
            }
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(54.dp)
                    .clip(RoundedCornerShape(14.dp))
                    .background(if (canCreate) AccentPrimary else PanelSurfaceRaised)
                    .clickable(enabled = canCreate) { viewModel.onEvent(NewProjectEvent.CreateProject) },
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.Center
            ) {
                Text(
                    if (creating) "Creating Project…" else "Create Project",
                    color = if (canCreate) Color.White else TextDisabled,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Bold
                )
            }
            Text(
                "Cancel",
                color = TextSecondary,
                fontSize = 11.sp,
                modifier = Modifier.align(Alignment.CenterHorizontally).clickable(onClick = onCancel).padding(top = 11.dp, bottom = 2.dp)
            )
        }
    }
}
