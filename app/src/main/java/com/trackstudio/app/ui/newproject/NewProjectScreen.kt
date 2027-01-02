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
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.KeyboardArrowLeft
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
import com.trackstudio.app.ui.theme.PanelSurfaceRaised
import com.trackstudio.app.ui.theme.TextDisabled
import com.trackstudio.app.ui.theme.TextPrimary
import com.trackstudio.app.ui.theme.TextSecondary
import com.trackstudio.app.viewmodel.CreationPhase
import com.trackstudio.app.viewmodel.NewProjectEvent
import com.trackstudio.app.viewmodel.NewProjectViewModel

private enum class SettingsTab(
    val label: String,
    val hint: String
) {
    FOOTAGE("Footage", "Pick the clip or image sequence"),
    PROXY("Proxy", "Choose how frames are prepared"),
    PROJECT("Project", "Name it and set the sensor")
}

/**
 * Portrait import flow: three short steps over one scrolling body, with the
 * create action pinned to the bottom where a thumb can reach it.
 */
@Composable
fun NewProjectScreen(
    viewModel: NewProjectViewModel,
    onCancel: () -> Unit,
    onProjectCreated: (ProjectSettings) -> Unit
) {
    val state by viewModel.uiState.collectAsState()

    var selectedTab by remember { mutableStateOf(SettingsTab.FOOTAGE) }

    LaunchedEffect(state.creationPhase) {
        if (state.creationPhase == CreationPhase.GENERATING_PROXIES) {
            selectedTab = SettingsTab.PROXY
        }
    }

    if (state.creationPhase == CreationPhase.DONE) {
        LaunchedEffect(Unit) {
            viewModel.getCompletedProjectSettings()?.let { settings ->
                onProjectCreated(settings)
            }
        }
    }

    val creating = state.creationPhase == CreationPhase.GENERATING_PROXIES ||
        state.creationPhase == CreationPhase.COPYING_VIDEO

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(PanelBackground)
    ) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 10.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(36.dp)
                    .clip(RoundedCornerShape(10.dp))
                    .background(Color(0xFF131A2A))
                    .border(BorderStroke(1.dp, PanelBorder), RoundedCornerShape(10.dp))
                    .clickable(onClick = onCancel),
                contentAlignment = Alignment.Center
            ) {
                Icon(
                    imageVector = Icons.Outlined.KeyboardArrowLeft,
                    contentDescription = "Back",
                    tint = TextPrimary,
                    modifier = Modifier.size(19.dp)
                )
            }
            Column(Modifier.weight(1f)) {
                Text(
                    text = "New Project",
                    color = TextPrimary,
                    fontSize = 15.sp,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    text = selectedTab.hint,
                    color = TextSecondary,
                    fontSize = 9.sp
                )
            }
            Text(
                text = "STEP ${SettingsTab.values().indexOf(selectedTab) + 1} / ${SettingsTab.values().size}",
                color = TextSecondary,
                fontSize = 9.sp
            )
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 10.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            SettingsTab.values().forEach { tab ->
                val selected = tab == selectedTab
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .height(38.dp)
                        .clip(RoundedCornerShape(10.dp))
                        .background(if (selected) AccentPrimary.copy(alpha = 0.18f) else PanelSurfaceRaised.copy(alpha = 0.35f))
                        .border(
                            BorderStroke(1.dp, if (selected) AccentPrimary else PanelBorder),
                            RoundedCornerShape(10.dp)
                        )
                        .clickable { selectedTab = tab },
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = tab.label,
                        color = if (selected) TextPrimary else TextSecondary,
                        fontSize = 11.sp,
                        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal
                    )
                }
            }
        }

        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 10.dp, vertical = 10.dp)
        ) {
            when (selectedTab) {
                SettingsTab.FOOTAGE -> FootagePanel(
                    state = state,
                    onEvent = viewModel::onEvent,
                    modifier = Modifier.fillMaxWidth()
                )
                SettingsTab.PROXY -> ProxyPanel(
                    state = state,
                    onEvent = viewModel::onEvent,
                    creationPhase = state.creationPhase,
                    creationProgress = state.creationProgress,
                    proxyWarning = state.proxyWarning,
                    modifier = Modifier.fillMaxWidth()
                )
                SettingsTab.PROJECT -> ProjectSettingsPanel(
                    state = state,
                    onEvent = viewModel::onEvent,
                    modifier = Modifier.fillMaxWidth()
                )
            }
        }

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(PanelBackground)
                .padding(horizontal = 12.dp, vertical = 10.dp)
        ) {
            if (creating) {
                Text(
                    text = if (state.creationPhase == CreationPhase.COPYING_VIDEO) {
                        "Saving the shared video into this project…"
                    } else {
                        "Preparing proxies…"
                    },
                    color = TextSecondary,
                    fontSize = 10.sp,
                    modifier = Modifier.padding(bottom = 8.dp)
                )
            }
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(50.dp)
                    .clip(RoundedCornerShape(12.dp))
                    .background(if (state.canCreateProject) AccentPrimary else PanelSurfaceRaised)
                    .clickable(enabled = state.canCreateProject) {
                        viewModel.onEvent(NewProjectEvent.CreateProject)
                    },
                contentAlignment = Alignment.Center
            ) {
                Text(
                    text = when {
                        creating -> "Creating…"
                        else -> "Create Project"
                    },
                    color = if (state.canCreateProject) Color.White else TextDisabled,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.SemiBold
                )
            }
            Spacer(Modifier.height(4.dp))
            Text(
                text = "Cancel",
                color = TextSecondary,
                fontSize = 11.sp,
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable(onClick = onCancel)
                    .padding(vertical = 10.dp),
                textAlign = androidx.compose.ui.text.style.TextAlign.Center
            )
        }
    }
}
