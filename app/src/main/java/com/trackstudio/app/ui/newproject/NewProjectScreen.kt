package com.trackstudio.app.ui.newproject

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.ui.draw.clip
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Divider
import androidx.compose.material3.MaterialTheme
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import com.trackstudio.app.data.model.ProjectSettings
import com.trackstudio.app.ui.common.DesktopButton
import com.trackstudio.app.ui.newproject.components.FootagePanel
import com.trackstudio.app.ui.newproject.components.ProjectSettingsPanel
import com.trackstudio.app.ui.newproject.components.ProxyPanel
import com.trackstudio.app.ui.theme.AccentPrimary
import com.trackstudio.app.ui.theme.PanelBackground
import com.trackstudio.app.ui.theme.PanelBorder
import com.trackstudio.app.ui.theme.PanelSurfaceRaised
import com.trackstudio.app.ui.theme.TextPrimary
import com.trackstudio.app.ui.theme.TextSecondary
import com.trackstudio.app.viewmodel.CreationPhase
import com.trackstudio.app.viewmodel.NewProjectEvent
import com.trackstudio.app.viewmodel.NewProjectViewModel

private enum class SettingsTab(
    val label: String
) {
    FOOTAGE("Footage"),
    PROXY("Proxy"),
    PROJECT("Project")
}

@Composable
fun NewProjectScreen(
    viewModel: NewProjectViewModel,
    onCancel: () -> Unit,
    onProjectCreated: (ProjectSettings) -> Unit
) {
    val state by viewModel.uiState.collectAsState()

    var selectedTab by remember {
        mutableStateOf(SettingsTab.FOOTAGE)
    }

    LaunchedEffect(state.creationPhase) {
        if (state.creationPhase == CreationPhase.GENERATING_PROXIES) {
            selectedTab = SettingsTab.PROXY
        }
    }

    /*
     * Creation is complete.
     *
     * Pass the completed ProjectSettings back to MainActivity.
     * MainActivity will then open the Viewer.
     */
    if (state.creationPhase == CreationPhase.DONE) {
        LaunchedEffect(Unit) {
            viewModel.getCompletedProjectSettings()?.let { settings ->
                onProjectCreated(settings)
            }
        }
    }

    // Keep the editor in the Activity's full-screen content. A platform Dialog can
    // be re-measured to default dialog bounds when the document picker returns on API 27.
    Column(
            modifier =
                Modifier
                    .fillMaxSize()
                    .padding(12.dp)
                    .background(
                        PanelBackground,
                        RoundedCornerShape(8.dp)
                    )
                    .border(
                        BorderStroke(
                            1.dp,
                            PanelBorder
                        ),
                        RoundedCornerShape(8.dp)
                    )
        ) {

            TitleBar()

            BoxWithConstraints(
                modifier = Modifier.weight(1f).fillMaxWidth()
            ) {
                val compactPortrait = maxWidth < 600.dp
                val settingsContent: @Composable (Modifier) -> Unit = { contentModifier ->
                    Box(modifier = contentModifier) {
                        Column(
                            modifier = Modifier
                                .fillMaxSize()
                                .verticalScroll(rememberScrollState())
                                .padding(bottom = 8.dp)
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
                    }
                }

                if (compactPortrait) {
                    Column(Modifier.fillMaxSize()) {
                        TabRail(
                            selectedTab = selectedTab,
                            onSelect = { selectedTab = it },
                            horizontal = true
                        )
                        settingsContent(
                            Modifier.weight(1f).fillMaxWidth().padding(horizontal = 12.dp, vertical = 10.dp)
                        )
                    }
                } else {
                    Row(Modifier.fillMaxSize()) {
                        TabRail(
                            selectedTab = selectedTab,
                            onSelect = { selectedTab = it },
                            horizontal = false
                        )
                        settingsContent(
                            Modifier.weight(1f).fillMaxHeight().padding(16.dp)
                        )
                    }
                }
            }

            BottomBar(
                state = state,
                onCancel = onCancel,
                onEvent = viewModel::onEvent
            )
        }
}

@Composable
private fun TitleBar() {

    Row(
        modifier =
            Modifier
                .fillMaxWidth()
                .background(
                    PanelSurfaceRaised,
                    RoundedCornerShape(
                        topStart = 8.dp,
                        topEnd = 8.dp
                    )
                )
                .padding(
                    horizontal = 16.dp,
                    vertical = 14.dp
                ),
        verticalAlignment =
            Alignment.CenterVertically
    ) {

        Text(
            text = "NEW PROJECT",
            style =
                MaterialTheme.typography.titleMedium,
            color = TextPrimary
        )
    }

    Divider(
        color = PanelBorder,
        thickness = 1.dp
    )
}

@Composable
private fun TabRail(
    selectedTab: SettingsTab,
    onSelect: (SettingsTab) -> Unit,
    horizontal: Boolean
) {
    val tabs = SettingsTab.values().toList()
    if (horizontal) {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .background(PanelSurfaceRaised)
                .padding(horizontal = 8.dp, vertical = 6.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            tabs.forEach { tab ->
                val selected = tab == selectedTab
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .clip(RoundedCornerShape(7.dp))
                        .background(if (selected) AccentPrimary.copy(alpha = 0.16f) else Color.Transparent)
                        .clickable { onSelect(tab) }
                        .padding(horizontal = 5.dp, vertical = 11.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Text(
                        text = tab.label,
                        color = if (selected) TextPrimary else TextSecondary,
                        style = MaterialTheme.typography.labelLarge
                    )
                }
            }
        }
    } else {
        Column(
            modifier = Modifier
                .width(150.dp)
                .fillMaxHeight()
                .background(PanelSurfaceRaised)
                .padding(vertical = 12.dp)
        ) {
            tabs.forEach { tab ->
                val selected = tab == selectedTab
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(if (selected) AccentPrimary.copy(alpha = 0.14f) else Color.Transparent)
                        .border(
                            BorderStroke(if (selected) 2.dp else 0.dp, if (selected) AccentPrimary else Color.Transparent)
                        )
                        .clickable { onSelect(tab) }
                        .padding(horizontal = 16.dp, vertical = 13.dp)
                ) {
                    Text(
                        text = tab.label,
                        color = if (selected) TextPrimary else TextSecondary,
                        style = MaterialTheme.typography.bodyLarge
                    )
                }
            }
        }
    }
}

@Composable
private fun BottomBar(
    state: com.trackstudio.app.viewmodel.NewProjectUiState,
    onCancel: () -> Unit,
    onEvent: (NewProjectEvent) -> Unit
) {

    Divider(
        color = PanelBorder,
        thickness = 1.dp
    )

    Column(
        modifier =
            Modifier
                .fillMaxWidth()
                .padding(14.dp)
    ) {

        Row(
            modifier =
                Modifier.fillMaxWidth(),
            horizontalArrangement =
                Arrangement.End
        ) {

            DesktopButton(
                text = "Cancel",
                onClick = onCancel
            )

            Spacer(
                Modifier.width(12.dp)
            )

            DesktopButton(
                text =
                    if (
                        state.creationPhase ==
                        CreationPhase.GENERATING_PROXIES
                    ) {
                        "Creating..."
                    } else {
                        "Create Project"
                    },
                onClick = {
                    onEvent(
                        NewProjectEvent.CreateProject
                    )
                },
                enabled =
                    state.canCreateProject,
                emphasized = true
            )
        }
    }
}