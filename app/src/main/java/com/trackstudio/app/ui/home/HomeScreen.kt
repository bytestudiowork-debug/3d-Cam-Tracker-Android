package com.trackstudio.app.ui.home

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
import androidx.compose.material.icons.filled.Add
import androidx.compose.material.icons.outlined.FolderOpen
import androidx.compose.material.icons.outlined.KeyboardArrowRight
import androidx.compose.material.icons.outlined.ScatterPlot
import androidx.compose.material.icons.outlined.Videocam
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.trackstudio.app.data.model.ProjectSettings
import com.trackstudio.app.ui.theme.AccentPrimary
import com.trackstudio.app.ui.theme.PanelBackground
import com.trackstudio.app.ui.theme.PanelBorder
import com.trackstudio.app.ui.theme.PanelSurface
import com.trackstudio.app.ui.theme.PanelSurfaceRaised
import com.trackstudio.app.ui.theme.TextDisabled
import com.trackstudio.app.ui.theme.TextPrimary
import com.trackstudio.app.ui.theme.TextSecondary
import com.trackstudio.app.viewmodel.HomeViewModel
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Portrait home screen: one clear primary action, the two secondary entry
 * points, and the projects you were last working on.
 */
@Composable
fun HomeScreen(
    viewModel: HomeViewModel,
    onNewProjectClick: () -> Unit,
    onRecentProjectsClick: () -> Unit,
    onOpenProject: (ProjectSettings) -> Unit = {}
) {
    val uiState by viewModel.uiState.collectAsState()

    LaunchedEffect(Unit) {
        viewModel.refreshRecentProjects()
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(PanelBackground)
    ) {
        HomeTopBar(projectCount = uiState.recentProjects.size)

        Column(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp)
        ) {
            Spacer(Modifier.height(4.dp))
            HeroCard(onNewProjectClick = onNewProjectClick)
            Spacer(Modifier.height(12.dp))
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                SecondaryCard(
                    title = "Import video",
                    subtitle = "Clip or image sequence",
                    icon = Icons.Outlined.Videocam,
                    modifier = Modifier.weight(1f),
                    onClick = onNewProjectClick
                )
                SecondaryCard(
                    title = "Recent",
                    subtitle = if (uiState.recentProjects.isEmpty()) "No projects yet" else "${uiState.recentProjects.size} projects",
                    icon = Icons.Outlined.FolderOpen,
                    modifier = Modifier.weight(1f),
                    onClick = onRecentProjectsClick
                )
            }

            Spacer(Modifier.height(20.dp))
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Text(
                    text = "RECENT PROJECTS",
                    color = TextSecondary,
                    fontSize = 10.sp,
                    fontWeight = FontWeight.SemiBold
                )
                Spacer(Modifier.weight(1f))
                if (uiState.recentProjects.isNotEmpty()) {
                    Text(
                        text = "See all",
                        color = AccentPrimary,
                        fontSize = 10.sp,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier
                            .clickable(onClick = onRecentProjectsClick)
                            .padding(start = 8.dp, top = 4.dp, bottom = 4.dp)
                    )
                }
            }
            Spacer(Modifier.height(8.dp))

            if (uiState.recentProjects.isEmpty()) {
                EmptyProjectsCard(onNewProjectClick = onNewProjectClick)
            } else {
                uiState.recentProjects.take(4).forEach { project ->
                    ProjectRow(project = project, onClick = { onOpenProject(project) })
                    Spacer(Modifier.height(8.dp))
                }
            }

            Spacer(Modifier.height(18.dp))
            Text(
                text = "All tracking runs on this device. Nothing is uploaded.",
                color = TextDisabled,
                fontSize = 9.sp,
                textAlign = TextAlign.Center,
                modifier = Modifier.fillMaxWidth()
            )
            Spacer(Modifier.height(18.dp))
        }
    }
}

@Composable
private fun HomeTopBar(projectCount: Int) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 16.dp, vertical = 12.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Box(
            modifier = Modifier
                .size(34.dp)
                .clip(RoundedCornerShape(10.dp))
                .background(AccentPrimary.copy(alpha = 0.16f)),
            contentAlignment = Alignment.Center
        ) {
            Text(
                text = "⬡",
                color = AccentPrimary,
                fontSize = 18.sp,
                fontWeight = FontWeight.Bold
            )
        }
        Spacer(Modifier.width(10.dp))
        Column {
            Row {
                Text("Track", color = TextPrimary, fontSize = 17.sp, fontWeight = FontWeight.Bold)
                Text("Studio", color = AccentPrimary, fontSize = 17.sp, fontWeight = FontWeight.Bold)
            }
            Text(
                text = if (projectCount > 0) "Offline camera tracking · $projectCount saved" else "Offline camera tracking",
                color = TextSecondary,
                fontSize = 9.sp
            )
        }
    }
}

@Composable
private fun HeroCard(onNewProjectClick: () -> Unit) {
    val shape = RoundedCornerShape(16.dp)
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(shape)
            .background(PanelSurface)
            .border(BorderStroke(1.dp, PanelBorder), shape)
            .padding(16.dp)
    ) {
        Text(
            text = "Start a new shot",
            color = TextPrimary,
            fontSize = 18.sp,
            fontWeight = FontWeight.Bold
        )
        Spacer(Modifier.height(4.dp))
        Text(
            text = "Bring in a video or an image sequence, then solve the camera move or track a surface. Built to run on modest phones.",
            color = TextSecondary,
            fontSize = 11.sp
        )
        Spacer(Modifier.height(14.dp))
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .height(50.dp)
                .clip(RoundedCornerShape(12.dp))
                .background(AccentPrimary)
                .clickable(onClick = onNewProjectClick),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center
        ) {
            Icon(
                imageVector = Icons.Filled.Add,
                contentDescription = null,
                tint = Color.White,
                modifier = Modifier.size(19.dp)
            )
            Spacer(Modifier.width(8.dp))
            Text(
                text = "New Project",
                color = Color.White,
                fontSize = 14.sp,
                fontWeight = FontWeight.SemiBold
            )
        }
    }
}

@Composable
private fun SecondaryCard(
    title: String,
    subtitle: String,
    icon: ImageVector,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    val shape = RoundedCornerShape(14.dp)
    Column(
        modifier = modifier
            .clip(shape)
            .background(PanelSurfaceRaised.copy(alpha = 0.45f))
            .border(BorderStroke(1.dp, PanelBorder), shape)
            .clickable(onClick = onClick)
            .padding(12.dp)
    ) {
        Icon(
            imageVector = icon,
            contentDescription = title,
            tint = AccentPrimary,
            modifier = Modifier.size(20.dp)
        )
        Spacer(Modifier.height(10.dp))
        Text(title, color = TextPrimary, fontSize = 12.sp, fontWeight = FontWeight.SemiBold)
        Text(subtitle, color = TextSecondary, fontSize = 9.sp, maxLines = 1)
    }
}

@Composable
private fun EmptyProjectsCard(onNewProjectClick: () -> Unit) {
    val shape = RoundedCornerShape(14.dp)
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(shape)
            .background(PanelSurfaceRaised.copy(alpha = 0.35f))
            .border(BorderStroke(1.dp, PanelBorder), shape)
            .clickable(onClick = onNewProjectClick)
            .padding(18.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Icon(
            imageVector = Icons.Outlined.FolderOpen,
            contentDescription = null,
            tint = TextDisabled,
            modifier = Modifier.size(24.dp)
        )
        Spacer(Modifier.height(8.dp))
        Text(
            text = "No projects yet",
            color = TextPrimary,
            fontSize = 12.sp,
            fontWeight = FontWeight.SemiBold
        )
        Text(
            text = "Your finished and in-progress shots show up here.",
            color = TextSecondary,
            fontSize = 10.sp,
            textAlign = TextAlign.Center
        )
    }
}

@Composable
private fun ProjectRow(project: ProjectSettings, onClick: () -> Unit) {
    val shape = RoundedCornerShape(14.dp)
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(shape)
            .background(PanelSurface)
            .border(BorderStroke(1.dp, PanelBorder), shape)
            .clickable(onClick = onClick)
            .padding(12.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Box(
            modifier = Modifier
                .size(40.dp)
                .clip(RoundedCornerShape(10.dp))
                .background(Color(0xFF101A2B)),
            contentAlignment = Alignment.Center
        ) {
            Icon(
                imageVector = Icons.Outlined.ScatterPlot,
                contentDescription = null,
                tint = AccentPrimary,
                modifier = Modifier.size(19.dp)
            )
        }
        Spacer(Modifier.width(10.dp))
        Column(Modifier.weight(1f)) {
            Text(
                text = project.projectName.ifBlank { "Untitled Project" },
                color = TextPrimary,
                fontSize = 13.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1
            )
            Text(
                text = "${project.footage.frameCount} frames · ${project.frameRate.toInt()} fps · ${projectDate(project)}",
                color = TextSecondary,
                fontSize = 9.sp,
                maxLines = 1
            )
        }
        Icon(
            imageVector = Icons.Outlined.KeyboardArrowRight,
            contentDescription = "Open project",
            tint = TextSecondary,
            modifier = Modifier.size(18.dp)
        )
    }
}

private fun projectDate(project: ProjectSettings): String =
    runCatching {
        SimpleDateFormat("d MMM yyyy", Locale.getDefault()).format(Date(project.createdAtEpochMs))
    }.getOrDefault("")
