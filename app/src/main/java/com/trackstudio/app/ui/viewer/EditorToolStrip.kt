package com.trackstudio.app.ui.viewer

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Brush
import androidx.compose.material.icons.outlined.CenterFocusStrong
import androidx.compose.material.icons.outlined.Crop
import androidx.compose.material.icons.outlined.GpsFixed
import androidx.compose.material.icons.outlined.MyLocation
import androidx.compose.material.icons.outlined.ScatterPlot
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material.icons.outlined.ViewInAr
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.trackstudio.app.ui.theme.AccentPrimary
import com.trackstudio.app.ui.theme.PanelBorder
import com.trackstudio.app.ui.theme.PanelSurfaceRaised
import com.trackstudio.app.ui.theme.TextPrimary
import com.trackstudio.app.ui.theme.TextSecondary

/** One entry in the editor's bottom tool row. */
data class EditorTool(
    val key: String,
    val label: String,
    val icon: ImageVector
)

/**
 * Every editor tool in a single horizontal, left-to-right scrolling row.
 * Selection and the tool behaviour stay in ViewerScreen; this is UI only.
 */
val EditorTools: List<EditorTool> = listOf(
    EditorTool("3D Cam", "3D Cam", Icons.Outlined.ViewInAr),
    EditorTool("Motion", "Motion", Icons.Outlined.GpsFixed),
    EditorTool("Planar", "Planar", Icons.Outlined.Crop),
    EditorTool("Point", "Point", Icons.Outlined.MyLocation),
    EditorTool("Brush", "Brush", Icons.Outlined.Brush),
    EditorTool("Object", "Object", Icons.Outlined.CenterFocusStrong),
    EditorTool("Recon", "Recon", Icons.Outlined.ScatterPlot),
    EditorTool("Settings", "Settings", Icons.Outlined.Tune)
)

@Composable
fun EditorToolStrip(
    selected: String,
    onSelected: (String) -> Unit,
    modifier: Modifier = Modifier
) {
    Row(
        modifier = modifier
            .fillMaxWidth()
            .background(Color(0xFF070B14))
            .horizontalScroll(rememberScrollState())
            .padding(horizontal = 10.dp, vertical = 8.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        EditorTools.forEach { tool ->
            EditorToolButton(
                tool = tool,
                selected = tool.key == selected,
                onClick = { onSelected(tool.key) }
            )
        }
    }
}

@Composable
private fun EditorToolButton(
    tool: EditorTool,
    selected: Boolean,
    onClick: () -> Unit
) {
    val shape = RoundedCornerShape(12.dp)
    Column(
        modifier = Modifier
            .width(74.dp)
            .height(60.dp)
            .clip(shape)
            .background(if (selected) AccentPrimary else PanelSurfaceRaised.copy(alpha = 0.35f))
            .border(1.dp, if (selected) AccentPrimary else PanelBorder, shape)
            .clickable(onClick = onClick),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.Center
    ) {
        Icon(
            imageVector = tool.icon,
            contentDescription = tool.label,
            tint = if (selected) Color.White else TextSecondary,
            modifier = Modifier.size(20.dp)
        )
        Spacer(Modifier.height(4.dp))
        Text(
            text = tool.label,
            color = if (selected) Color.White else TextPrimary,
            fontSize = 9.sp,
            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
            textAlign = TextAlign.Center,
            maxLines = 1
        )
    }
}
