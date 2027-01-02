package com.trackstudio.app.ui.viewer

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.trackstudio.app.ui.theme.AccentPrimary
import com.trackstudio.app.ui.theme.TextPrimary

/** UI-only horizontally scrolling tool strip. Selection and editor actions stay in ViewerScreen. */
@Composable
fun EditorToolStrip(selected: String, onSelected: (String) -> Unit) {
    val items = listOf(
        "Manual Tracking" to "⌖", "Test Object" to "⬡", "Motion Tracker" to "◎",
        "Planar Tracker" to "▱", "3D Camera Tracker" to "◈",
        "3D Reconstruction" to "◇", "Tracker Settings" to "⚙", "Brush" to "✎"
    )
    Row(
        Modifier.fillMaxWidth().background(Color(0xFF090D17))
            .horizontalScroll(rememberScrollState()).padding(horizontal = 8.dp, vertical = 6.dp),
        horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically
    ) {
        items.forEach { (key, glyph) ->
            val active = selected == key
            Column(
                Modifier.width(88.dp).clip(RoundedCornerShape(12.dp))
                    .background(if (active) Color(0xFF172B45) else Color.Transparent)
                    .clickable { onSelected(key) }.padding(horizontal = 5.dp, vertical = 7.dp),
                horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(3.dp)
            ) {
                Text(glyph, color = if (active) AccentPrimary else Color(0xFF9AA6C5), fontSize = 21.sp)
                Text(key, color = if (active) AccentPrimary else TextPrimary, fontSize = 9.sp,
                    textAlign = TextAlign.Center, maxLines = 2,
                    fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal)
            }
        }
    }
}
