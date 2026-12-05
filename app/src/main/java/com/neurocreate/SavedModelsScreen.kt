package com.neurocreate

import android.content.Context
import android.util.Base64
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import java.io.File
import java.util.UUID
import kotlin.math.abs

data class SavedNetworkEntry(
    val name: String,
    val fileName: String,
    val createdAt: Long
)

object SavedNetworkStore {
    private const val PREFS = "saved_network_gallery"
    private const val INDEX = "entries"

    fun list(context: Context): List<SavedNetworkEntry> {
        val directory = File(context.filesDir, "saved_networks")
        return context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .getString(INDEX, "").orEmpty()
            .lineSequence()
            .mapNotNull { line ->
                val parts = line.split('|')
                if (parts.size != 3) return@mapNotNull null
                runCatching {
                    val name = String(Base64.decode(parts[0], Base64.URL_SAFE or Base64.NO_WRAP), Charsets.UTF_8)
                    val fileName = parts[1]
                    val createdAt = parts[2].toLong()
                    require(fileName.matches(Regex("model_[a-f0-9-]+\\.ncrm")))
                    if (name.isBlank() || !File(directory, fileName).isFile) null
                    else SavedNetworkEntry(name, fileName, createdAt)
                }.getOrNull()
            }
            .sortedByDescending { it.createdAt }
            .take(100)
            .toList()
    }

    fun save(context: Context, name: String, network: DenseNetwork): SavedNetworkEntry {
        val cleanName = name.trim().take(60)
        require(cleanName.isNotEmpty()) { "Укажи название нейросети" }
        val directory = File(context.filesDir, "saved_networks")
        require(directory.exists() || directory.mkdirs()) { "Не удалось создать хранилище моделей" }
        val fileName = "model_${UUID.randomUUID()}.ncrm"
        val destination = File(directory, fileName)
        val temporary = File(directory, "$fileName.tmp")
        try {
            temporary.outputStream().buffered().use(network::writeTo)
            require(temporary.length() in 1..(64L * 1024L * 1024L)) { "Размер файла модели недопустим" }
            require(temporary.renameTo(destination)) { "Не удалось завершить сохранение модели" }
        } finally {
            temporary.delete()
        }
        val entry = SavedNetworkEntry(cleanName, fileName, System.currentTimeMillis())
        val entries = (list(context) + entry).sortedByDescending { it.createdAt }.take(100)
        persist(context, entries)
        return entry
    }

    fun load(context: Context, entry: SavedNetworkEntry): DenseNetwork {
        require(entry.fileName.matches(Regex("model_[a-f0-9-]+\\.ncrm"))) { "Некорректное имя файла модели" }
        val file = File(File(context.filesDir, "saved_networks"), entry.fileName)
        require(file.isFile && file.length() in 1..(64L * 1024L * 1024L)) { "Файл модели не найден или слишком велик" }
        return file.inputStream().buffered().use(DenseNetwork::readFrom)
    }

    fun delete(context: Context, entry: SavedNetworkEntry) {
        if (entry.fileName.matches(Regex("model_[a-f0-9-]+\\.ncrm"))) {
            File(File(context.filesDir, "saved_networks"), entry.fileName).delete()
        }
        persist(context, list(context).filterNot { it.fileName == entry.fileName })
    }

    private fun persist(context: Context, entries: List<SavedNetworkEntry>) {
        val encoded = entries.joinToString("\n") { entry ->
            Base64.encodeToString(entry.name.toByteArray(Charsets.UTF_8), Base64.URL_SAFE or Base64.NO_WRAP) +
                "|" + entry.fileName + "|" + entry.createdAt
        }
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(INDEX, encoded).apply()
    }
}

@Composable
fun SavedModelsScreen(
    modifier: Modifier = Modifier,
    entries: List<SavedNetworkEntry>,
    onOpen: (SavedNetworkEntry, DenseNetwork) -> Unit,
    onDelete: (SavedNetworkEntry) -> Unit
) {
    val context = LocalContext.current
    var currentEntries by remember { mutableStateOf(entries) }
    LaunchedEffect(entries) { currentEntries = entries }
    Column(modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        Text("Мои нейросети", style = MaterialTheme.typography.headlineSmall)
        Text("Сохранённые модели остаются на устройстве. Открой карточку, чтобы загрузить сеть и посмотреть её веса.")
        LazyColumn(
            modifier = Modifier.weight(1f).fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            if (currentEntries.isEmpty()) {
                item {
                    Card(Modifier.fillMaxWidth()) {
                        Text(
                            "Здесь пока пусто. Обучи нейросеть или создай архитектуру в лаборатории ниже.",
                            Modifier.padding(16.dp)
                        )
                    }
                }
            }
            items(currentEntries, key = { it.fileName }) { entry ->
                SavedNetworkCard(
                    entry = entry,
                    onOpen = { model -> onOpen(entry, model) },
                    onDelete = {
                        onDelete(entry)
                        currentEntries = currentEntries.filterNot { it.fileName == entry.fileName }
                    }
                )
            }
            item {
                ModelLabPanel(
                    entries = currentEntries,
                    onModelsChanged = { currentEntries = SavedNetworkStore.list(context) }
                )
            }
        }
    }
}

@Composable
private fun SavedNetworkCard(
    entry: SavedNetworkEntry,
    onOpen: (DenseNetwork) -> Unit,
    onDelete: () -> Unit
) {
    val context = LocalContext.current
    val loaded = remember(entry.fileName) { runCatching { SavedNetworkStore.load(context, entry) } }
    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(18.dp),
        colors = CardDefaults.cardColors(containerColor = Color(0xFF171B2E))
    ) {
        Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(9.dp)) {
            Text(entry.name, style = MaterialTheme.typography.titleMedium)
            Text(
                java.text.SimpleDateFormat("dd.MM.yyyy · HH:mm", java.util.Locale.getDefault()).format(java.util.Date(entry.createdAt)),
                style = MaterialTheme.typography.labelSmall,
                color = Color.LightGray
            )
            loaded.onSuccess { model ->
                val shape = listOf(model.inputSize) + model.config.hiddenLayers + model.outputSize
                Text("Архитектура: ${shape.joinToString(" → ")} · параметров: ${shape.zipWithNext().sumOf { (a, b) -> a.toLong() * b + b }}", style = MaterialTheme.typography.bodySmall)
                NetworkWeightThumbnail(model)
                Text("Матрицы весов по слоям", style = MaterialTheme.typography.labelLarge)
                Row(
                    Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    model.weightMatricesSnapshot().forEachIndexed { index, matrix ->
                        Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(4.dp)) {
                            Text("Слой ${index + 1}", style = MaterialTheme.typography.labelSmall)
                            WeightMatrixHeatmap(matrix)
                            Text("${matrix.firstOrNull()?.size ?: 0} × ${matrix.size}", style = MaterialTheme.typography.labelSmall, color = Color.LightGray)
                        }
                    }
                }
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(onClick = { onOpen(model) }, modifier = Modifier.weight(1f)) { Text("Открыть") }
                    OutlinedButton(onClick = onDelete) { Text("Удалить") }
                }
            }.onFailure {
                Text("Не удалось прочитать модель: ${it.message ?: "файл повреждён"}", color = MaterialTheme.colorScheme.error)
                OutlinedButton(onClick = onDelete) { Text("Удалить запись") }
            }
        }
    }
}

@Composable
private fun NetworkWeightThumbnail(model: DenseNetwork) {
    val matrices = remember(model) { model.weightMatricesSnapshot() }
    val counts = listOf(model.inputSize) + model.config.hiddenLayers + model.outputSize
    Canvas(Modifier.fillMaxWidth().height(100.dp).background(Color(0xFF101426), RoundedCornerShape(12.dp))) {
        val shown = counts.map { count -> (0 until minOf(count, 7)).map { index ->
            if (count <= 7) index else (index.toDouble() * (count - 1) / 6.0).toInt()
        } }
        val xGap = size.width / (counts.size + 1)
        val positions = shown.mapIndexed { layer, indices ->
            indices.mapIndexed { node, original ->
                Offset(xGap * (layer + 1), size.height * (node + 1) / (indices.size + 1))
            }
        }
        matrices.forEachIndexed { layer, matrix ->
            for (from in shown[layer].indices) for (to in shown[layer + 1].indices) {
                val w = matrix[shown[layer + 1][to]][shown[layer][from]]
                val intensity = (abs(w) / 2.0).coerceIn(0.18, 1.0).toFloat()
                drawLine(
                    color = if (w >= 0) Color(0xFF9B8CFF).copy(alpha = intensity) else Color(0xFF54D6C7).copy(alpha = intensity),
                    start = positions[layer][from],
                    end = positions[layer + 1][to],
                    strokeWidth = (0.5f + intensity * 1.5f).coerceAtMost(2.0f),
                    cap = StrokeCap.Round
                )
            }
        }
        positions.flatten().forEach { point ->
            drawCircle(Color(0xFFE8E5FF), radius = 4.dp.toPx(), center = point)
        }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        Text("Положительные", color = Color(0xFFB8AFFF), style = MaterialTheme.typography.labelSmall)
        Text("Отрицательные", color = Color(0xFF72E3D4), style = MaterialTheme.typography.labelSmall)
    }
}

@Composable
private fun WeightMatrixHeatmap(matrix: Array<DoubleArray>) {
    val rows = matrix.size.coerceAtMost(24)
    val columns = (matrix.firstOrNull()?.size ?: 0).coerceAtMost(24)
    Canvas(Modifier.size(width = (columns * 8).coerceAtLeast(48).dp, height = (rows * 8).coerceAtLeast(32).dp).background(Color(0xFF101426), RoundedCornerShape(6.dp))) {
        if (rows == 0 || columns == 0) return@Canvas
        val maxMagnitude = matrix.maxOfOrNull { row -> row.maxOfOrNull { abs(it) } ?: 0.0 }?.coerceAtLeast(1e-9) ?: 1.0
        val cellWidth = size.width / columns
        val cellHeight = size.height / rows
        for (r in 0 until rows) for (c in 0 until columns) {
            val originalRow = r * matrix.size / rows
            val originalColumn = c * matrix[0].size / columns
            val weight = matrix[originalRow][originalColumn]
            val alpha = (abs(weight) / maxMagnitude).toFloat().coerceIn(0.12f, 1f)
            drawRect(
                color = (if (weight >= 0) Color(0xFF9B8CFF) else Color(0xFF54D6C7)).copy(alpha = alpha),
                topLeft = Offset(c * cellWidth, r * cellHeight),
                size = Size(cellWidth - 1.dp.toPx(), cellHeight - 1.dp.toPx())
            )
        }
    }
}
