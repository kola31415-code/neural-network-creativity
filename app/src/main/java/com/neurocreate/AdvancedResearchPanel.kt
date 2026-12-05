package com.neurocreate

import android.content.Context
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.abs

private data class ResearchImpact(val title: String, val value: Double)
private data class EvolutionResult(val generation: Int, val layers: List<Int>, val rate: Double, val mae: Double, val model: DenseNetwork)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun AdvancedResearchPanel(
    entries: List<SavedNetworkEntry>,
    datasetText: String,
    onModelsChanged: () -> Unit
) {
    val context = LocalContext.current
    val prefs = remember(context) { context.getSharedPreferences("model_lab", Context.MODE_PRIVATE) }
    var tab by remember { mutableIntStateOf(0) }
    var selected by remember { mutableIntStateOf(0) }
    var impacts by remember { mutableStateOf(emptyList<ResearchImpact>()) }
    var weightMeans by remember { mutableStateOf(emptyList<Double>()) }
    var evolution by remember { mutableStateOf(emptyList<EvolutionResult>()) }
    var winner by remember { mutableStateOf<DenseNetwork?>(null) }
    var winnerMae by remember { mutableDoubleStateOf(Double.POSITIVE_INFINITY) }
    var history by remember { mutableStateOf(prefs.getString("research_history", "").orEmpty().lineSequence().filter { it.isNotBlank() }.toList().reversed()) }
    var busy by remember { mutableStateOf(false) }
    var message by remember { mutableStateOf<String?>(null) }
    val scope = rememberCoroutineScope()

    fun parseData(): List<Pair<DoubleArray, DoubleArray>> {
        val rows = datasetText.lineSequence().filter { it.isNotBlank() }.map { line ->
            line.trim().split(',', ';', '\t', ' ').filter { it.isNotBlank() }.map {
                it.toDoubleOrNull() ?: error("Некорректное число: $it")
            }
        }.toList()
        require(rows.size in 2..500) { "Нужно от 2 до 500 строк данных" }
        require(rows.all { it.size == rows.first().size && it.size >= 2 }) { "Столбцы датасета должны иметь одинаковую длину" }
        require(rows.flatten().all { it.isFinite() }) { "Все значения должны быть конечными числами" }
        return rows.map { it.dropLast(1).toDoubleArray() to doubleArrayOf(it.last()) }
    }

    fun record(title: String, mae: Double, layers: List<Int>) {
        val line = System.currentTimeMillis().toString() + "|" + title.take(48) + "|" + mae.toString() + "|" + layers.joinToString(",")
        val records = (prefs.getString("research_history", "").orEmpty().lineSequence().filter { it.isNotBlank() }.toList() + line).takeLast(50)
        prefs.edit().putString("research_history", records.joinToString("\n")).apply()
        history = records.reversed()
    }

    Column(Modifier.fillMaxWidth().padding(top = 18.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        HorizontalDivider()
        Text("Исследовательские инструменты", style = MaterialTheme.typography.headlineSmall)
        Text("Объяснимость, эволюционный поиск архитектуры и история экспериментов. Вычисления выполняются на устройстве.")
        ScrollableTabRow(selectedTabIndex = tab) {
            listOf("Объяснение", "Эволюция", "История").forEachIndexed { index, title ->
                Tab(selected = tab == index, onClick = { tab = index }, text = { Text(title) })
            }
        }
        when (tab) {
            0 -> {
                Text("Влияние входных признаков", style = MaterialTheme.typography.titleMedium)
                Text("Измеряется изменение прогноза, когда один признак заменяется его средним значением. Это анализ чувствительности, не доказательство причинности.")
                if (entries.isEmpty()) Text("Сначала сохрани обученную нейросеть.")
                else {
                    val names = entries.mapIndexed { i, entry -> "${i + 1}. ${entry.name}" }
                    var expanded by remember { mutableStateOf(false) }
                    ExposedDropdownMenuBox(expanded = expanded, onExpandedChange = { expanded = it }) {
                        OutlinedTextField(
                            value = names.getOrNull(selected) ?: "Выбери модель",
                            onValueChange = {},
                            readOnly = true,
                            label = { Text("Сохранённая сеть") },
                            modifier = Modifier.menuAnchor().fillMaxWidth()
                        )
                        ExposedDropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
                            names.forEachIndexed { i, name ->
                                DropdownMenuItem(text = { Text(name) }, onClick = { selected = i; impacts = emptyList(); weightMeans = emptyList(); expanded = false })
                            }
                        }
                    }
                    Button(enabled = !busy, onClick = {
                        runCatching { parseData() }.onSuccess { data ->
                            val entry = entries.getOrNull(selected)
                            if (entry == null) message = "Выбери модель."
                            else {
                                busy = true
                                message = "Анализирую…"
                                scope.launch {
                                    try {
                                        val result = withContext(Dispatchers.Default) {
                                            val model = SavedNetworkStore.load(context, entry)
                                            require(model.inputSize == data.first().first.size) { "Количество входов модели не совпадает с датасетом" }
                                            val means = DoubleArray(model.inputSize) { col -> data.map { it.first[col] }.average() }
                                            val ranked = (0 until model.inputSize).map { col ->
                                                val change = data.sumOf { sample ->
                                                    val modified = sample.first.copyOf()
                                                    modified[col] = means[col]
                                                    abs(model.predict(sample.first)[0] - model.predict(modified)[0])
                                                } / data.size
                                                ResearchImpact("Признак ${col + 1}", change)
                                            }.sortedByDescending { it.value }
                                            val layerWeights = model.weightMatricesSnapshot().map { matrix ->
                                                matrix.flatMap { it.toList() }.map { abs(it) }.average()
                                            }
                                            ranked to layerWeights
                                        }
                                        impacts = result.first
                                        weightMeans = result.second
                                        message = "Анализ завершён."
                                    } catch (e: Exception) {
                                        message = e.message ?: "Ошибка анализа"
                                    } finally { busy = false }
                                }
                            }
                        }.onFailure { message = it.message ?: "Проверь данные" }
                    }, modifier = Modifier.fillMaxWidth()) { Text(if (busy) "Анализ…" else "Проанализировать") }
                    impacts.forEach { item ->
                        Text("${item.title}: ${"%.6f".format(item.value)}")
                        val maxValue = (impacts.firstOrNull()?.value ?: 1.0).coerceAtLeast(1e-12)
                        LinearProgressIndicator(progress = { (item.value / maxValue).toFloat().coerceIn(0f, 1f) }, modifier = Modifier.fillMaxWidth())
                    }
                    if (weightMeans.isNotEmpty()) {
                        Text("Средний модуль весов по слоям", style = MaterialTheme.typography.titleSmall)
                        weightMeans.forEachIndexed { i, value -> Text("Слой ${i + 1}: ${"%.6f".format(value)}") }
                    }
                }
            }
            1 -> {
                Text("Эволюция нейросети", style = MaterialTheme.typography.titleMedium)
                Text("Три поколения кандидатов. В каждом поколении проверяются исходная архитектура, расширенная архитектура и вариант с дополнительным или удалённым слоем. Лучший кандидат становится основой следующего поколения.")
                Button(enabled = !busy, onClick = {
                    runCatching { parseData() }.onSuccess { data ->
                        busy = true
                        evolution = emptyList()
                        winner = null
                        message = "Выполняется эволюционный поиск…"
                        scope.launch {
                            try {
                                val result = withContext(Dispatchers.Default) {
                                    val split = if (data.size >= 5) (data.size * 0.8).toInt().coerceIn(1, data.lastIndex) else data.size
                                    val train = data.take(split)
                                    val validation = if (split < data.size) data.drop(split) else train
                                    var parent = listOf(8, 8)
                                    val winners = mutableListOf<EvolutionResult>()
                                    repeat(3) { generation ->
                                        val variants = listOf(
                                            parent,
                                            parent.map { (it + 2).coerceIn(2, 64) },
                                            if (parent.size < 4) parent + (parent.last() / 2).coerceIn(2, 64) else parent.dropLast(1)
                                        ).distinct()
                                        val candidates = variants.mapIndexed { index, layers ->
                                            val worker = currentCoroutineContext()
                                            val rate = listOf(0.01, 0.03, 0.06)[index]
                                            val config = TrainingConfig(layers, 40, rate, Optimizer.ADAM, Activation.RELU, 16)
                                            val model = DenseNetwork(train.first().first.size, train.first().second.size, config)
                                            val trained = model.train(
                                                train.map { it.first }, train.map { it.second }, 40, { _, _ -> },
                                                validation.map { it.first }, validation.map { it.second },
                                                ensureActive = { worker.ensureActive() }
                                            )
                                            EvolutionResult(generation + 1, layers, rate, trained.history.lastOrNull()?.validationMae ?: error("Нет метрики"), model)
                                        }.sortedBy { it.mae }
                                        winners += candidates.first()
                                        parent = candidates.first().layers
                                    }
                                    winners
                                }
                                evolution = result
                                val best = result.minByOrNull { it.mae }
                                winner = best?.model
                                winnerMae = best?.mae ?: Double.POSITIVE_INFINITY
                                result.forEach { record("Эволюция · поколение ${it.generation}", it.mae, it.layers) }
                                message = if (data.size < 5) "Готово. Для маленького набора проверка совпадает с обучением." else "Эволюция завершена."
                            } catch (e: Exception) {
                                message = e.message ?: "Ошибка эволюционного поиска"
                            } finally { busy = false }
                        }
                    }.onFailure { message = it.message ?: "Проверь датасет" }
                }, modifier = Modifier.fillMaxWidth()) { Text(if (busy) "Идёт поиск…" else "Запустить эволюцию") }
                evolution.forEach { item ->
                    Card(Modifier.fillMaxWidth()) {
                        Column(Modifier.padding(12.dp)) {
                            Text("Поколение ${item.generation}: ${item.layers.joinToString(" → ")}")
                            Text("Learning rate: ${item.rate} · Validation MAE: ${"%.6f".format(item.mae)}")
                        }
                    }
                }
                if (winner != null) {
                    Button(onClick = {
                        val name = "Эволюция · MAE ${"%.5f".format(winnerMae)}"
                        runCatching { SavedNetworkStore.save(context, name, winner!!) }
                            .onSuccess { onModelsChanged(); message = "Лучшая сеть сохранена в «Мои нейросети»." }
                            .onFailure { message = it.message ?: "Не удалось сохранить сеть" }
                    }, modifier = Modifier.fillMaxWidth()) { Text("Сохранить лучшую сеть") }
                }
                Text("Ограничение: до 9 запусков по 40 эпох. Эвристический поиск не гарантирует глобально лучшую архитектуру.")
            }
            2 -> {
                Text("История экспериментов", style = MaterialTheme.typography.titleMedium)
                Text("Сохраняются последние 50 результатов эволюционного поиска локально на устройстве.")
                if (history.isEmpty()) Text("История пока пуста. Запусти эволюционный поиск.")
                history.forEach { line ->
                    val parts = line.split('|')
                    if (parts.size == 4) {
                        val timestamp = parts[0].toLongOrNull()
                        val date = timestamp?.let { java.text.SimpleDateFormat("dd.MM.yy HH:mm", java.util.Locale.getDefault()).format(java.util.Date(it)) } ?: "Дата неизвестна"
                        Card(Modifier.fillMaxWidth()) {
                            Column(Modifier.padding(12.dp)) {
                                Text(parts[1], style = MaterialTheme.typography.titleSmall)
                                Text("MAE: ${parts[2]} · Слои: ${parts[3]}")
                                Text(date, style = MaterialTheme.typography.labelSmall)
                            }
                        }
                    }
                }
                OutlinedButton(enabled = history.isNotEmpty(), onClick = {
                    prefs.edit().remove("research_history").apply()
                    history = emptyList()
                    message = "История очищена."
                }) { Text("Очистить историю") }
            }
        }
        message?.let { Text(it, color = if (it.contains("ошиб", true) || it.contains("некоррект", true)) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.primary) }
    }
}
