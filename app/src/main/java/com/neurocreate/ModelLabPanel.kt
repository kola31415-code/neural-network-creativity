package com.neurocreate

import android.content.Context
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlin.math.abs

private data class ModelScore(val name: String, val mae: Double)
private data class ExperimentScore(val label: String, val mae: Double, val network: DenseNetwork)
private const val DEFAULT_LAB_DATA = "0,0,0\n0,1,1\n1,0,1\n1,1,0"

@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun ModelLabPanel(entries: List<SavedNetworkEntry>, onModelsChanged: () -> Unit) {
    val context = LocalContext.current
    val prefs = remember(context) { context.getSharedPreferences("model_lab", Context.MODE_PRIVATE) }
    var section by remember { mutableIntStateOf(0) }
    var rowsText by remember { mutableStateOf(prefs.getString("dataset", DEFAULT_LAB_DATA) ?: DEFAULT_LAB_DATA) }
    var hiddenText by remember { mutableStateOf(prefs.getString("hidden_layers", "8,8") ?: "8,8") }
    var modelTitle by remember { mutableStateOf("Новая архитектура") }
    var activation by remember { mutableStateOf(Activation.RELU) }
    var optimizer by remember { mutableStateOf(Optimizer.ADAM) }
    var message by remember { mutableStateOf<String?>(null) }
    var scores by remember { mutableStateOf(emptyList<ModelScore>()) }
    var experiments by remember { mutableStateOf(emptyList<ExperimentScore>()) }
    var bestNetwork by remember { mutableStateOf<DenseNetwork?>(null) }
    var bestMae by remember { mutableDoubleStateOf(Double.POSITIVE_INFINITY) }
    var running by remember { mutableStateOf(false) }
    val scope = rememberCoroutineScope()

    fun parseDataset(): List<Pair<DoubleArray, DoubleArray>> {
        val parsed = rowsText.lineSequence().filter { it.isNotBlank() }.map { line ->
            line.trim().split(',', ';', '\t', ' ').filter { it.isNotBlank() }.map { token ->
                token.toDoubleOrNull() ?: error("Некорректное число: $token")
            }
        }.toList()
        require(parsed.size in 2..500) { "Нужно от 2 до 500 строк" }
        val width = parsed.first().size
        require(width in 2..257 && parsed.all { it.size == width }) {
            "Во всех строках должны быть одинаковые столбцы: входы и последний столбец-ответ"
        }
        require(parsed.flatten().all { it.isFinite() }) { "Данные должны содержать только конечные числа" }
        return parsed.map { it.dropLast(1).toDoubleArray() to doubleArrayOf(it.last()) }
    }

    fun validLayers(): List<Int> {
        val tokens = hiddenText.split(',')
        require(tokens.size in 1..8) { "Укажи от 1 до 8 скрытых слоёв" }
        return tokens.map { it.trim().toIntOrNull() ?: error("Размер слоя должен быть целым числом") }
            .also { require(it.all { count -> count in 1..256 }) { "В каждом слое должно быть 1–256 нейронов" } }
    }

    Column(Modifier.fillMaxWidth().padding(top = 18.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
        HorizontalDivider()
        Text("Лаборатория моделей", style = MaterialTheme.typography.headlineSmall)
        Text("Редактор архитектуры, наборов данных, сравнение и автоматические эксперименты. Всё выполняется локально.")
        ScrollableTabRow(selectedTabIndex = section) {
            listOf("Архитектура", "Данные", "Сравнение", "Эксперименты").forEachIndexed { index, title ->
                Tab(selected = section == index, onClick = { section = index }, text = { Text(title) })
            }
        }
        when (section) {
            0 -> {
                Text("3. Редактор архитектуры", style = MaterialTheme.typography.titleMedium)
                OutlinedTextField(value = modelTitle, onValueChange = { modelTitle = it.take(60) }, label = { Text("Название модели") }, modifier = Modifier.fillMaxWidth(), singleLine = true)
                OutlinedTextField(
                    value = hiddenText,
                    onValueChange = { hiddenText = it.filter { ch -> ch.isDigit() || ch == ',' }.take(40) },
                    label = { Text("Скрытые слои, например 16,8,4") },
                    supportingText = { Text("От 1 до 8 слоёв; 1–256 нейронов в каждом") },
                    modifier = Modifier.fillMaxWidth(), singleLine = true
                )
                EnumLabDropdown("Активация", activation.name, Activation.entries.map { it.name }) { activation = Activation.valueOf(it) }
                EnumLabDropdown("Оптимизатор", optimizer.name, Optimizer.entries.map { it.name }) { optimizer = Optimizer.valueOf(it) }
                runCatching { validLayers() }.onSuccess { layers ->
                    val data = runCatching { parseDataset() }.getOrNull() ?: ExampleData.xor()
                    val sizes = listOf(data.first().first.size) + layers + data.first().second.size
                    val schema = sizes.joinToString(" → ")
                    val parameterCount = sizes.zipWithNext().sumOf { (a, b) -> a.toLong() * b + b }
                    Text("Схема: $schema")
                    Text("Параметров: $parameterCount")
                }.onFailure { Text(it.message ?: "Проверь архитектуру", color = MaterialTheme.colorScheme.error) }
                Button(onClick = {
                    runCatching {
                        val data = parseDataset()
                        val layers = validLayers()
                        val sizes = listOf(data.first().first.size.toLong()) + layers.map { it.toLong() } + data.first().second.size.toLong()
                        require(sizes.zipWithNext().sumOf { (a, b) -> a * b + b } <= 500_000L) { "Слишком большая архитектура для телефона" }
                        val config = TrainingConfig(layers, 100, 0.03, optimizer, activation, 16)
                        SavedNetworkStore.save(context, modelTitle, DenseNetwork(data.first().first.size, data.first().second.size, config))
                    }.onSuccess {
                        onModelsChanged()
                        message = "Архитектура сохранена в «Мои нейросети». Открой её, чтобы обучить."
                    }.onFailure { message = it.message ?: "Не удалось создать модель" }
                }, modifier = Modifier.fillMaxWidth()) { Text("Создать и сохранить архитектуру") }
                Text("Создаётся новая сеть с начальными весами. Она появится в галерее и её можно будет открыть для обучения.")
            }
            1 -> {
                Text("4. Редактор датасетов", style = MaterialTheme.typography.titleMedium)
                Text("Одна строка — один пример. Числа разделяй запятыми; последний столбец — ожидаемый ответ.")
                OutlinedTextField(value = rowsText, onValueChange = { rowsText = it.take(30_000) }, label = { Text("Входные признаки, затем ответ") }, modifier = Modifier.fillMaxWidth().heightIn(min = 150.dp), minLines = 5, maxLines = 12)
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = { rowsText = DEFAULT_LAB_DATA }) { Text("Пример XOR") }
                    OutlinedButton(onClick = { rowsText = "0,0,0\n0,1,0\n1,0,0\n1,1,1" }) { Text("Пример AND") }
                }
                Button(onClick = {
                    runCatching {
                        val data = parseDataset()
                        prefs.edit().putString("dataset", rowsText).apply()
                        "Сохранено примеров: ${data.size}; входных признаков: ${data.first().first.size}"
                    }.onSuccess { message = it }.onFailure { message = it.message ?: "Ошибка набора данных" }
                }, modifier = Modifier.fillMaxWidth()) { Text("Проверить и сохранить набор") }
                Text("Набор хранится в закрытом хранилище приложения. Максимум 500 строк и 256 входных признаков.")
            }
            2 -> {
                Text("5. Сравнение нейросетей", style = MaterialTheme.typography.titleMedium)
                Text("Сравни сохранённые модели по средней абсолютной ошибке (MAE) на текущем наборе данных.")
                Button(enabled = entries.isNotEmpty() && !running, onClick = {
                    runCatching { parseDataset() }.onSuccess { data ->
                        running = true
                        message = "Вычисляю прогнозы…"
                        scope.launch {
                            val result = withContext(Dispatchers.Default) {
                                entries.mapNotNull { entry ->
                                    runCatching {
                                        val model = SavedNetworkStore.load(context, entry)
                                        require(model.inputSize == data.first().first.size && model.outputSize == 1)
                                        ModelScore(entry.name, data.map { abs(model.predict(it.first)[0] - it.second[0]) }.average())
                                    }.getOrNull()
                                }.sortedBy { it.mae }
                            }
                            scores = result
                            message = if (result.isEmpty()) "Нет моделей с совместимой размерностью входов и одним выходом." else "Сравнение завершено."
                            running = false
                        }
                    }.onFailure { message = it.message ?: "Проверь набор данных" }
                }, modifier = Modifier.fillMaxWidth()) { Text(if (running) "Выполняется…" else "Сравнить все сохранённые модели") }
                scores.forEachIndexed { index, score ->
                    Card(Modifier.fillMaxWidth(), colors = CardDefaults.cardColors(containerColor = Color(0xFF171B2E))) {
                        Row(Modifier.fillMaxWidth().padding(12.dp), horizontalArrangement = Arrangement.SpaceBetween) {
                            Text("${index + 1}. ${score.name}", modifier = Modifier.weight(1f))
                            val formattedMae = "%.5f".format(score.mae)
                            Text("MAE $formattedMae", color = Color(0xFF54D6C7))
                        }
                    }
                }
            }
            3 -> {
                Text("6. Автоматические эксперименты", style = MaterialTheme.typography.titleMedium)
                Text("Проверю три скорости обучения на одинаковой архитектуре. Для каждого варианта создаётся отдельная сеть.")
                Button(enabled = !running, onClick = {
                    runCatching { parseDataset() }.onSuccess { allData ->
                        runCatching { validLayers() }.onSuccess { layers ->
                            running = true
                            experiments = emptyList()
                            bestNetwork = null
                            message = "Эксперименты выполняются на устройстве…"
                            scope.launch {
                                try {
                                    val result = withContext(Dispatchers.Default) {
                                        val data = allData.take(500)
                                        val split = if (data.size >= 5) (data.size * 0.8).toInt().coerceIn(1, data.lastIndex) else data.size
                                        val train = data.take(split)
                                        val validation = if (split < data.size) data.drop(split) else train
                                        listOf(0.01, 0.03, 0.08).map { rate ->
                                            val worker = currentCoroutineContext()
                                            val config = TrainingConfig(layers, 60, rate, Optimizer.ADAM, activation, 16)
                                            val model = DenseNetwork(train.first().first.size, train.first().second.size, config)
                                            val trained = model.train(train.map { it.first }, train.map { it.second }, 60, { _, _ -> }, validation.map { it.first }, validation.map { it.second }, ensureActive = { worker.ensureActive() })
                                            ExperimentScore("Adam · learning rate $rate", trained.history.lastOrNull()?.validationMae ?: error("Нет метрики"), model)
                                        }.sortedBy { it.mae }
                                    }
                                    experiments = result
                                    bestNetwork = result.firstOrNull()?.network
                                    bestMae = result.firstOrNull()?.mae ?: Double.POSITIVE_INFINITY
                                    message = if (allData.size < 5) "Готово. Для маленького набора проверка совпадает с обучающей выборкой." else "Готово. Выбрана конфигурация с минимальной проверочной MAE."
                                } catch (e: Exception) {
                                    message = e.message ?: "Эксперимент завершился с ошибкой"
                                } finally { running = false }
                            }
                        }.onFailure { message = it.message ?: "Проверь архитектуру" }
                    }.onFailure { message = it.message ?: "Проверь набор данных" }
                }, modifier = Modifier.fillMaxWidth()) { Text(if (running) "Идёт эксперимент…" else "Запустить 3 эксперимента") }
                experiments.forEachIndexed { index, item ->
                    Card(Modifier.fillMaxWidth(), colors = CardDefaults.cardColors(containerColor = Color(0xFF171B2E))) {
                        Column(Modifier.padding(12.dp)) {
                            Text("${index + 1}. ${item.label}")
                            val formattedMae = "%.6f".format(item.mae)
                            Text("Validation MAE: $formattedMae")
                        }
                    }
                }
                if (bestNetwork != null) {
                    Button(onClick = {
                        val formattedMae = "%.5f".format(bestMae)
                        runCatching { SavedNetworkStore.save(context, "Эксперимент · MAE $formattedMae", bestNetwork!!) }
                            .onSuccess { onModelsChanged(); message = "Лучшая модель сохранена в галерею." }
                            .onFailure { message = it.message ?: "Не удалось сохранить модель" }
                    }, modifier = Modifier.fillMaxWidth()) { Text("Сохранить лучший результат") }
                }
                Text("Автоподбор ограничен тремя вариантами learning rate и 60 эпохами, чтобы не перегружать телефон. Это базовый поиск, не гарантия глобально лучшей модели.")
            }
        }
        message?.let { Text(it, color = if (it.contains("ошиб", true) || it.contains("некоррект", true)) MaterialTheme.colorScheme.error else Color(0xFF54D6C7)) }
    }
    AdvancedResearchPanel(entries, rowsText, onModelsChanged)
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun EnumLabDropdown(label: String, selected: String, options: List<String>, onSelect: (String) -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    ExposedDropdownMenuBox(expanded = expanded, onExpandedChange = { expanded = it }) {
        OutlinedTextField(value = selected, onValueChange = {}, readOnly = true, label = { Text(label) }, modifier = Modifier.menuAnchor().fillMaxWidth())
        ExposedDropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            options.forEach { option -> DropdownMenuItem(text = { Text(option) }, onClick = { onSelect(option); expanded = false }) }
        }
    }
}
