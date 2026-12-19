package com.neurocreate

import android.os.Bundle
import android.content.Intent
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.Executor
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class NeuroCreateV2Activity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { ChatFirstApp(filesDir.absolutePath) }
    }
}

private data class PairRow(val id: Long, val prompt: String, val answer: String)
private data class ChatLine(val user: Boolean, val text: String)

private fun isNumericSeries(text: String): Boolean {
    val parts = text.trim().split(Regex("[;\\s]+|,(?=\\s)")).filter { it.isNotBlank() }
    return parts.size >= 3 && parts.all { it.replace(',', '.').toDoubleOrNull()?.isFinite() == true }
}

private fun isForecastRequest(text: String): Boolean =
    text.startsWith("/прогноз", ignoreCase = true) || isNumericSeries(text)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun ChatFirstApp(directory: String) {
    val context = androidx.compose.ui.platform.LocalContext.current
    val scope = rememberCoroutineScope()
    val store = remember { CharacterModelStore(java.io.File(directory, "neuro_models")) }
    var tab by remember { mutableIntStateOf(1) }
    var pairs by remember { mutableStateOf(emptyList<PairRow>()) }
    var corpusText by remember { mutableStateOf("") }
    var prompt by remember { mutableStateOf("") }
    var answer by remember { mutableStateOf("") }
    var modelName by remember { mutableStateOf("Моя первая сеть") }
    var targetError by remember { mutableStateOf("5") }
    var rateText by remember { mutableStateOf("0.01") }
    var errorPercent by remember { mutableDoubleStateOf(100.0) }
    var optimizer by remember { mutableStateOf(Optimizer.ADAM) }
    val stopSignal = remember { AtomicBoolean(false) }
    var hidden by remember { mutableStateOf("32") }
    var useLiquidLayer by remember { mutableStateOf(true) }
    var economyMode by remember { mutableStateOf(true) }
    val thermalStatus = remember { mutableIntStateOf(-1) }
    val thermalStatusCode = remember { AtomicInteger(-1) }
    DisposableEffect(context) {
        val powerManager = context.getSystemService(android.content.Context.POWER_SERVICE) as? PowerManager
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && powerManager != null) {
            thermalStatus.intValue = powerManager.currentThermalStatus
            thermalStatusCode.set(powerManager.currentThermalStatus)
            val mainExecutor = Executor { command -> Handler(Looper.getMainLooper()).post(command) }
            val listener = PowerManager.OnThermalStatusChangedListener { status ->
                thermalStatusCode.set(status)
                thermalStatus.intValue = status
            }
            powerManager.addThermalStatusListener(mainExecutor, listener)
            onDispose { powerManager.removeThermalStatusListener(listener) }
        } else {
            thermalStatus.intValue = -1
            thermalStatusCode.set(-1)
            onDispose { }
        }
    }
    var training by remember { mutableStateOf(false) }
    var progress by remember { mutableIntStateOf(0) }
    var loss by remember { mutableDoubleStateOf(0.0) }
    var chart by remember { mutableStateOf(emptyList<LanguageTrainingPoint>()) }
    var status by remember { mutableStateOf("Добавь разнообразные примеры запросов и ответов") }
    var error by remember { mutableStateOf<String?>(null) }
    var models by remember { mutableStateOf(emptyList<StoredCharacterModel>()) }
    LaunchedEffect(Unit) {
        models = withContext(Dispatchers.IO) { runCatching { store.list() }.getOrDefault(emptyList()) }
    }
    var active by remember { mutableStateOf<StoredCharacterModel?>(null) }
    var chatInput by remember { mutableStateOf("") }
    var messages by remember { mutableStateOf(listOf(ChatLine(false, "Выбери обученную сеть в разделе «Модели», чтобы начать диалог."))) }
    var generating by remember { mutableStateOf(false) }
    val imagePicker = androidx.activity.compose.rememberLauncherForActivityResult(
        androidx.activity.result.contract.ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null && !generating) {
            generating = true
            messages = messages + ChatLine(true, "Изображение")
            scope.launch {
                try {
                    val result = withContext(Dispatchers.IO) {
                        val dir = java.io.File(directory, "neuro_models/cnn")
                        val file = dir.listFiles()?.filter { it.isFile && it.extension == "nccn" }
                            ?.maxByOrNull { it.lastModified() } ?: error("Сначала обучи CNN в разделе данных.")
                        val model = ConvolutionalClassifier.load(file)
                        val labelsFile = java.io.File(file.absolutePath + ".labels")
                        val labels = if (labelsFile.isFile && labelsFile.length() <= 8192) labelsFile.readLines().map { it.trim() }.filter { it.isNotBlank() } else emptyList()
                        val views = readImageViews(context, uri)
                        val index = model.predictViews(views.map { CnnImage(it) })
                        labels.getOrNull(index) ?: "Класс ${index + 1}"
                    }
                    messages = messages + ChatLine(false, "Результат CNN: $result")
                } catch (e: Exception) {
                    messages = messages + ChatLine(false, e.message ?: "Не удалось распознать изображение.")
                } finally { generating = false }
            }
        }
    }
    var imageLab by remember { mutableStateOf(false) }
    var benchmarking by remember { mutableStateOf(false) }
    var benchmarkReport by remember { mutableStateOf<String?>(null) }
    var validationPairs by remember { mutableStateOf(listOf<PairRow>()) }
    var validationPrompt by remember { mutableStateOf("") }
    var validationAnswer by remember { mutableStateOf("") }
    var qualityReport by remember { mutableStateOf<String?>(null) }
    var promptLabExpanded by remember { mutableStateOf(false) }
    var generationTemperature by remember { mutableFloatStateOf(0.85f) }
    var generationTopK by remember { mutableIntStateOf(16) }
    var generationRepetitionPenalty by remember { mutableFloatStateOf(1.12f) }
    MaterialTheme(colorScheme = darkColorScheme(
        primary = Color(0xFFFFFFFF), secondary = Color(0xFFBDBDBD),
        background = Color(0xFF000000), surface = Color(0xFF171717)
    )) {
        Scaffold(
            topBar = { TopAppBar(title = { Text("Neuro Create") }, colors = TopAppBarDefaults.topAppBarColors(containerColor = Color(0xFF080808))) },
            bottomBar = {
                if (!imageLab) NavigationBar {
                    listOf("Обучение", "Чат", "Модели", "Данные", "Прогноз").forEachIndexed { i, label ->
                        NavigationBarItem(
                            selected = tab == i,
                            onClick = { tab = i },
                            icon = { Text(listOf("⚙", "◉", "▣", "⌁", "↗")[i]) },
                            label = { Text(label) }
                        )
                    }
                }
            },
            containerColor = Color(0xFF000000)
        ) { padding ->
            if (imageLab) {
                CnnImageLab(java.io.File(directory, "neuro_models/cnn"), onBackToRnn = { imageLab = false })
            } else when (tab) {
                0 -> Column(Modifier.padding(padding).padding(16.dp).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Text("Обучение", style = MaterialTheme.typography.headlineSmall)
                    OutlinedTextField(modelName, { modelName = it.take(48) }, label = { Text("Название нейросети") }, modifier = Modifier.fillMaxWidth(), singleLine = true)
                    OutlinedTextField(prompt, { prompt = it.take(1900) }, label = { Text("Запрос пользователя (до 1900 символов)") }, modifier = Modifier.fillMaxWidth(), minLines = 2)
                    OutlinedTextField(answer, { answer = it.take(500) }, label = { Text("Ожидаемый ответ (до 500 символов)") }, modifier = Modifier.fillMaxWidth(), minLines = 2)
                    Divider()
                    Text("Обучение на обычном тексте", style = MaterialTheme.typography.titleMedium)
                    OutlinedTextField(value = corpusText, onValueChange = { corpusText = it.take(6_000) }, label = { Text("Текст для обучения (до 6 000 символов)") }, modifier = Modifier.fillMaxWidth(), minLines = 5, maxLines = 10)
                    Text("Символов: ${corpusText.length}/6000 · Текст будет добавлен к общей обучающей выборке.")
                    OutlinedButton(enabled = !training && corpusText.isNotBlank(), onClick = {
                        try {
                            val generated = TextCorpusImporter.toTrainingPairs(corpusText)
                            val existing = pairs.map { it.prompt.lowercase() to it.answer.lowercase() }.toSet()
                            val additions = generated.filter { (q, a) -> (q.lowercase() to a.lowercase()) !in existing }
                            val conflicts = additions.any { (q, a) -> pairs.any { it.prompt.equals(q, true) && !it.answer.equals(a, true) } }
                            val totalChars = pairs.sumOf { it.prompt.length + it.answer.length } + additions.sumOf { it.first.length + it.second.length }
                            if (generated.isEmpty()) error = "Добавь больше текста — нужно хотя бы два фрагмента."
                            else if (conflicts) error = "Найдены одинаковые контексты с разными продолжениями. Удали конфликтующие данные или измени текст."
                            else if (pairs.size + additions.size > 300 || totalChars > 20_000) error = "Не хватает места в выборке. Удали часть примеров перед добавлением текста."
                            else if (additions.isEmpty()) error = "Этот текст уже есть в обучающей выборке."
                            else {
                                pairs = pairs + additions.map { (q, a) -> PairRow(System.nanoTime(), q, a) }
                                corpusText = ""
                                error = null
                                status = "Добавлено фрагментов текста: ${additions.size}. Теперь можно обучать сеть."
                            }
                        } catch (e: IllegalArgumentException) { error = e.message ?: "Не удалось обработать текст." }
                    }, modifier = Modifier.fillMaxWidth()) { Text("Добавить текст в обучающую выборку") }
                    Divider()
                    Button(onClick = {
                        val cleanPrompt = prompt.trim()
                        val cleanAnswer = answer.trim()
                        val hasConflict = pairs.any {
                            it.prompt.equals(cleanPrompt, ignoreCase = true) &&
                                !it.answer.equals(cleanAnswer, ignoreCase = true)
                        }
                        if (cleanPrompt.isBlank() || cleanAnswer.isBlank()) error = "Заполни запрос и ожидаемый ответ."
                        else if (hasConflict) error = "Этот запрос уже связан с другим ответом. Уточни формулировку или удали старую пару."
                        else if (pairs.size >= 300 || pairs.sumOf { it.prompt.length + it.answer.length } + cleanPrompt.length + cleanAnswer.length > 20000) error = "Лимит: 300 пар и 20 000 символов. Удали часть примеров."
                        else if (pairs.any { it.prompt.equals(cleanPrompt, true) && it.answer.equals(cleanAnswer, true) }) error = "Такая пара уже добавлена."
                        else { pairs = pairs + PairRow(System.currentTimeMillis(), cleanPrompt, cleanAnswer); prompt = ""; answer = ""; error = null }
                    }, modifier = Modifier.fillMaxWidth()) { Text("Добавить пару в обучающие данные") }
                    Text("Примеров: ${pairs.size}", style = MaterialTheme.typography.titleMedium)
                    if (pairs.size > 20) Text("Показаны последние 20 примеров. Все данные участвуют в обучении.")
                    pairs.takeLast(20).forEach { row ->
                        ElevatedCard {
                            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                Text("Запрос: ${row.prompt}", style = MaterialTheme.typography.bodyMedium)
                                Text("Ответ: ${row.answer}", color = Color(0xFFBDBDBD))
                                TextButton(onClick = { pairs = pairs.filterNot { it.id == row.id } }) { Text("Удалить") }
                            }
                        }
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedTextField(targetError, { targetError = it.filter { ch -> ch.isDigit() || ch == '.' || ch == ',' }.take(5) }, label = { Text("Целевая ошибка, % (0 = режим до 60 000 эпох)") }, modifier = Modifier.weight(1.4f), singleLine = true)
                        OutlinedTextField(hidden, { hidden = it.filter(Char::isDigit).take(3) }, label = { Text("Нейронов в рекуррентном слое") }, modifier = Modifier.weight(1f), singleLine = true)
                    }
                    OutlinedTextField(rateText, { rateText = it.filter { ch -> ch.isDigit() || ch == '.' || ch == ',' }.take(8) }, label = { Text("Скорость обучения") }, modifier = Modifier.fillMaxWidth(), singleLine = true)
                    EnumDropdownV2("Алгоритм градиентного спуска", optimizer, Optimizer.entries) { optimizer = it }
                    Row(verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) {
                        Column(Modifier.weight(1f)) {
                            Text("Жидкий рекуррентный слой (LTC)", style = MaterialTheme.typography.titleMedium)
                            Text("Обучаемые временные постоянные и динамическое состояние.", style = MaterialTheme.typography.bodySmall)
                        }
                        Switch(checked = useLiquidLayer, onCheckedChange = { useLiquidLayer = it })
                    }
                    Text(if (useLiquidLayer) "LTC включён: градиенты проходят через время, tau и равновесное состояние обучаются вместе с весами." else "Используется обычный tanh-RNN.")
                    Row(verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) {
                        Column(Modifier.weight(1f)) {
                            Text("Экономный режим", style = MaterialTheme.typography.titleMedium)
                            Text("Низкий приоритет CPU и паузы при повышении температуры. Обучение медленнее, нагрузка мягче.", style = MaterialTheme.typography.bodySmall)
                            Text("Тепловой статус: " + when (thermalStatus.intValue) {
                                PowerManager.THERMAL_STATUS_NONE -> "нормальный"
                                PowerManager.THERMAL_STATUS_LIGHT -> "лёгкий нагрев"
                                PowerManager.THERMAL_STATUS_MODERATE -> "умеренный нагрев"
                                PowerManager.THERMAL_STATUS_SEVERE -> "сильный нагрев"
                                PowerManager.THERMAL_STATUS_CRITICAL -> "критический"
                                PowerManager.THERMAL_STATUS_EMERGENCY -> "аварийный"
                                PowerManager.THERMAL_STATUS_SHUTDOWN -> "защита отключения"
                                else -> "недоступен на этом Android"
                            }, style = MaterialTheme.typography.bodySmall)
                        }
                        Switch(checked = economyMode, onCheckedChange = { economyMode = it })
                    }
                    Text("Токенизация: byte-level BPE. Частые последовательности байтов объединяются в подсловные токены; редкие символы и эмодзи сохраняются через UTF-8 byte fallback.")
                    Button(enabled = !training && pairs.isNotEmpty(), onClick = {
                        val target = targetError.trim().replace(',', '.').toDoubleOrNull()
                        val neuronCount = hidden.toIntOrNull()
                        val learningRate = rateText.trim().replace(',', '.').toDoubleOrNull()
                        if (modelName.isBlank() || target == null || !target.isFinite() || target !in 0.0..100.0 || neuronCount == null || neuronCount !in 8..128 || learningRate == null || !learningRate.isFinite() || learningRate !in 1e-6..1.0) {
                            error = "Укажи название, целевую ошибку от 0 до 100% и 8–128 нейронов."; return@Button
                        }
                        stopSignal.set(false)
                        training = true; progress = 0; loss = 0.0; errorPercent = 100.0; chart = emptyList(); error = null
                        status = "Построение BPE-словаря и подготовка последовательностей…"
                        val data = pairs.map { it.prompt to it.answer }
                        val name = modelName.trim()
                        scope.launch {
                            val trainingContext = currentCoroutineContext()
                            try {
                                val trained = withContext(Dispatchers.Default) {
                                    val oldPriority = android.os.Process.getThreadPriority(android.os.Process.myTid())
                                    if (economyMode) android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND)
                                    try {
                                        CharacterLanguageModel.train(
                                            data, neuronCount!!, learningRate!!, optimizer, target!!,
                                            useLiquidLayer = useLiquidLayer,
                                            onProgress = { e, l, errorRate ->
                                                scope.launch { progress = e; loss = l; errorPercent = errorRate }
                                            },
                                            shouldStop = { stopSignal.get() || !trainingContext.isActive },
                                            cooldownMillis = if (economyMode) 8L else 0L,
                                            thermalCooldownMillis = {
                                                when (thermalStatusCode.get()) {
                                                    PowerManager.THERMAL_STATUS_MODERATE -> 12L
                                                    PowerManager.THERMAL_STATUS_SEVERE -> 30L
                                                    PowerManager.THERMAL_STATUS_CRITICAL -> 60L
                                                    PowerManager.THERMAL_STATUS_EMERGENCY,
                                                    PowerManager.THERMAL_STATUS_SHUTDOWN -> 100L
                                                    else -> 0L
                                                }
                                            }
                                        )
                                    } finally {
                                        android.os.Process.setThreadPriority(oldPriority)
                                    }
                                }
                                val saved = withContext(Dispatchers.IO) { store.save(name, trained) }
                                active = saved; models = withContext(Dispatchers.IO) { store.list() }; chart = trained.history
                                status = if (stopSignal.get()) "Обучение остановлено. Текущая модель сохранена на устройстве." else "Обучение завершено. Модель сохранена на устройстве."
                                messages = listOf(ChatLine(false, "Я — ${saved.name}. Можешь начать диалог.")); tab = 1
                            } catch (e: CancellationException) {
                                throw e
                            } catch (e: Exception) {
                                error = e.message ?: "Не удалось обучить модель"
                                status = "Ошибка обучения"
                            } finally { training = false }
                        }
                    }, modifier = Modifier.fillMaxWidth()) { Text(if (training) "Обучение…" else "Обучить и сохранить нейросеть") }
                    Text(status)
                    if (training) {
                        LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                        Text("Эпоха: $progress · Loss: ${"%.5f".format(loss)} · Ошибка: ${"%.2f".format(errorPercent)}%")
                        Text(if (targetError.toDoubleOrNull() == 0.0) "Режим 0%: проверка каждые 10 000 эпох, максимум 5 повторов после первой проверки." else "Обучение продолжается до достижения заданной ошибки или ручной остановки.")
                        OutlinedButton(onClick = { stopSignal.set(true) }, modifier = Modifier.fillMaxWidth()) { Text("Остановить обучение") }
                    }
                    error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                    Text("Обучение выполняется локально. Долгие запуски нагревают телефон и расходуют заряд. Если цель недостижима, останови процесс — текущие веса сохранятся.")
                }
                1 -> Column(Modifier.padding(padding).padding(12.dp).fillMaxSize()) {
                    Text(active?.name ?: "Модель не выбрана", color = Color(0xFFBDBDBD))
                    TextButton(onClick = { promptLabExpanded = !promptLabExpanded }) {
                        Text(if (promptLabExpanded) "Скрыть Prompt Lab" else "Открыть Prompt Lab · параметры генерации")
                    }
                    if (promptLabExpanded) {
                        ElevatedCard(Modifier.fillMaxWidth()) {
                            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                Text("Temperature: ${"%.2f".format(generationTemperature)}")
                                Slider(
                                    value = generationTemperature,
                                    onValueChange = { generationTemperature = it },
                                    valueRange = 0.1f..2.0f
                                )
                                Text("Top-K: $generationTopK")
                                Slider(
                                    value = generationTopK.toFloat(),
                                    onValueChange = { generationTopK = it.toInt().coerceIn(1, active?.model?.tokenCount ?: 512) },
                                    valueRange = 1f..(active?.model?.tokenCount ?: 512).toFloat(),
                                    steps = ((active?.model?.tokenCount ?: 512) - 2).coerceAtLeast(0)
                                )
                                Text("Штраф повторов: ${"%.2f".format(generationRepetitionPenalty)}")
                                Slider(
                                    value = generationRepetitionPenalty,
                                    onValueChange = { generationRepetitionPenalty = it },
                                    valueRange = 1.0f..2.0f
                                )
                                TextButton(onClick = {
                                    generationTemperature = 0.85f
                                    generationTopK = 16
                                    generationRepetitionPenalty = 1.12f
                                }) { Text("Сбросить параметры") }
                            }
                        }
                    }
                    LazyColumn(Modifier.weight(1f).fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        items(messages) { line ->
                            Row(Modifier.fillMaxWidth(), horizontalArrangement = if (line.user) Arrangement.End else Arrangement.Start) {
                                Surface(color = if (line.user) Color(0xFF303030) else Color(0xFF242424), shape = MaterialTheme.shapes.large) {
                                    Text(line.text, Modifier.padding(12.dp))
                                }
                            }
                        }
                    }
                    if (generating || benchmarking) LinearProgressIndicator(Modifier.fillMaxWidth())
                    benchmarkReport?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = Color(0xFFBDBDBD)) }
                    OutlinedButton(
                        enabled = active?.model != null && !generating && !benchmarking,
                        onClick = {
                            val selectedModel = active?.model
                            if (selectedModel != null) {
                                benchmarking = true
                                benchmarkReport = "Проверка производительности…"
                                scope.launch {
                                    try {
                                        val result = withContext(Dispatchers.Default) {
                                            InferenceBenchmark.run(selectedModel)
                                        }
                                        benchmarkReport = "Медиана: первый символ ${"%.1f".format(result.medianFirstTokenMs)} мс · ответ ${"%.1f".format(result.medianTotalMs)} мс · ${"%.1f".format(result.medianCharsPerSecond)} симв./с (${result.runs} запуска)"
                                    } catch (e: Exception) {
                                        benchmarkReport = "Тест не выполнен: ${e.message ?: "ошибка"}"
                                    } finally {
                                        benchmarking = false
                                    }
                                }
                            }
                        },
                        modifier = Modifier.fillMaxWidth()
                    ) { Text(if (benchmarking) "Тестирование…" else "Проверить скорость модели") }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) {
                        IconButton(onClick = { imagePicker.launch(arrayOf("image/*")) }, enabled = !generating && !benchmarking) { Text("▧") }
                        OutlinedTextField(chatInput, { chatInput = it.take(1_900) }, modifier = Modifier.weight(1f), label = { Text("Сообщение") }, enabled = !generating)
                        IconButton(
                            enabled = chatInput.isNotBlank() && !generating && (active != null || isForecastRequest(chatInput)),
                            onClick = {
                                val text = chatInput.trim(); chatInput = ""; messages = messages + ChatLine(true, text); generating = true
                                val model = active?.model
                                scope.launch {
                                    try {
                                        // The current RNN is trained on single question-answer pairs, not serialized multi-turn transcripts.
                                        // Feed the exact current user message so inference matches the training prompt distribution.
                                        val response = withContext(Dispatchers.Default) {
                                            if (isForecastRequest(text)) {
                                                val rows = (if (text.startsWith("/прогноз", ignoreCase = true)) text.drop(8).trim() else text).lines().filter { it.isNotBlank() }
                                                val result = UniversalForecaster().predict(rows)
                                                result.numeric?.let { numeric ->
                                                    val history = rows.flatMap { it.split(Regex("[;\\s]+|,(?=\\s)")).filter { part -> part.isNotBlank() } }.mapNotNull { it.replace(',', '.').toDoubleOrNull() }
                                                    val values = history + numeric.points.map { it.value }
                                                    val low = values.minOrNull() ?: 0.0
                                                    val high = values.maxOrNull() ?: 0.0
                                                    val bars = "▁▂▃▄▅▆▇█"
                                                    val graph = values.joinToString("") { v ->
                                                        val level = if (high == low) 3 else (((v - low) / (high - low)) * 7).toInt().coerceIn(0, 7)
                                                        bars[level].toString()
                                                    }
                                                    "График (история → прогноз):\n$graph\n" +
                                                        numeric.points.joinToString("\n") { "+${it.step}: ${"%.3f".format(it.value)}" }
                                                }
                                                    ?: result.events?.predictions?.joinToString("\n") { "${it.event}: ${"%.1f".format(it.probability * 100)}%" }?.ifBlank { "Недостаточно повторяющихся переходов для прогноза." }.orEmpty()
                                            } else {
                                                val selected = requireNotNull(model)
                                                selected.generate(text, 160, temperature = generationTemperature.toDouble(), topK = generationTopK.coerceIn(1, selected.tokenCount), repetitionPenalty = generationRepetitionPenalty.toDouble())
                                            }
                                        }
                                        messages = messages + ChatLine(false, response.ifBlank { "Пока не могу сформировать ответ. Добавь похожие примеры и переобучи сеть." })
                                    } catch (e: Exception) {
                                        val detail = if (isForecastRequest(text) && e is IllegalArgumentException) e.message else null
                                        messages = messages + ChatLine(false, detail ?: "Не удалось сформировать ответ. Попробуй ещё раз.")
                                    } finally {
                                        generating = false
                                    }
                                }
                            },
                            modifier = Modifier.size(40.dp)
                        ) { Text("➤") }
                    }
                }
                2 -> Column(Modifier.padding(padding).padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Text("Хранилище нейросетей", style = MaterialTheme.typography.headlineSmall)
                    Text("Модели сохраняются во внутренней памяти приложения и доступны без интернета.")
                    if (models.isEmpty()) Text("Пока нет сохранённых моделей.")
                    models.forEach { model ->
                        ElevatedCard {
                            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                Text(model.name, style = MaterialTheme.typography.titleMedium)
                                Text("BPE-RNN · ${model.tokenCount} токенов · веса загрузятся при открытии", color = Color.LightGray)
                                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                    Button(onClick = {
                                        scope.launch {
                                            try {
                                                active = withContext(Dispatchers.IO) { store.load(model.fileName) }
                                                messages = listOf(ChatLine(false, "Модель «${model.name}» загружена. Напиши сообщение."))
                                                tab = 1
                                                error = null
                                            } catch (e: Exception) {
                                                error = e.message ?: "Не удалось открыть модель."
                                            }
                                        }
                                    }) { Text("Открыть чат") }
                                    TextButton(onClick = {
                                        scope.launch {
                                            try {
                                                withContext(Dispatchers.IO) { store.delete(model.fileName) }
                                                models = withContext(Dispatchers.IO) { store.list() }
                                                if (active?.fileName == model.fileName) active = null
                                                error = null
                                            } catch (e: Exception) {
                                                error = e.message ?: "Не удалось удалить модель."
                                            }
                                        }
                                    }) { Text("Удалить") }
                                }
                            }
                        }
                    }
                    Button(onClick = { scope.launch { models = withContext(Dispatchers.IO) { runCatching { store.list() }.getOrDefault(emptyList()) } } }, modifier = Modifier.fillMaxWidth()) { Text("Обновить список") }
                }
                3 -> Column(Modifier.padding(padding).padding(16.dp).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Text("Визуализация данных", style = MaterialTheme.typography.headlineSmall)
                    Text("Количество обучающих примеров: ${pairs.size}")
                    Text("В выборке могут быть как пары «вопрос — ответ», так и примеры продолжения обычного текста.")
                    Text("Количество символов в запросах и контексте: ${pairs.sumOf { it.prompt.length }}")
                    Text("Количество символов в ожидаемых ответах: ${pairs.sumOf { it.answer.length }}")
                    Text("Частота символов в исходных данных")
                    TokenDistribution(pairs)
                    Divider()
                    Text("Независимая проверка качества RNN", style = MaterialTheme.typography.titleLarge)
                    Text("Добавь вопросы и эталонные ответы, которых нет в обучающей выборке. Проверка не изменяет веса модели и показывает teacher-forced метрики.")
                    OutlinedTextField(validationPrompt, { validationPrompt = it.take(1_900) }, label = { Text("Проверочный вопрос") }, modifier = Modifier.fillMaxWidth(), minLines = 2)
                    OutlinedTextField(validationAnswer, { validationAnswer = it.take(500) }, label = { Text("Эталонный ответ") }, modifier = Modifier.fillMaxWidth(), minLines = 2)
                    Button(
                        enabled = validationPrompt.isNotBlank() && validationAnswer.isNotBlank() && validationPairs.size < 300,
                        onClick = {
                            val q = validationPrompt.trim()
                            val a = validationAnswer.trim()
                            val conflict = validationPairs.any { it.prompt.equals(q, ignoreCase = true) && !it.answer.equals(a, ignoreCase = true) }
                            if (conflict) {
                                qualityReport = "В проверочной выборке один вопрос имеет разные эталонные ответы."
                            } else if (validationPairs.none { it.prompt.equals(q, true) && it.answer.equals(a, true) }) {
                                validationPairs = validationPairs + PairRow(System.currentTimeMillis(), q, a)
                                validationPrompt = ""
                                validationAnswer = ""
                                qualityReport = null
                            }
                        },
                        modifier = Modifier.fillMaxWidth()
                    ) { Text("Добавить проверочную пару (${validationPairs.size}/300)") }
                    Button(
                        enabled = active?.model != null && validationPairs.isNotEmpty() && !benchmarking,
                        onClick = {
                            val selectedModel = active?.model
                            val validationData = validationPairs.map { it.prompt to it.answer }
                            val overlapsTraining = validationPairs.any { validation ->
                                pairs.any { trained -> trained.prompt.equals(validation.prompt, ignoreCase = true) }
                            }
                            if (selectedModel != null && overlapsTraining) {
                                qualityReport = "Проверочные вопросы должны отличаться от обучающих. Удали совпадающие вопросы из проверочной выборки."
                            } else if (selectedModel != null) {
                                benchmarking = true
                                qualityReport = "Выполняется независимая проверка…"
                                scope.launch {
                                    try {
                                        val report = withContext(Dispatchers.Default) {
                                            selectedModel.evaluate(validationData)
                                        }
                                        qualityReport = "Примеров: ${report.examples} · токенов: ${report.tokens}\nСредняя потеря: ${"%.4f".format(report.meanLoss)}\nТочность следующего токена: ${"%.1f".format(report.tokenAccuracyPercent)}%\nПолностью совпавшие ответы: ${"%.1f".format(report.exactAnswerAccuracyPercent)}%"
                                    } catch (e: Exception) {
                                        qualityReport = "Проверка не выполнена: ${e.message ?: "ошибка"}"
                                    } finally {
                                        benchmarking = false
                                    }
                                }
                            }
                        },
                        modifier = Modifier.fillMaxWidth()
                    ) { Text(if (benchmarking) "Проверка…" else "Проверить активную модель") }
                    qualityReport?.let { Text(it, style = MaterialTheme.typography.bodyMedium, color = Color(0xFFBDBDBD)) }
                    if (validationPairs.isNotEmpty()) {
                        Text("Проверочные примеры")
                        validationPairs.takeLast(10).forEachIndexed { index, row ->
                            Text("${validationPairs.size - minOf(validationPairs.size, 10) + index + 1}. «${row.prompt}» → «${row.answer}»")
                        }
                    }
                    Text("График Loss последнего обучения")
                    if (chart.isEmpty()) Text("График появится после обучения.") else {
                        Text("Начальный Loss: ${"%.5f".format(chart.first().loss)} · Последний: ${"%.5f".format(chart.last().loss)}")
                        LossChartV2(chart)
                    }
                    OutlinedButton(onClick = { imageLab = true }, modifier = Modifier.fillMaxWidth()) { Text("Обучение изображений") }
                    Text("Пары данных")
                    if (pairs.size > 100) Text("Показаны последние 100 из ${pairs.size} пар.")
                    pairs.takeLast(100).forEachIndexed { i, p ->
                        Text("${pairs.size - minOf(pairs.size, 100) + i + 1}. «${p.prompt}» → «${p.answer}»")
                    }
                }
                else -> EventPredictionScreen()
            }
        }
    }
}

@Composable
private fun EventPredictionScreen() {
    var historyText by remember { mutableStateOf("") }
    var forecast by remember { mutableStateOf<UniversalForecast?>(null) }
    var message by remember { mutableStateOf("") }
    Column(
        Modifier.padding(16.dp).fillMaxSize().verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text("Прогноз", style = MaterialTheme.typography.headlineSmall)
        
        OutlinedTextField(
            value = historyText,
            onValueChange = { historyText = it.take(12000); forecast = null; message = "" },
            label = { Text("Число или событие на строку") },
            modifier = Modifier.fillMaxWidth(),
            minLines = 5
        )
        Button(
            onClick = {
                try {
                    val rows = historyText.lineSequence().map { it.trim() }.filter { it.isNotEmpty() }.toList()
                    forecast = UniversalForecaster().predict(rows)
                    message = if (forecast?.numeric != null) {
                        ""
                    } else if (forecast?.events?.predictions.isNullOrEmpty()) {
                        "Распознаны события, но повторяющихся переходов пока недостаточно для прогноза."
                    } else {
                        ""
                    }
                } catch (e: IllegalArgumentException) {
                    forecast = null
                    message = e.message ?: "Проверь исходные данные."
                }
            },
            enabled = historyText.lineSequence().count { it.isNotBlank() } >= 3,
            modifier = Modifier.fillMaxWidth()
        ) { Text("Построить прогноз") }

        if (message.isNotBlank()) Text(message, color = Color(0xFFBDBDBD), style = MaterialTheme.typography.bodySmall)

        forecast?.numeric?.let { numeric ->
            Text("Числовой прогноз", style = MaterialTheme.typography.titleMedium)
            numeric.points.forEach { point ->
                Text("+${point.step}: ${"%.3f".format(point.value)}  ·  ${"%.3f".format(point.lowerBound)} — ${"%.3f".format(point.upperBound)}")
            }
            Text("MAE: ${"%.4f".format(numeric.validationMae)}", style = MaterialTheme.typography.bodySmall)
        }

        forecast?.events?.let { events ->
            Text("Прогноз событий", style = MaterialTheme.typography.titleMedium)
            events.predictions.forEachIndexed { index, item ->
                ElevatedCard(Modifier.fillMaxWidth()) {
                    Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text("${index + 1}. ${item.event}", style = MaterialTheme.typography.titleMedium)
                        Text("Частота в истории: ${"%.1f".format(item.probability * 100)}% · Совпадений: ${item.observations}")
                        item.medianDelayMillis?.let { delay -> Text("Медианное время до события: ${formatEventDelay(delay)}") }
                    }
                }
            }
            events.timingRegularityPercent?.let { Text("Регулярность временных интервалов: ${"%.0f".format(it)}%") }
        }
    }
}

private fun formatEventDelay(millis: Long): String {
    val minutes = millis / 60_000
    val days = minutes / (24 * 60)
    val hours = (minutes % (24 * 60)) / 60
    val remainder = minutes % 60
    return when {
        days > 0 -> "${days} дн. ${hours} ч."
        hours > 0 -> "${hours} ч. ${remainder} мин."
        else -> "${remainder} мин."
    }
}

@Composable
private fun TokenDistribution(rows: List<PairRow>) {
    val counts = remember(rows) { rows.flatMap { (it.prompt + it.answer).lowercase().toList() }.groupingBy { it }.eachCount().entries.sortedByDescending { it.value }.take(18) }
    Column(verticalArrangement = Arrangement.spacedBy(5.dp)) {
        counts.forEach { entry ->
            Row(verticalAlignment = androidx.compose.ui.Alignment.CenterVertically) {
                Text(if (entry.key == ' ') "␠" else entry.key.toString(), Modifier.width(28.dp))
                Box(Modifier.weight(1f).height(9.dp)) {
                    Canvas(Modifier.fillMaxSize()) {
                        val maxCount = counts.maxOfOrNull { it.value }?.coerceAtLeast(1) ?: 1
                        drawRect(Color(0xFFFFFFFF), size = androidx.compose.ui.geometry.Size(size.width * entry.value / maxCount, size.height))
                    }
                }
                Text(" ${entry.value}", style = MaterialTheme.typography.labelSmall)
            }
        }
        if (counts.isEmpty()) Text("Добавь данные, чтобы увидеть распределение.")
    }
}

@Composable
private fun LossChartV2(points: List<LanguageTrainingPoint>) {
    Canvas(Modifier.fillMaxWidth().height(190.dp)) {
        if (points.size < 2) return@Canvas
        val maxY = points.maxOf { it.loss }.coerceAtLeast(1e-8)
        val minY = points.minOf { it.loss }
        val range = (maxY - minY).coerceAtLeast(1e-8)
        val path = androidx.compose.ui.graphics.Path()
        points.forEachIndexed { i, p ->
            val x = size.width * i / (points.size - 1)
            val y = size.height * (1.0 - (p.loss - minY) / range)
            if (i == 0) path.moveTo(x, y.toFloat()) else path.lineTo(x, y.toFloat())
        }
        drawPath(path, Color(0xFFBDBDBD), style = androidx.compose.ui.graphics.drawscope.Stroke(3.dp.toPx()))
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun <T : Enum<T>> EnumDropdownV2(label: String, selected: T, options: List<T>, onSelect: (T) -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    ExposedDropdownMenuBox(expanded = expanded, onExpandedChange = { expanded = it }) {
        OutlinedTextField(value = selected.name, onValueChange = {}, readOnly = true, label = { Text(label) }, modifier = Modifier.menuAnchor().fillMaxWidth())
        ExposedDropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            options.forEach { option -> DropdownMenuItem(text = { Text(option.name) }, onClick = { onSelect(option); expanded = false }) }
        }
    }
}
