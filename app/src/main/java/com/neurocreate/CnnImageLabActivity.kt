package com.neurocreate

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.RectF
import android.media.ExifInterface
import android.net.Uri
import android.os.Bundle
import android.os.Build
import android.os.PowerManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.result.PickVisualMediaRequest
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.max

class CnnImageLabActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent { CnnImageLab(File(filesDir, "neuro_models/cnn")) }
    }
}

private data class LabeledImage(val label: String, val views: List<DoubleArray>)

@OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)
@Composable
internal fun CnnImageLab(directory: File, onBackToRnn: (() -> Unit)? = null, modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val powerManager = remember(context) {
        context.getSystemService(android.content.Context.POWER_SERVICE) as? PowerManager
    }
    val scope = rememberCoroutineScope()
    var label by remember { mutableStateOf("Класс 1") }
    var samples by remember { mutableStateOf(emptyList<LabeledImage>()) }
    var savedFiles by remember { mutableStateOf(emptyList<File>()) }
    var activeModel by remember { mutableStateOf<ConvolutionalClassifier?>(null) }
    var activeLabels by remember { mutableStateOf(emptyList<String>()) }
    var training by remember { mutableStateOf(false) }
    val stopSignal = remember { AtomicBoolean(false) }
    var progress by remember { mutableIntStateOf(0) }
    var totalEpochs by remember { mutableIntStateOf(0) }
    var loss by remember { mutableStateOf(0.0) }
    var accuracy by remember { mutableStateOf(0.0) }
    var validationAccuracy by remember { mutableStateOf(0.0) }
    var strategyLabel by remember { mutableStateOf("Автоподбор") }
    var strategyGeneration by remember { mutableIntStateOf(1) }
    var strategyCandidate by remember { mutableIntStateOf(1) }
    var status by remember { mutableStateOf("Добавь фотографии и укажи для каждой название класса.") }
    var error by remember { mutableStateOf<String?>(null) }

    fun refreshFiles() {
        savedFiles = directory.listFiles()?.filter { it.isFile && it.extension == "nccn" }?.sortedByDescending { it.lastModified() } ?: emptyList()
    }

    LaunchedEffect(Unit) {
        withContext(Dispatchers.IO) {
            if (!directory.exists()) directory.mkdirs()
        }
        refreshFiles()
    }

    suspend fun readImageViews(uri: Uri): List<DoubleArray> = withContext(Dispatchers.IO) {
        val resolver = context.contentResolver
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        resolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
            ?: kotlin.error("Не удалось открыть изображение из галереи.")
        val sourceWidth = bounds.outWidth
        val sourceHeight = bounds.outHeight
        require(sourceWidth > 0 && sourceHeight > 0 &&
            sourceWidth <= 32_768 && sourceHeight <= 32_768 &&
            sourceWidth.toLong() * sourceHeight.toLong() <= 100_000_000L) {
            "Не удалось определить размер изображения или его разрешение превышает 100 Мп."
        }
        val orientation = runCatching {
            resolver.openInputStream(uri)?.use { stream ->
                ExifInterface(stream).getAttributeInt(
                    ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL
                )
            } ?: ExifInterface.ORIENTATION_NORMAL
        }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)

        // Decode one bounded overview rather than relying on provider-dependent region decoders.
        var sampleSize = 1
        while (max(sourceWidth / sampleSize, sourceHeight / sampleSize) > 512) sampleSize *= 2
        val options = BitmapFactory.Options().apply {
            inSampleSize = sampleSize
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decoded = resolver.openInputStream(uri)?.use {
            BitmapFactory.decodeStream(it, null, options)
        } ?: kotlin.error("Не удалось декодировать изображение. Попробуй PNG, JPEG или WebP.")

        val orientationMatrix = Matrix().apply {
            when (orientation) {
                ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> postScale(-1f, 1f)
                ExifInterface.ORIENTATION_ROTATE_180 -> postRotate(180f)
                ExifInterface.ORIENTATION_FLIP_VERTICAL -> postScale(1f, -1f)
                ExifInterface.ORIENTATION_TRANSPOSE -> { postRotate(90f); postScale(-1f, 1f) }
                ExifInterface.ORIENTATION_ROTATE_90 -> postRotate(90f)
                ExifInterface.ORIENTATION_TRANSVERSE -> { postRotate(-90f); postScale(-1f, 1f) }
                ExifInterface.ORIENTATION_ROTATE_270 -> postRotate(-90f)
            }
        }
        val oriented = if (orientation in ExifInterface.ORIENTATION_FLIP_HORIZONTAL..ExifInterface.ORIENTATION_ROTATE_270 &&
            orientation != ExifInterface.ORIENTATION_NORMAL) {
            Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, orientationMatrix, true)
        } else decoded
        if (oriented !== decoded) decoded.recycle()

        fun toTensor(source: Bitmap): DoubleArray {
            val fitted = Bitmap.createBitmap(32, 32, Bitmap.Config.ARGB_8888)
            try {
                val canvas = Canvas(fitted)
                canvas.drawColor(android.graphics.Color.BLACK)
                val fit = ImageFitCalculator.fit(source.width, source.height)
                val destination = RectF(
                    fit.left, fit.top, fit.left + fit.width, fit.top + fit.height
                )
                canvas.drawBitmap(source, null, destination, Paint(Paint.FILTER_BITMAP_FLAG or Paint.DITHER_FLAG))
                return DoubleArray(32 * 32) { index ->
                    val pixel = fitted.getPixel(index % 32, index / 32)
                    val red = (pixel shr 16 and 0xff) / 255.0
                    val green = (pixel shr 8 and 0xff) / 255.0
                    val blue = (pixel and 0xff) / 255.0
                    (0.299 * red + 0.587 * green + 0.114 * blue).coerceIn(0.0, 1.0)
                }
            } finally {
                fitted.recycle()
            }
        }

        val views = mutableListOf<DoubleArray>()
        try {
            views += toTensor(oriented)
            if (max(oriented.width, oriented.height) > 256) {
                val xMid = oriented.width / 2
                val yMid = oriented.height / 2
                val regions = when {
                    oriented.width > 1 && oriented.height > 1 -> listOf(
                        intArrayOf(0, 0, xMid, yMid),
                        intArrayOf(xMid, 0, oriented.width - xMid, yMid),
                        intArrayOf(0, yMid, xMid, oriented.height - yMid),
                        intArrayOf(xMid, yMid, oriented.width - xMid, oriented.height - yMid)
                    )
                    oriented.width > 1 -> listOf(
                        intArrayOf(0, 0, xMid, oriented.height),
                        intArrayOf(xMid, 0, oriented.width - xMid, oriented.height)
                    )
                    oriented.height > 1 -> listOf(
                        intArrayOf(0, 0, oriented.width, yMid),
                        intArrayOf(0, yMid, oriented.width, oriented.height - yMid)
                    )
                    else -> emptyList()
                }
                regions.forEach { region ->
                    val crop = Bitmap.createBitmap(oriented, region[0], region[1], region[2], region[3])
                    try {
                        views += toTensor(crop)
                    } finally {
                        crop.recycle()
                    }
                }
            }
        } finally {
            oriented.recycle()
        }
        views
    }
    val addPhoto = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) {
            scope.launch {
                try {
                    require(label.isNotBlank()) { "Сначала укажи название класса." }
                    require(samples.size < 200) { "Пока действует лимит 200 фотографий на набор." }
                    val views = readImageViews(uri)
                    samples = samples + LabeledImage(label.trim().take(40), views)
                    status = "Фотография добавлена: ${views.size} представления (общий вид и фрагменты) в класс «${label.trim()}»."
                    error = null
                } catch (e: Exception) {
                    error = e.message ?: "Не удалось добавить фотографию."
                }
            }
        }
    }

    val classifyPhoto = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) {
            scope.launch {
                try {
                    val model = activeModel ?: kotlin.error("Сначала загрузи или обучи модель.")
                    val views = readImageViews(uri)
                    val predicted = withContext(Dispatchers.Default) {
                        model.predictViews(views.map { CnnImage(it) })
                    }
                    status = "Результат: ${activeLabels.getOrNull(predicted) ?: "Класс $predicted"} (класс ${predicted + 1})."
                    error = null
                } catch (e: Exception) {
                    error = e.message ?: "Не удалось распознать изображение."
                }
            }
        }
    }

    MaterialTheme(colorScheme = darkColorScheme(
        primary = Color(0xFFFFFFFF), secondary = Color(0xFFBDBDBD),
        background = Color(0xFF000000), surface = Color(0xFF171717)
    )) {
        Scaffold(
            modifier = modifier,
            topBar = { if (onBackToRnn == null) TopAppBar(title = { Text("Обучение изображений") }) }
        ) { padding ->
            LazyColumn(
                modifier = Modifier.fillMaxSize().padding(padding).padding(16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                item {
                    Text("Локальная свёрточная нейросеть", style = MaterialTheme.typography.headlineSmall)
                    if (onBackToRnn != null) {
                        OutlinedButton(onClick = onBackToRnn, modifier = Modifier.fillMaxWidth()) {
                            Text("Вернуться к текстовой модели")
                        }
                    }
                    Text("Квадратные и прямоугольные изображения поддерживаются. Разрешение уменьшается перед обработкой; пропорции сохраняются, пустые участки заполняются чёрным. Для крупных изображений дополнительно анализируются фрагменты. Обработка полностью офлайн.")
                    OutlinedTextField(
                        value = label,
                        onValueChange = { label = it.take(40) },
                        label = { Text("Название класса для следующей фотографии") },
                        modifier = Modifier.fillMaxWidth(),
                        singleLine = true
                    )
                    Button(
                        onClick = { addPhoto.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                        enabled = !training && samples.size < 200,
                        modifier = Modifier.fillMaxWidth()
                    ) { Text("＋ Добавить фотографию из галереи") }
                    Text("Фотографий в наборе: ${samples.size} · классов: ${samples.map { it.label }.distinct().size}")
                    OutlinedButton(
                        onClick = {
                            val classes = samples.map { it.label }.distinct().sorted()
                            if (classes.size < 2 || classes.size > 128) {
                                error = "Нужно от 2 до 128 разных классов."
                                return@OutlinedButton
                            }
                            val snapshot = samples.toList()
                            val perClass = snapshot.groupBy { it.label }.values.map { it.shuffled() }
                            if (perClass.any { it.size < 3 }) {
                                error = "Добавь минимум три фотографии на каждый класс: две для обучения и одну для проверки."
                                return@OutlinedButton
                            }
                            val trainingSamples = perClass.flatMap { it.dropLast(1) }
                            val validationSamples = perClass.map { it.last() }
                            val trainingViewCount = trainingSamples.sumOf { it.views.size.toLong() }
                            val workPerImage = 8L * 30 * 30 * 3 * 3 + 8L * 15 * 15 * classes.size
                            val plannedEpochs = minOf(300, (200_000_000L / (trainingViewCount * workPerImage)).toInt())
                            if (plannedEpochs < 1) {
                                error = "Набор слишком велик для безопасного запуска на телефоне."
                                return@OutlinedButton
                            }
                            stopSignal.set(false)
                            training = true
                            progress = 0
                            totalEpochs = plannedEpochs
                            loss = 0.0
                            accuracy = 0.0
                            validationAccuracy = 0.0
                            error = null
                            status = if (plannedEpochs >= 100) {
                                "Обучение CNN на устройстве…"
                            } else {
                                "План — $plannedEpochs эпох. Для полного автоподбора нужно минимум 100, поэтому используется Adam."
                            }
                            strategyLabel = if (plannedEpochs >= 100) {
                                "Подбор оптимизатора"
                            } else {
                                "Adam · автоподбор требует 100 эпох"
                            }
                            strategyGeneration = if (plannedEpochs >= 100) 1 else 0
                            strategyCandidate = 1
                            scope.launch {
                                val trainingContext = currentCoroutineContext()
                                try {
                                    val model = withContext(Dispatchers.Default) {
                                        val indices = classes.withIndex().associate { it.value to it.index }
                                        val config = CnnConfig(
                                            imageWidth = 32, imageHeight = 32, inputChannels = 1,
                                            filters = 8, kernelSize = 3, poolSize = 2,
                                            classes = classes.size, learningRate = 0.01
                                        )
                                        val network = ConvolutionalClassifier(config)
                                        val trainingThreadId = android.os.Process.myTid()
                                        val previousThreadPriority = android.os.Process.getThreadPriority(trainingThreadId)
                                        try {
                                            android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND)
                                            val history = network.train(
                                            training = trainingSamples.flatMap { sample -> sample.views.map { CnnImage(it, indices.getValue(sample.label)) } },
                                            validation = validationSamples.flatMap { sample -> sample.views.map { CnnImage(it, indices.getValue(sample.label)) } },
                                            epochs = plannedEpochs,
                                            shouldStop = { stopSignal.get() || !trainingContext.isActive },
                                            onProgress = { point ->
                                                scope.launch {
                                                    progress = point.epoch
                                                    loss = point.loss
                                                    accuracy = point.accuracyPercent
                                                    validationAccuracy = point.validationAccuracyPercent
                                                    strategyLabel = point.optimizerName
                                                    strategyGeneration = point.generation
                                                    strategyCandidate = point.candidate
                                                }
                                            },
                                            cooldownMillis = {
                                                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                                                    when (powerManager?.currentThermalStatus) {
                                                        PowerManager.THERMAL_STATUS_MODERATE -> 20L
                                                        PowerManager.THERMAL_STATUS_SEVERE -> 60L
                                                        PowerManager.THERMAL_STATUS_CRITICAL -> 120L
                                                        PowerManager.THERMAL_STATUS_EMERGENCY,
                                                        PowerManager.THERMAL_STATUS_SHUTDOWN -> 250L
                                                        else -> 0L
                                                    }
                                                } else 0L
                                            },
                                            onStrategyChanged = { selection ->
                                                scope.launch {
                                                    strategyLabel = "${selection.strategy.description} · лучший: ${selection.bestStrategy.description}"
                                                    strategyGeneration = selection.generation
                                                    strategyCandidate = selection.candidate
                                                }
                                            }
                                        )
                                            require(history.isNotEmpty()) { "Обучение остановлено до первой эпохи; модель не сохранена." }
                                        } finally {
                                            android.os.Process.setThreadPriority(previousThreadPriority)
                                        }
                                        network
                                    }
                                    val file = withContext(Dispatchers.IO) {
                                        if (!directory.exists() && !directory.mkdirs()) kotlin.error("Не удалось создать папку моделей.")
                                        val target = File.createTempFile("cnn-model-", ".nccn", directory)
                                        model.save(target)
                                        val labelsTarget = File(target.absolutePath + ".labels")
                                        val labelsTemp = File.createTempFile("cnn-labels-", ".tmp", directory)
                                        try {
                                            labelsTemp.writeText(classes.joinToString("\n"))
                                            try {
                                                java.nio.file.Files.move(labelsTemp.toPath(), labelsTarget.toPath(),
                                                    java.nio.file.StandardCopyOption.ATOMIC_MOVE,
                                                    java.nio.file.StandardCopyOption.REPLACE_EXISTING)
                                            } catch (_: java.nio.file.AtomicMoveNotSupportedException) {
                                                java.nio.file.Files.move(labelsTemp.toPath(), labelsTarget.toPath(),
                                                    java.nio.file.StandardCopyOption.REPLACE_EXISTING)
                                            }
                                        } finally {
                                            if (labelsTemp.exists()) labelsTemp.delete()
                                        }
                                        target
                                    }
                                    activeModel = model
                                    activeLabels = classes
                                    refreshFiles()
                                    status = if (stopSignal.get()) "Обучение остановлено. Частичная модель сохранена: ${file.name}" else "Обучение завершено. Модель сохранена: ${file.name}"
                                } catch (e: CancellationException) {
                                    throw e
                                } catch (e: Exception) {
                                    error = e.message ?: "Ошибка обучения CNN."
                                    status = "Обучение не завершено."
                                } finally {
                                    training = false
                                }
                            }
                        },
                        enabled = !training && samples.isNotEmpty(),
                        modifier = Modifier.fillMaxWidth()
                    ) { Text(if (training) "Обучение…" else "Обучить CNN (до $totalEpochs эпох)") }
                    if (training) {
                        LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                        Text("Эпоха: $progress / $totalEpochs · Loss: ${"%.5f".format(loss)} · Обучение: ${"%.1f".format(accuracy)}% · Проверка (последний замер): ${"%.1f".format(validationAccuracy)}%")
                        Text("Метод: $strategyLabel · поколение $strategyGeneration · кандидат $strategyCandidate/5")
                        OutlinedButton(onClick = { stopSignal.set(true) }, modifier = Modifier.fillMaxWidth()) { Text("Остановить обучение") }
                    }
                    Text(status)
                    error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                    OutlinedButton(
                        onClick = { classifyPhoto.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                        enabled = activeModel != null && !training,
                        modifier = Modifier.fillMaxWidth()
                    ) { Text("Проверить новую фотографию") }
                    Text("Модель: ${if (activeModel == null) "не выбрана" else "загружена"}")
                    Text("Сохранённые модели", style = MaterialTheme.typography.titleMedium)
                }
                items(savedFiles, key = { it.name }) { file ->
                    Card {
                        Column(Modifier.fillMaxWidth().padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            Text(file.name)
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                Button(onClick = {
                                    scope.launch {
                                        try {
                                            val loaded = withContext(Dispatchers.IO) { ConvolutionalClassifier.load(file) }
                                            val namesFile = File(file.absolutePath + ".labels")
                                            val names = withContext(Dispatchers.IO) {
                                                if (namesFile.isFile && namesFile.length() <= 8_192L) {
                                                    namesFile.readLines().map { it.trim().take(40) }.filter { it.isNotBlank() }.take(128)
                                                } else emptyList()
                                            }
                                            activeModel = loaded
                                            activeLabels = if (names.size == loaded.config.classes) names
                                                else (0 until loaded.config.classes).map { "Класс ${it + 1}" }
                                            status = "Загружена модель ${file.name}."
                                            error = null
                                        } catch (e: Exception) {
                                            error = e.message ?: "Не удалось загрузить модель."
                                        }
                                    }
                                }) { Text("Загрузить") }
                                OutlinedButton(onClick = {
                                    scope.launch {
                                        try {
                                            withContext(Dispatchers.IO) {
                                                require(file.delete()) { "Не удалось удалить файл модели." }
                                                File(file.absolutePath + ".labels").delete()
                                            }
                                            refreshFiles()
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
                item {
                    Text("В наборе:")
                    samples.forEachIndexed { index, sample ->
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Text("${index + 1}. ${sample.label}", modifier = Modifier.weight(1f))
                            OutlinedButton(onClick = { samples = samples.filterIndexed { i, _ -> i != index } }) { Text("Убрать") }
                        }
                    }
                }
            }
        }
    }
}
