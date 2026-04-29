package com.example.yolotest

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.Spinner
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.enableEdgeToEdge
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {
    private lateinit var modelSpinner: Spinner
    private lateinit var selectImageButton: Button
    private lateinit var runBenchmarkButton: Button
    private lateinit var runsEditText: EditText
    private lateinit var originalImageView: ImageView
    private lateinit var resultImageView: ImageView
    private lateinit var statusText: TextView
    private lateinit var benchmarkText: TextView

    private lateinit var yoloDetector: YOLODetector
    private lateinit var executor: ExecutorService
    private val selectedImageUris = mutableListOf<Uri>()

    private val pickImageLauncher = registerForActivityResult(ActivityResultContracts.GetMultipleContents()) { uris ->
        if (uris.isEmpty()) {
            statusText.text = "No images selected."
            return@registerForActivityResult
        }
        selectedImageUris.clear()
        selectedImageUris.addAll(uris)
        loadPreviewImage(uris.first())
        benchmarkText.text = "Selected ${uris.size} images.\nTap Run Detection + Benchmark."
        statusText.text = "Loaded ${uris.size} images."
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContentView(R.layout.activity_main)
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.main)) { v, insets ->
            val systemBars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            v.setPadding(systemBars.left, systemBars.top, systemBars.right, systemBars.bottom)
            insets
        }

        bindViews()
        setupModelSpinner()

        yoloDetector = YOLODetector(this)
        executor = Executors.newSingleThreadExecutor()

        selectImageButton.setOnClickListener { pickImageLauncher.launch("image/*") }
        runBenchmarkButton.setOnClickListener { runDetectionAndBenchmark() }
    }

    private fun bindViews() {
        modelSpinner = findViewById(R.id.modelSpinner)
        selectImageButton = findViewById(R.id.selectImageButton)
        runBenchmarkButton = findViewById(R.id.runBenchmarkButton)
        runsEditText = findViewById(R.id.runsEditText)
        originalImageView = findViewById(R.id.originalImageView)
        resultImageView = findViewById(R.id.resultImageView)
        statusText = findViewById(R.id.statusText)
        benchmarkText = findViewById(R.id.benchmarkText)
    }

    private fun setupModelSpinner() {
        val modelNames = YOLODetector.ModelType.entries.map { it.displayName }
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, modelNames)
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        modelSpinner.adapter = adapter
    }

    private fun loadPreviewImage(uri: Uri) {
        try {
            decodeBitmap(uri)?.let { bitmap ->
                originalImageView.setImageBitmap(bitmap)
                resultImageView.setImageBitmap(null)
            } ?: run {
                statusText.text = "Unable to decode preview image."
            }
        } catch (e: Exception) {
            statusText.text = "Preview load failed: ${e.message}"
        }
    }

    private fun decodeBitmap(uri: Uri): Bitmap? {
        return contentResolver.openInputStream(uri)?.use { input ->
            BitmapFactory.decodeStream(input)
        }
    }

    private fun runDetectionAndBenchmark() {
        if (selectedImageUris.isEmpty()) {
            statusText.text = "Select images first."
            return
        }
        val runCount = runsEditText.text.toString().toIntOrNull()?.coerceIn(1, 50) ?: 1
        val modelType = YOLODetector.ModelType.entries[modelSpinner.selectedItemPosition]
        statusText.text = "Running ${modelType.displayName}: ${selectedImageUris.size} images x $runCount runs..."
        benchmarkText.text = "Workflow\n- Model: ${modelType.displayName}\n- Images: ${selectedImageUris.size}\n- Runs per image: $runCount\n\nRunning..."

        executor.execute {
            val report = StringBuilder()
            report.append("Model Type | Image | Avg Time (ms) | Detections\n")
            report.append("-------------------------------------------------\n")
            var totalImagesProcessed = 0
            var globalTotalMs = 0.0
            var globalRuns = 0

            try {
                selectedImageUris.forEachIndexed { index, uri ->
                    val bitmap = decodeBitmap(uri)
                    if (bitmap == null) {
                        report.append("${modelType.displayName} | image_${index + 1} | decode failed | 0\n")
                        return@forEachIndexed
                    }
                    var totalMs = 0.0
                    var finalResult: YOLODetector.InferenceResult? = null
                    repeat(runCount) {
                        val result = yoloDetector.detect(bitmap, modelType)
                        totalMs += result.inferenceTimeMs
                        finalResult = result
                    }
                    val avgMs = totalMs / runCount
                    globalTotalMs += totalMs
                    globalRuns += runCount
                    totalImagesProcessed += 1

                    val detections = finalResult?.detections.orEmpty()
                    val drawn = DetectionDrawer.draw(bitmap, detections)
                    runOnUiThread {
                        originalImageView.setImageBitmap(bitmap)
                        resultImageView.setImageBitmap(drawn)
                        statusText.text = "Processed ${index + 1}/${selectedImageUris.size} images"
                    }

                    report.append(
                        "${modelType.displayName} | image_${index + 1} | ${"%.2f".format(avgMs)} | ${detections.size}\n"
                    )
                    if (detections.isEmpty()) {
                        report.append("  Result: No objects detected\n")
                    } else {
                        report.append("  Result: Detected objects\n")
                        detections
                            .sortedByDescending { it.confidence }
                            .take(8)
                            .forEach { det ->
                                report.append(
                                    "  - ${det.label}: ${(det.confidence * 100).toInt()}% " +
                                        "[${det.left.toInt()}, ${det.top.toInt()}, ${det.right.toInt()}, ${det.bottom.toInt()}]\n"
                                )
                            }
                    }
                }

                val globalAvg = if (globalRuns > 0) globalTotalMs / globalRuns else 0.0
                report.append("\nSummary\n")
                report.append("- Images processed: $totalImagesProcessed/${selectedImageUris.size}\n")
                report.append("- Total runs: $globalRuns\n")
                report.append("- Global average: ${"%.2f".format(globalAvg)} ms\n")

                runOnUiThread {
                    benchmarkText.text = report.toString()
                    statusText.text = "Done: ${selectedImageUris.size} images benchmarked."
                }
            } catch (e: Exception) {
                runOnUiThread {
                    statusText.text = "Inference failed: ${e.message}"
                    benchmarkText.text = report.append("\nError: ${e.message}").toString()
                }
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        if (::executor.isInitialized) {
            executor.shutdown()
        }
        if (::yoloDetector.isInitialized) {
            yoloDetector.close()
        }
    }
}