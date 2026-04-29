package com.example.yolotest

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min

class YOLODetector(
    private val context: Context,
    private val preprocessor: ImagePreprocessor = ImagePreprocessor(),
    private val labels: List<String> = CocoLabels.labels
) : Closeable {
    companion object {
        private const val TAG = "YOLODetector"
    }

    enum class ModelType(val displayName: String, val assetPath: String) {
        FP32("FP32", "models/yolov8n_fp32.tflite"),
        FP16("FP16", "models/yolov8n_fp16.tflite"),
        INT8("INT8", "models/yolov8n_int8.tflite");
    }

    data class InferenceResult(
        val detections: List<DetectionResult>,
        val inferenceTimeMs: Double
    )

    private var interpreter: Interpreter? = null
    private var currentModelType: ModelType? = null
    private val confidenceThreshold = 0.05f
    private val iouThreshold = 0.45f
    private val inputSize = 640f

    fun loadModel(modelType: ModelType) {
        if (currentModelType == modelType && interpreter != null) return
        interpreter?.close()
        val options = Interpreter.Options().apply { setNumThreads(4) }
        val modelBuffer = loadModelFile(modelType.assetPath)
        interpreter = Interpreter(modelBuffer, options)
        currentModelType = modelType
    }

    fun detect(bitmap: Bitmap, modelType: ModelType): InferenceResult {
        loadModel(modelType)
        val tflite = interpreter ?: error("Interpreter initialization failed.")
        val inputTensor = tflite.getInputTensor(0)
        val inputShape = inputTensor.shape()
        if (!inputShape.contentEquals(intArrayOf(1, 640, 640, 3))) {
            Log.w(TAG, "Unexpected input shape: ${inputShape.joinToString()}. Expected 1,640,640,3")
        }
        Log.d(TAG, "Input tensor dtype=${inputTensor.dataType()} shape=${inputShape.joinToString()}")
        val inputScale = inputTensor.quantizationParams().scale
        val inputZeroPoint = inputTensor.quantizationParams().zeroPoint
        val inputBuffer = preprocessor.prepareInput(bitmap, inputTensor.dataType(), inputScale, inputZeroPoint)

        val outputTensor = tflite.getOutputTensor(0)
        val outputShape = outputTensor.shape()
        val outputDataType = outputTensor.dataType()
        val outputScale = outputTensor.quantizationParams().scale
        val outputZeroPoint = outputTensor.quantizationParams().zeroPoint

        val outputBuffer = ByteBuffer.allocateDirect(outputTensor.numBytes()).order(ByteOrder.nativeOrder())
        val startNs = System.nanoTime()
        tflite.run(inputBuffer, outputBuffer)
        val inferenceMs = (System.nanoTime() - startNs) / 1_000_000.0
        outputBuffer.rewind()

        val rawOutput = decodeOutput(outputBuffer, outputDataType, outputScale, outputZeroPoint)
        val detections = parseDetections(rawOutput, outputShape, bitmap.width, bitmap.height)

        return InferenceResult(
            detections = nonMaxSuppression(detections, iouThreshold),
            inferenceTimeMs = inferenceMs
        )
    }

    private fun decodeOutput(buffer: ByteBuffer, dataType: DataType, scale: Float, zeroPoint: Int): FloatArray {
        return when (dataType) {
            DataType.FLOAT32 -> {
                val floats = FloatArray(buffer.remaining() / 4)
                buffer.asFloatBuffer().get(floats)
                floats
            }
            DataType.INT8, DataType.UINT8 -> {
                val bytes = ByteArray(buffer.remaining())
                buffer.get(bytes)
                FloatArray(bytes.size) { idx ->
                    val value = if (dataType == DataType.UINT8) bytes[idx].toInt() and 0xFF else bytes[idx].toInt()
                    if (scale > 0f) (value - zeroPoint) * scale else value.toFloat()
                }
            }
            else -> error("Unsupported output tensor type: $dataType")
        }
    }

    private fun parseDetections(
        output: FloatArray,
        shape: IntArray,
        originalWidth: Int,
        originalHeight: Int
    ): List<DetectionResult> {
        val detections = mutableListOf<DetectionResult>()
        if (shape.size != 3 || shape[0] != 1) {
            error("Unexpected output shape: ${shape.joinToString()}. Expected [1,84,8400].")
        }

        val detectionsCount: Int
        val featureCount: Int
        val valueAt: (Int, Int) -> Float
        if (shape[1] == 84 && shape[2] == 8400) {
            detectionsCount = 8400
            featureCount = 84
            valueAt = { feature, det -> output[feature * detectionsCount + det] }
        } else if (shape[1] == 8400 && shape[2] == 84) {
            detectionsCount = 8400
            featureCount = 84
            valueAt = { feature, det -> output[det * featureCount + feature] }
        } else {
            error("Unexpected output shape: ${shape.joinToString()}. Expected [1,84,8400].")
        }

        val hasObjectness = featureCount >= 85
        val classStart = if (hasObjectness) 5 else 4
        val classCount = min(80, featureCount - classStart)
        if (classCount < 80) {
            Log.w(TAG, "Output has $featureCount features; class slots available=$classCount (expected 80).")
        }
        val coordsLikelyNormalized = detectNormalizedCoordinatesFixed(valueAt, detectionsCount)
        var maxConfidenceFound = 0f
        var maxObjectness = 0f
        var maxClassScore = 0f
        val topCandidates = mutableListOf<DetectionResult>()

        // Iterate over 8400 detections (not 84 features)
        for (i in 0 until detectionsCount) {
            val x = valueAt(0, i)
            val y = valueAt(1, i)
            val w = valueAt(2, i)
            val h = valueAt(3, i)
            val objectness = if (hasObjectness) valueAt(4, i) else 1f
            if (objectness > maxObjectness) maxObjectness = objectness

            var bestClass = -1
            var bestScore = 0f
            for (c in 0 until classCount) {
                val score = valueAt(c + classStart, i)
                if (score > bestScore) {
                    bestScore = score
                    bestClass = c
                }
            }
            if (bestScore > maxClassScore) maxClassScore = bestScore

            val finalConfidence = objectness * bestScore
            if (finalConfidence > maxConfidenceFound) maxConfidenceFound = finalConfidence
            if (finalConfidence < confidenceThreshold || bestClass !in labels.indices) {
                if (i < 10) {
                    Log.d(
                        TAG,
                        "raw[$i] x=$x y=$y w=$w h=$h obj=$objectness bestClass=$bestClass classScore=$bestScore conf=$finalConfidence"
                    )
                }
                continue
            }

            val (left, top, right, bottom) = if (coordsLikelyNormalized) {
                val cx = x * originalWidth
                val cy = y * originalHeight
                val bw = w * originalWidth
                val bh = h * originalHeight
                Quad(
                    (cx - bw / 2f).coerceIn(0f, originalWidth.toFloat()),
                    (cy - bh / 2f).coerceIn(0f, originalHeight.toFloat()),
                    (cx + bw / 2f).coerceIn(0f, originalWidth.toFloat()),
                    (cy + bh / 2f).coerceIn(0f, originalHeight.toFloat())
                )
            } else {
                val scaleX = originalWidth / inputSize
                val scaleY = originalHeight / inputSize
                Quad(
                    ((x - w / 2f) * scaleX).coerceIn(0f, originalWidth.toFloat()),
                    ((y - h / 2f) * scaleY).coerceIn(0f, originalHeight.toFloat()),
                    ((x + w / 2f) * scaleX).coerceIn(0f, originalWidth.toFloat()),
                    ((y + h / 2f) * scaleY).coerceIn(0f, originalHeight.toFloat())
                )
            }

            val det = DetectionResult(left, top, right, bottom, finalConfidence, bestClass, labels[bestClass])
            detections += det
            topCandidates += det
            if (i < 10) {
                Log.d(
                    TAG,
                    "raw[$i] x=$x y=$y w=$w h=$h obj=$objectness bestClass=$bestClass classScore=$bestScore conf=$finalConfidence"
                )
            }
        }

        val beforeNms = detections.size
        Log.d(
            TAG,
            "parse: outputShape=${shape.joinToString()} detections=$detectionsCount features=$featureCount beforeNms=$beforeNms maxObj=$maxObjectness maxCls=$maxClassScore maxConf=$maxConfidenceFound"
        )
        topCandidates.sortedByDescending { it.confidence }.take(3).forEachIndexed { idx, det ->
            Log.d(TAG, "top${idx + 1}: ${det.label} conf=${det.confidence}")
        }
        if (beforeNms == 0) {
            val firstScores = mutableListOf<String>()
            val classPeek = min(classCount, 6)
            for (c in 0 until classPeek) {
                val raw = valueAt(c + classStart, 0)
                firstScores += "%.4f".format(raw)
            }
            Log.d(TAG, "no detections: maxConfidence=$maxConfidenceFound sampleClassScores=${firstScores.joinToString()}")
        }
        return detections
    }

    private data class Quad(val left: Float, val top: Float, val right: Float, val bottom: Float)

    private fun detectNormalizedCoordinatesFixed(valueAt: (Int, Int) -> Float, detectionsCount: Int): Boolean {
        val sample = min(detectionsCount, 50)
        var maxCoord = 0f
        for (i in 0 until sample) {
            maxCoord = max(maxCoord, valueAt(0, i))
            maxCoord = max(maxCoord, valueAt(1, i))
            maxCoord = max(maxCoord, valueAt(2, i))
            maxCoord = max(maxCoord, valueAt(3, i))
        }
        return maxCoord <= 2.5f
    }

    private fun index(shape: IntArray, channel: Int, candidate: Int): Int {
        return if (shape[1] > shape[2]) {
            channel * shape[2] + candidate
        } else {
            candidate * shape[2] + channel
        }
    }

    private fun nonMaxSuppression(
        detections: List<DetectionResult>,
        iouThreshold: Float
    ): List<DetectionResult> {
        val sorted = detections.sortedByDescending { it.confidence }.toMutableList()
        val selected = mutableListOf<DetectionResult>()

        while (sorted.isNotEmpty()) {
            val best = sorted.removeAt(0)
            selected.add(best)
            val iterator = sorted.iterator()
            while (iterator.hasNext()) {
                val candidate = iterator.next()
                if (candidate.classId == best.classId && iou(best, candidate) > iouThreshold) {
                    iterator.remove()
                }
            }
        }
        Log.d(TAG, "nms: before=${detections.size} after=${selected.size}")
        return selected
    }

    private fun iou(a: DetectionResult, b: DetectionResult): Float {
        val left = max(a.left, b.left)
        val top = max(a.top, b.top)
        val right = min(a.right, b.right)
        val bottom = min(a.bottom, b.bottom)
        val intersection = max(0f, right - left) * max(0f, bottom - top)
        if (intersection <= 0f) return 0f
        val areaA = (a.right - a.left) * (a.bottom - a.top)
        val areaB = (b.right - b.left) * (b.bottom - b.top)
        return intersection / (areaA + areaB - intersection)
    }

    private fun loadModelFile(assetPath: String): ByteBuffer {
        return try {
            context.assets.openFd(assetPath).use { afd ->
                afd.createInputStream().channel.map(
                    java.nio.channels.FileChannel.MapMode.READ_ONLY,
                    afd.startOffset,
                    afd.declaredLength
                )
            }
        } catch (e: Exception) {
            if (assetPath.endsWith("yolov8n_fp32.tflite")) {
                context.assets.openFd("yolov8n.tflite").use { afd ->
                    afd.createInputStream().channel.map(
                        java.nio.channels.FileChannel.MapMode.READ_ONLY,
                        afd.startOffset,
                        afd.declaredLength
                    )
                }
            } else {
                throw IllegalStateException("Could not load model at assets/$assetPath", e)
            }
        }
    }

    override fun close() {
        interpreter?.close()
        interpreter = null
    }
}
