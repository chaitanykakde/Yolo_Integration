package com.example.yolotest

import android.graphics.Bitmap
import org.tensorflow.lite.DataType
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min

class ImagePreprocessor(
    private val inputSize: Int = 640
) {
    private val intValues = IntArray(inputSize * inputSize)

    fun prepareInput(
        bitmap: Bitmap,
        dataType: DataType,
        inputScale: Float,
        inputZeroPoint: Int
    ): ByteBuffer {
        val resized = Bitmap.createScaledBitmap(bitmap, inputSize, inputSize, true)
        resized.getPixels(intValues, 0, inputSize, 0, 0, inputSize, inputSize)

        val bytesPerChannel = if (dataType == DataType.UINT8 || dataType == DataType.INT8) 1 else 4
        val buffer = ByteBuffer.allocateDirect(1 * inputSize * inputSize * 3 * bytesPerChannel)
        buffer.order(ByteOrder.nativeOrder())

        for (pixel in intValues) {
            val r = (pixel shr 16) and 0xFF
            val g = (pixel shr 8) and 0xFF
            val b = pixel and 0xFF

            if (bytesPerChannel == 1) {
                buffer.put(toQuantizedByte(r, dataType, inputScale, inputZeroPoint))
                buffer.put(toQuantizedByte(g, dataType, inputScale, inputZeroPoint))
                buffer.put(toQuantizedByte(b, dataType, inputScale, inputZeroPoint))
            } else {
                // FLOAT32 path: exact [0,1] normalization in RGB NHWC order.
                buffer.putFloat(r / 255f)
                buffer.putFloat(g / 255f)
                buffer.putFloat(b / 255f)
            }
        }

        buffer.rewind()
        return buffer
    }

    private fun toQuantizedByte(
        channelValue: Int,
        dataType: DataType,
        scale: Float,
        zeroPoint: Int
    ): Byte {
        return if (dataType == DataType.INT8) {
            // INT8 path: per request use (pixel - 128) / 128 before quantization.
            val normalized = (channelValue - 128f) / 128f
            val quantized = if (scale > 0f) (normalized / scale + zeroPoint).toInt() else (channelValue - 128)
            min(max(quantized, -128), 127).toByte()
        } else {
            // UINT8 fallback.
            val quantized = if (scale > 0f) ((channelValue / 255f) / scale + zeroPoint).toInt() else channelValue
            min(max(quantized, 0), 255).toByte()
        }
    }
}
