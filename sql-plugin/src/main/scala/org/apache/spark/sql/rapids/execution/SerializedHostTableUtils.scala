/*
 * Copyright (c) 2023-2026, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.apache.spark.sql.rapids.execution

import java.io.{ByteArrayOutputStream, DataInputStream, InputStream}

import ai.rapids.cudf.{HostMemoryBuffer, JCudfSerialization}
import com.nvidia.spark.rapids.Arm.closeOnExcept
import com.nvidia.spark.rapids.RapidsHostColumnVector
import com.nvidia.spark.rapids.RapidsPluginImplicits._
import org.apache.commons.io.input.TeeInputStream

import org.apache.spark.sql.types.DataType

object SerializedHostTableUtils {
  /**
   * Read in a cuDF serialized table into host memory from an input stream.
   */
  def readTableHeaderAndBuffer(
      in: InputStream): (JCudfSerialization.SerializedTableHeader, HostMemoryBuffer) = {
    val din = new DataInputStream(in)
    val header = readTableHeader(din)
    (header, readTableData(din, header, HostMemoryBuffer.allocate(header.getDataLen)))
  }

  /**
   * Read a cuDF serialized table header from an input stream, with the bytes it was read from.
   * `DataInputStream` reads no further than it needs, so `in` is left at the table's data.
   */
  def readTableHeaderAndBytes(
      in: InputStream): (JCudfSerialization.SerializedTableHeader, Array[Byte]) = {
    val recorded = new ByteArrayOutputStream()
    val header = readTableHeader(new DataInputStream(new TeeInputStream(in, recorded)))
    val bytes = recorded.toByteArray
    if (bytes.length != header.getSerializedHeaderSizeInBytes) {
      throw new IllegalStateException(s"Read ${bytes.length} bytes for a serialized table " +
        s"header of ${header.getSerializedHeaderSizeInBytes} bytes")
    }
    (header, bytes)
  }

  /**
   * Read the data of a cuDF serialized table, whose `header` was just read from `in`, into
   * `buffer`. Closes `buffer` if the read fails.
   */
  def readTableData(
      in: InputStream,
      header: JCudfSerialization.SerializedTableHeader,
      buffer: HostMemoryBuffer): HostMemoryBuffer = {
    closeOnExcept(buffer) { _ =>
      JCudfSerialization.readTableIntoBuffer(in, header, buffer)
      if (!header.wasDataRead()) {
        throw new IllegalStateException("Could not read serialized table data")
      }
      buffer
    }
  }

  private def readTableHeader(din: DataInputStream): JCudfSerialization.SerializedTableHeader = {
    val header = new JCudfSerialization.SerializedTableHeader(din)
    if (!header.wasInitialized()) {
      throw new IllegalStateException("Could not read serialized table header")
    }
    header
  }

  /**
   * Deserialize a cuDF serialized table to host build column vectors
   */
  def buildHostColumns(
      header: JCudfSerialization.SerializedTableHeader,
      buffer: HostMemoryBuffer,
      dataTypes: Array[DataType]): Array[RapidsHostColumnVector] = {
    assert(dataTypes.length == header.getNumColumns)
    closeOnExcept(JCudfSerialization.unpackHostColumnVectors(header, buffer)) { hostColumns =>
      assert(hostColumns.length == dataTypes.length)
      dataTypes.zip(hostColumns).safeMap { case (dataType, hostColumn) =>
        new RapidsHostColumnVector(dataType, hostColumn)
      }
    }
  }
}
