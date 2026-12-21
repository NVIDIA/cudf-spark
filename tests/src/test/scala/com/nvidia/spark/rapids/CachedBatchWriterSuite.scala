/*
 * Copyright (c) 2021-2026, NVIDIA CORPORATION.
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

package com.nvidia.spark.rapids

import scala.collection.JavaConverters._
import scala.collection.mutable.{ArrayBuffer, ListBuffer}
import scala.collection.mutable

import ai.rapids.cudf.{ColumnVector, CompressionType, DType, HostBufferConsumer, ParquetTableWriter, ParquetWriterOptions, Rmm, Scalar, Table}
import com.nvidia.spark.rapids.Arm.{closeOnExcept, withResource}
import com.nvidia.spark.rapids.CudfTestHelper.withRecordedHostAllocations
import com.nvidia.spark.rapids.RapidsHostColumnBuilderSuite.{limits, withLimits}
import com.nvidia.spark.rapids.RapidsPluginImplicits.AutoCloseableFromBatchColumns
import com.nvidia.spark.rapids.parquet.{ParquetCachedBatch, ParquetCachedBatchFiles, ParquetCachedBatchSerializer, ParquetOutputFileFormat, SizedParquetRecordWriter}
import org.apache.hadoop.mapreduce.TaskAttemptContext
import org.mockito.ArgumentMatchers.{any, isA}
import org.mockito.Mockito.{doAnswer, mock, mockStatic, spy, times, verify, when}
import org.mockito.invocation.InvocationOnMock

import org.apache.spark.SparkConf
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.SparkSession.setActiveSession
import org.apache.spark.sql.catalyst.InternalRow
import org.apache.spark.sql.catalyst.expressions.{Attribute, AttributeReference, GenericInternalRow}
import org.apache.spark.sql.columnar.CachedBatch
import org.apache.spark.sql.execution.WholeStageCodegenExec
import org.apache.spark.sql.execution.columnar.DefaultCachedBatchSerializer
import org.apache.spark.sql.internal.{SQLConf, StaticSQLConf}
import org.apache.spark.sql.rapids.{PCBSSchemaHelper, TestPrimitiveUDT}
import org.apache.spark.sql.rapids.execution.TrampolineUtil
import org.apache.spark.sql.rapids.metrics.source.MockTaskContext
import org.apache.spark.sql.types._
import org.apache.spark.sql.vectorized.ColumnarBatch
import org.apache.spark.storage.StorageLevel.MEMORY_ONLY
import org.apache.spark.unsafe.types.UTF8String


/**
 * Unit tests for cached batch writing
 */
class CachedBatchWriterSuite extends SparkQueryCompareTestSuite {
  private val rowGroupSizeBytes = new RapidsConf(Map.empty[String, String])
    .parquetCacheRowGroupSizeBytes

  class TestResources extends AutoCloseable {
    assert(Rmm.isInitialized, "Need to use this within Spark GPU session, or it may fail to " +
      "release column vector.")
    val byteCv1 = ColumnVector.fromBytes(1)

    override def close(): Unit = {
      byteCv1.close()
    }
  }

  test("convert columnar batch to cached batch on single col table with 0 rows in a batch") {
    withGpuSparkSession(_ =>
      withResource(new TestResources()) { resources =>
        val (_, spyGpuCol0) = getCudfAndGpuVectors(resources)
        val cb = new ColumnarBatch(Array(spyGpuCol0), 0)
        val ser = new ParquetCachedBatchSerializer
        val dummySchema = new StructType(
          Array(
            StructField("empty", ByteType, false),
            StructField("empty", ByteType, false),
            StructField("empty", ByteType, false)))
        val listOfPCB = ser.compressColumnarBatchWithParquet(
          cb, dummySchema, dummySchema,
          BYTES_ALLOWED_PER_BATCH, false, rowGroupSizeBytes)
        assert(listOfPCB.isEmpty)
      })
  }

  test("convert large columnar batch to cached batch on single col table") {
    withGpuSparkSession(_ =>
      withResource(new TestResources()) { resources =>
        val (spyCol0, spyGpuCol0) = getCudfAndGpuVectors(resources)
        val splitAt = 2086912
        testCompressColBatch(Array(spyCol0), Array(spyGpuCol0), splitAt)
        verify(spyCol0).split(splitAt)
      })
  }

  test("convert large columnar batch to cached batch on multi-col table") {
    withGpuSparkSession(_ =>
      withResource(new TestResources()) { resources =>
        val (spyCol0, spyGpuCol0) = getCudfAndGpuVectors(resources)
        val splitAt = Seq(695637, 1391274, 2086911, 2782548)
        testCompressColBatch(Array(spyCol0, spyCol0, spyCol0),
          Array(spyGpuCol0, spyGpuCol0, spyGpuCol0), splitAt: _*)
        verify(spyCol0, times(3)).split(splitAt: _*)
      })
  }

  test("convert large InternalRow iterator to cached batch single col") {
    withGpuSparkSession(_ =>
      withResource(new TestResources()) { resources =>
        val (_, spyGpuCol0) = getCudfAndGpuVectors(resources)
        val cb = new ColumnarBatch(Array(spyGpuCol0), ROWS)
        val mockByteType = mock(classOf[ByteType])
        when(mockByteType.defaultSize).thenReturn(1024)
        val schema = Seq(AttributeReference("field0", mockByteType, true)())
        testColumnarBatchToCachedBatchIterator(cb, schema)
      })
  }

  test("convert large InternalRow iterator to cached batch multi-col") {
    withGpuSparkSession(_ =>
      withResource(new TestResources()) { resources1 =>
        val (_, spyGpuCol0) = getCudfAndGpuVectors(resources1)
        withResource(new TestResources()) { resources2 =>
          val (_, spyGpuCol1) = getCudfAndGpuVectors(resources2)
          withResource(new TestResources()) { resources3 =>
            val (_, spyGpuCol2) = getCudfAndGpuVectors(resources3)
            val cb = new ColumnarBatch(Array(spyGpuCol0, spyGpuCol1, spyGpuCol2), ROWS)
            val mockByteType = mock(classOf[ByteType])
            when(mockByteType.defaultSize).thenReturn(1024)
            val schema = Seq(AttributeReference("field0", mockByteType, true)(),
              AttributeReference("field1", mockByteType, true)(),
              AttributeReference("field2", mockByteType, true)())

            testColumnarBatchToCachedBatchIterator(cb, schema)
          }
        }
      })
  }

  test("test useCompression conf is honored") {
    val ser = new ParquetCachedBatchSerializer()
    val schema = new StructType().add("value", "string")
    List(false, true).foreach { comp =>
      val opts = ser.getParquetWriterOptions(comp, schema, rowGroupSizeBytes)
      assert(opts.getRowGroupSizeRows == ParquetWriterOptions.builder().build()
        .getRowGroupSizeRows)
      assert(
        (if (comp) {
          CompressionType.SNAPPY
        } else {
          CompressionType.NONE
        }) == opts.getCompressionType)
    }
  }

  test("CPU writer returns a record before consuming the remaining input rows") {
    val settings = new SparkConf()
      .set(RapidsConf.PARQUET_CACHE_ROW_GROUP_SIZE_BYTES.key, "1k")
      .set("spark.sql.inMemoryColumnarStorage.compressed", "false")
    withCpuSparkSession(spark => {
      val attrs: Seq[Attribute] = Seq(
        AttributeReference("id", LongType, nullable = false)(),
        AttributeReference("value", StringType, nullable = false)())
      val cachedAttrs = PCBSSchemaHelper.getSupportedSchemaFromUnsupported(attrs)
      val rowCount = 200
      var consumedRows = 0
      val input = (0 until rowCount).iterator.map { id =>
        consumedRows += 1
        InternalRow(id.toLong, UTF8String.fromString(s"value-$id"))
      }
      val ser = new ParquetCachedBatchSerializer
      val conf = TrampolineUtil.getSparkConf(spark)
      val sharedConf = spark.sparkContext.broadcast(conf.getAllConfs)
      val producer = new ser.CachedBatchIteratorProducer[InternalRow](
        input, cachedAttrs, attrs, sharedConf)
      val cached = try {
        withResource(new producer.InternalRowToCachedBatchIterator) { records =>
          assert(consumedRows == 0)
          assert(records.hasNext)
          assert(consumedRows == 0)
          val first = records.next()
          // Size is checked after writing, without reading a row ahead of the record.
          assert(consumedRows == first.numRows)
          assert(consumedRows < rowCount)
          first :: records.toList
        }
      } finally {
        sharedConf.destroy()
      }
      assert(cached.length > 1)
      assert(consumedRows == rowCount)
      assert(cached.map(_.numRows).sum == rowCount)
      val decoded = ser.convertCachedBatchToInternalRow(
        spark.sparkContext.parallelize[CachedBatch](cached, numSlices = 1),
        attrs, attrs, conf).map(_.copy()).collect()
      assert(decoded.map(_.getLong(0)).toSeq == (0L until rowCount.toLong))
      decoded.zipWithIndex.foreach { case (row, id) =>
        assert(row.getUTF8String(1).toString == s"value-$id")
      }
    }, settings)
  }

  Seq("generic", "interval", "host-columnar").foreach { entry =>
    test(s"CPU $entry records budget actual large-string data") {
      withCpuSparkSession(spark => {
        val attrs: Seq[Attribute] = Seq(
          AttributeReference("value", StringType, nullable = false)()) ++
          (if (entry == "interval") Seq(
            AttributeReference("interval", CalendarIntervalType, nullable = false)())
          else Seq.empty)
        val cachedAttrs = PCBSSchemaHelper.getSupportedSchemaFromUnsupported(attrs)
        val values = (0 until 12).map { id =>
          UTF8String.fromString(id.toString + ("x" * (64 * 1024)))
        }
        val interval = new org.apache.spark.unsafe.types.CalendarInterval(1, 2, 3L)
        val rows = values.map { value =>
          if (entry == "interval") InternalRow(value, interval) else InternalRow(value)
        }
        val ser = new ParquetCachedBatchSerializer
        val conf = TrampolineUtil.getSparkConf(spark)
        val sharedConf = spark.sparkContext.broadcast(conf.getAllConfs)
        val cached = try {
          if (entry == "host-columnar") {
            val columns = org.apache.spark.sql.execution.vectorized.OnHeapColumnVector
              .allocateColumns(values.length, attrs.toStructType)
            withResource(new ColumnarBatch(columns.map(
                _.asInstanceOf[org.apache.spark.sql.vectorized.ColumnVector]), values.length)) {
              batch =>
                values.zipWithIndex.foreach { case (value, index) =>
                  columns(0).putByteArray(index, value.getBytes)
                }
                val producer = new ser.CachedBatchIteratorProducer[ColumnarBatch](
                  Iterator.single(batch), cachedAttrs, attrs, sharedConf)
                producer.hadoopConf.setBoolean("parquet.enable.dictionary", false)
                withResource(new producer.ColumnarBatchToCachedBatchIterator) { records =>
                  records.toList
                }
            }
          } else {
            val producer = new ser.CachedBatchIteratorProducer[InternalRow](
              rows.iterator, cachedAttrs, attrs, sharedConf)
            producer.hadoopConf.setBoolean("parquet.enable.dictionary", false)
            withResource(new producer.InternalRowToCachedBatchIterator)(_.toList)
          }
        } finally {
          sharedConf.destroy()
        }
        assert(cached.length > 1, "large strings must split despite their small defaultSize")
        assert(cached.forall(record => record.numRows > 0 && record.numRows <= 3))
        assert(cached.map(_.numRows).sum == values.length)
        val decoded = ser.convertCachedBatchToInternalRow(
          spark.sparkContext.parallelize[CachedBatch](cached, numSlices = 1),
          attrs, attrs, conf).map(_.copy()).collect()
        assert(decoded.map(_.getUTF8String(0)).toSeq == values)
        if (entry == "interval") {
          assert(decoded.forall(_.getInterval(1) == interval))
        }
      }, new SparkConf().set(RapidsConf.PARQUET_CACHE_ROW_GROUP_SIZE_BYTES.key, "128k"))
    }
  }

  Seq("generic", "unsafe", "host-columnar", "nested", "binary").foreach { entry =>
    Seq(false, true).foreach { dictionary =>
      test(s"CPU $entry records bound sudden width changes with dictionary=$dictionary") {
        withCpuSparkSession(spark => {
          val valueType = entry match {
            case "nested" => ArrayType(StringType)
            case "binary" => BinaryType
            case _ => StringType
          }
          val attrs: Seq[Attribute] = Seq(AttributeReference("value", valueType)())
          val cachedAttrs = PCBSSchemaHelper.getSupportedSchemaFromUnsupported(attrs)
          // Let the check interval reach its cap before the wide rows arrive. The input-byte
          // cap, rather than the initial interval ramp, must keep these records small.
          val rowCount = 2100
          def value(id: Int): String =
            if (id < 2000) "x" else s"$id-" + ("x" * (256 * 1024))
          val rows = (0 until rowCount).iterator.map { id =>
            val string = UTF8String.fromString(value(id))
            if (entry == "nested") {
              InternalRow(new org.apache.spark.sql.catalyst.util.GenericArrayData(Array(string)))
            } else if (entry == "binary") {
              InternalRow(string.getBytes)
            } else {
              InternalRow(string)
            }
          }
          val ser = new ParquetCachedBatchSerializer
          val conf = TrampolineUtil.getSparkConf(spark)
          val sharedConf = spark.sparkContext.broadcast(conf.getAllConfs)
          val records = try {
            if (entry == "host-columnar") {
              val columns = org.apache.spark.sql.execution.vectorized.OnHeapColumnVector
                .allocateColumns(rowCount, attrs.toStructType)
              val vectors = columns.map(_.asInstanceOf[
                org.apache.spark.sql.vectorized.ColumnVector])
              withResource(new ColumnarBatch(vectors, rowCount)) { batch =>
                (0 until rowCount).foreach { id =>
                  val bytes = value(id).getBytes(java.nio.charset.StandardCharsets.UTF_8)
                  columns(0).putByteArray(id, bytes)
                }
                val producer = new ser.CachedBatchIteratorProducer[ColumnarBatch](
                  Iterator.single(batch), cachedAttrs, attrs, sharedConf)
                producer.hadoopConf.setBoolean("parquet.enable.dictionary", dictionary)
                withResource(new producer.ColumnarBatchToCachedBatchIterator)(_.toList)
              }
            } else {
              val input = if (entry == "unsafe") {
                val projection = org.apache.spark.sql.catalyst.expressions.UnsafeProjection
                  .create(attrs.toStructType)
                rows.map(row => projection(row))
              } else rows
              val producer = new ser.CachedBatchIteratorProducer[InternalRow](
                input, cachedAttrs, attrs, sharedConf)
              producer.hadoopConf.setBoolean("parquet.enable.dictionary", dictionary)
              withResource(new producer.InternalRowToCachedBatchIterator)(_.toList)
            }
          } finally {
            sharedConf.destroy()
          }
          assert(records.size > 1)
          assert(records.forall(_.sizeInBytes < 8L * 1024 * 1024))
          val decoded = ser.convertCachedBatchToInternalRow(
            spark.sparkContext.parallelize[CachedBatch](records, 1), attrs, attrs, conf)
            .map(_.copy()).collect()
          assert(decoded.length == rowCount)
          decoded.zipWithIndex.foreach { case (row, id) =>
            val actual = entry match {
              case "nested" => row.getArray(0).getUTF8String(0)
              case "binary" => UTF8String.fromBytes(row.getBinary(0))
              case _ => row.getUTF8String(0)
            }
            assert(actual.toString == value(id))
          }
        })
      }
    }
  }

  Seq(1, 4, 8).foreach { columnCount =>
    test(s"CPU dictionary records leave room for $columnCount dictionaries at close") {
      withCpuSparkSession(spark => {
        val attrs: Seq[Attribute] = (0 until columnCount).map { i =>
          AttributeReference(s"value$i", LongType)()
        }
        val cachedAttrs = PCBSSchemaHelper.getSupportedSchemaFromUnsupported(attrs)
        val rowCount = 2000000
        // Adjacent duplicates make dictionary encoding worthwhile; distinct strings can fall
        // back to PLAIN on the first page and never exercise dictionary bytes added at close.
        val repetitions = 2
        val rows = (0 until rowCount).iterator.map { row =>
          InternalRow.fromSeq(attrs.indices.map(_ => (row / repetitions).toLong))
        }
        val ser = new ParquetCachedBatchSerializer
        val conf = TrampolineUtil.getSparkConf(spark)
        val sharedConf = spark.sparkContext.broadcast(conf.getAllConfs)
        val records = try {
          val producer = new ser.CachedBatchIteratorProducer[InternalRow](
            rows, cachedAttrs, attrs, sharedConf)
          withResource(new producer.InternalRowToCachedBatchIterator)(_.toList)
        } finally {
          sharedConf.destroy()
        }
        assert(records.length > 1)
        val dictionaryColumns = records.flatMap { record =>
          val source = ParquetCachedBatchFiles.fromBytes(
            record.asInstanceOf[ParquetCachedBatch].buffer)
          ParquetCachedBatchFiles.readFooter(source).getBlocks.asScala.flatMap { block =>
            block.getColumns.asScala.filter(_.hasDictionaryPage)
          }
        }
        assert(dictionaryColumns.nonEmpty, "regression must retain dictionary pages")
        assert(records.forall(_.sizeInBytes < 8L * 1024 * 1024),
          s"record sizes: ${records.map(_.sizeInBytes)}")
        val decoded = ser.convertCachedBatchToInternalRow(
          spark.sparkContext.parallelize[CachedBatch](records, 1), attrs, attrs, conf)
        val checked = decoded.mapPartitions { rows =>
          var index = 0L
          rows.foreach { row =>
            (0 until columnCount).foreach(col => assert(row.getLong(col) == index / repetitions))
            index += 1
          }
          Iterator.single(index)
        }.collect().sum
        assert(checked == rowCount)
      })
    }
  }

  test("CPU columnar writer handles zero columns and borrows CPU input vectors") {
    withCpuSparkSession { spark =>
      val ser = new ParquetCachedBatchSerializer
      val conf = TrampolineUtil.getSparkConf(spark)
      val shared = spark.sparkContext.broadcast(conf.getAllConfs)
      try {
        val empty = new ser.CachedBatchIteratorProducer[ColumnarBatch](
          Iterator.single(new ColumnarBatch(Array.empty, 7)), Seq.empty, Seq.empty, shared)
        withResource(new empty.ColumnarBatchToCachedBatchIterator) { records =>
          assert(records.map(_.numRows).toList == List(7))
        }
        val attrs: Seq[Attribute] = Seq(AttributeReference("value", LongType)())
        val column = spy(new org.apache.spark.sql.execution.vectorized.OnHeapColumnVector(
          4, LongType))
        withResource(column) { _ =>
          column.putLong(0, 42L)
          val input = Iterator.fill(3)(new ColumnarBatch(Array(column), 1))
          val producer = new ser.CachedBatchIteratorProducer[ColumnarBatch](
            input, PCBSSchemaHelper.getSupportedSchemaFromUnsupported(attrs), attrs, shared)
          withResource(new producer.ColumnarBatchToCachedBatchIterator) { records =>
            assert(records.map(_.numRows).sum == 3)
          }
          // The upstream producer owns this reusable CPU vector.
          verify(column, times(0)).close()
          assert(column.getLong(0) == 42L)
        }
        val rowProducer = new ser.CachedBatchIteratorProducer[InternalRow](
          Iterator.fill(7)(InternalRow.empty), Seq.empty, Seq.empty, shared)
        withResource(new rowProducer.InternalRowToCachedBatchIterator) { records =>
          assert(records.map(_.numRows).toList == List(7))
        }
      } finally shared.destroy()
    }
  }

  test("GPU writer closes earlier converted columns when a later conversion fails") {
    withGpuSparkSession { _ =>
      val first = ColumnVector.fromLongs(1L)
      val second = spy(ColumnVector.fromLongs(2L))
      val schema = new StructType().add("first", LongType).add("second", LongType)
      withResource(new ColumnarBatch(Array(GpuColumnVector.from(first, LongType),
          GpuColumnVector.from(second, LongType)), 1)) { batch =>
        doAnswer(_ => throw new IllegalStateException("conversion failed"))
          .when(second).getType
        val error = intercept[IllegalStateException] {
          new ParquetCachedBatchSerializer().compressColumnarBatchWithParquet(
            batch, schema, schema, 1024 * 1024, useCompression = false, rowGroupSizeBytes)
        }
        assert(error.getMessage == "conversion failed")
        assert(first.getRefCount == 1)
      }
    }
  }

  test("CPU writer releases a copied GPU input before requesting the next batch") {
    withGpuSparkSession { spark =>
      val ser = new ParquetCachedBatchSerializer
      val attrs: Seq[Attribute] = Seq(AttributeReference("value", LongType)())
      val shared = spark.sparkContext.broadcast(TrampolineUtil.getSparkConf(spark).getAllConfs)
      var previous: Option[RapidsHostColumnVector] = None
      var produced = 0
      val input = new Iterator[ColumnarBatch] {
        override def hasNext: Boolean = produced < 3
        override def next(): ColumnarBatch = {
          previous.foreach(host => verify(host, times(1)).close())
          produced += 1
          val gpu = spy(GpuColumnVector.from(ColumnVector.fromLongs(produced.toLong), LongType))
          val host = spy(gpu.copyToHost())
          previous = Some(host)
          doAnswer(_ => host).when(gpu).copyToHost()
          new ColumnarBatch(Array(gpu), 1)
        }
      }
      try {
        val producer = new ser.CachedBatchIteratorProducer[ColumnarBatch](
          input, PCBSSchemaHelper.getSupportedSchemaFromUnsupported(attrs), attrs, shared)
        withResource(new producer.ColumnarBatchToCachedBatchIterator) { records =>
          assert(records.map(_.numRows).sum == 3)
        }
        previous.foreach(host => verify(host, times(1)).close())
      } finally shared.destroy()
    }
  }

  test("default CPU record target leaves room below an 8 MiB array") {
    withCpuSparkSession(spark => {
      val attrs: Seq[Attribute] = Seq(
        AttributeReference("value", StringType, nullable = false)())
      val cachedAttrs = PCBSSchemaHelper.getSupportedSchemaFromUnsupported(attrs)
      val rowCount = 24000
      val input = (0 until rowCount).iterator.map { id =>
        InternalRow(UTF8String.fromString(id.toString + ("x" * 1024)))
      }
      val ser = new ParquetCachedBatchSerializer
      val conf = TrampolineUtil.getSparkConf(spark)
      val sharedConf = spark.sparkContext.broadcast(conf.getAllConfs)
      var sizeChecks = 0
      val format = new ParquetOutputFileFormat {
        override def getRecordWriter(output: org.apache.parquet.io.OutputFile,
            conf: org.apache.hadoop.conf.Configuration): SizedParquetRecordWriter = {
          val writer = super.getRecordWriter(output, conf)
          new SizedParquetRecordWriter {
            override def getDataSize: Long = {
              sizeChecks += 1
              writer.getDataSize
            }
            override def getWrittenValueBytes: Long = writer.getWrittenValueBytes
            override def write(key: Void, row: InternalRow): Unit = writer.write(key, row)
            override def close(context: TaskAttemptContext): Unit = writer.close(context)
          }
        }
      }
      val records = try {
        val producer = new ser.CachedBatchIteratorProducer[InternalRow](
          input, cachedAttrs, attrs, sharedConf)
        producer.hadoopConf.setBoolean("parquet.enable.dictionary", false)
        withResource(new producer.InternalRowToCachedBatchIterator) { records =>
          records.setParquetOutputFileFormat(format)
          records.toList
        }
      } finally {
        sharedConf.destroy()
      }
      assert(sizeChecks < rowCount / 10, s"too many column-size walks: $sizeChecks")
      assert(records.length > 2)
      assert(records.map(_.numRows).sum == rowCount)
      // This is a soft target: indivisible large rows and pages may still exceed it.
      assert(records.forall(_.sizeInBytes < 8L * 1024 * 1024))
      val decoded = ser.convertCachedBatchToInternalRow(
        spark.sparkContext.parallelize[CachedBatch](records, numSlices = 1),
        attrs, attrs, conf).map(_.copy()).collect()
      assert(decoded.length == rowCount)
      decoded.zipWithIndex.foreach { case (row, id) =>
        assert(row.getUTF8String(0).toString == id.toString + ("x" * 1024))
      }
    }, new SparkConf().set("spark.sql.inMemoryColumnarStorage.compressed", "false"))
  }

  test("PCBS columnar input avoids unsupported row-to-columnar transitions") {
    val ser = new ParquetCachedBatchSerializer
    val unsupportedInputTypes = Seq(new TestPrimitiveUDT, CalendarIntervalType,
      DataType.fromJson("\"timestamp_ntz\""))
    unsupportedInputTypes.foreach { unsupported =>
      val unsupportedTypes = Seq(unsupported, ArrayType(unsupported),
        StructType(Seq(StructField("value", unsupported))),
        MapType(StringType, unsupported), MapType(unsupported, IntegerType),
        ArrayType(StructType(Seq(StructField("value", MapType(StringType, unsupported))))))
      unsupportedTypes.foreach { dataType =>
        val schema = Seq(AttributeReference("value", dataType)())
        assert(!ser.supportsColumnarInput(schema),
          s"Unexpected columnar input support for $dataType")
      }
    }
    val ordinarySchema = Seq[DataType](BooleanType, ByteType, ShortType, IntegerType, LongType,
      FloatType, DoubleType, DateType, TimestampType, StringType, BinaryType,
      DecimalType(12, 2), DayTimeIntervalType(), YearMonthIntervalType(),
      ArrayType(StructType(Seq(StructField("value", IntegerType)))),
      MapType(StringType, ArrayType(LongType))).zipWithIndex.map { case (dataType, index) =>
      AttributeReference(s"value$index", dataType)()
    }
    assert(ser.supportsColumnarInput(ordinarySchema))
    assert(ser.supportsColumnarInput(Seq.empty))
  }

  test("PCBS NullType columnar input requires the SQL extension") {
    val ser = new ParquetCachedBatchSerializer
    val sqlExtension = classOf[SQLExecPlugin].getName
    val nullTypes = Seq(NullType, ArrayType(NullType), MapType(IntegerType, NullType),
      MapType(NullType, IntegerType), StructType(Seq(StructField("value", NullType))),
      ArrayType(StructType(Seq(StructField("value", MapType(StringType, NullType))))))
    Seq[(Option[String], Boolean)]((None, false), (Some(""), false),
      (Some("other.Extension"), false), (Some(sqlExtension), true),
      (Some(s"other.Extension, $sqlExtension"), true)).foreach { case (extensions, expected) =>
      val conf = new SQLConf
      extensions.foreach(conf.setConfString(StaticSQLConf.SPARK_SESSION_EXTENSIONS.key, _))
      SQLConf.withExistingConf(conf) {
        nullTypes.foreach { dataType =>
          val schema = Seq(AttributeReference("value", dataType)())
          assert(ser.supportsColumnarInput(schema) == expected,
            s"Unexpected columnar support for $dataType with extensions '$extensions'")
        }
        assert(ser.supportsColumnarInput(Seq(AttributeReference("value", IntegerType)())))
        assert(ser.supportsColumnarInput(Seq.empty))
      }
    }
  }

  test("PCBS schema conversion supports nested UDTs") {
    val udt = new TestPrimitiveUDT
    assert(PCBSSchemaHelper.getSupportedDataType(
      ArrayType(udt, containsNull = true)) ===
      ArrayType(IntegerType, containsNull = true))
    assert(PCBSSchemaHelper.getSupportedDataType(
      StructType(Seq(StructField("value", udt, nullable = true)))) ===
      StructType(Seq(StructField("_col0", IntegerType, nullable = true))))
    assert(PCBSSchemaHelper.getSupportedDataType(
      MapType(StringType, udt, valueContainsNull = true)) ===
      MapType(StringType, IntegerType, valueContainsNull = true))
  }

  test("cache empty columnar batch on GPU") {
    withGpuSparkSession(writeAndConsumeEmptyBatch)
  }

  test("PCBS round trip preserves nested and top-level NullType columns") {
    withGpuSparkSession { spark =>
      setActiveSession(spark)
      val ser = new ParquetCachedBatchSerializer
      val values = Array(1, 2, 3)
      val numRows = values.length
      val nestedType = StructType(Array(
        StructField("a", IntegerType, nullable = true),
        StructField("code", NullType, nullable = true)))
      val arrayType = ArrayType(NullType, containsNull = true)
      val mapType = MapType(IntegerType, NullType, valueContainsNull = true)
      // Doubly-nested array<struct<..null..>> exercises the .nested() NullType round-trip.
      val arrayOfStructType = ArrayType(nestedType, containsNull = true)
      val origAttrs: Seq[Attribute] = Seq(
        AttributeReference("properties", nestedType, nullable = true)(),
        AttributeReference("code", NullType, nullable = true)(),
        AttributeReference("arr", arrayType, nullable = true)(),
        AttributeReference("m", mapType, nullable = true)(),
        AttributeReference("arr_of_struct", arrayOfStructType, nullable = true)())
      // The serializer rewrites NullType to ByteType on disk; build that schema the way it does.
      val cachedSchema = PCBSSchemaHelper.getSupportedSchemaFromUnsupported(origAttrs).toStructType
      val origSchema = origAttrs.toStructType

      val listOfPCB = withResource(
        buildNullTypeBatch(values, nestedType, arrayType, mapType, arrayOfStructType)) {
        gpuCB => ser.compressColumnarBatchWithParquet(gpuCB, cachedSchema, origSchema,
          BYTES_ALLOWED_PER_BATCH, useCompression = false,
          rowGroupSizeBytes = rowGroupSizeBytes).toList
      }

      val conf = TrampolineUtil.getSparkConf(spark)
      val cachedRdd = spark.sparkContext.parallelize[CachedBatch](listOfPCB, numSlices = 1)
      val cbRdd = ser.convertCachedBatchToColumnarBatch(cachedRdd, origAttrs, origAttrs, conf)
      val context = new MockTaskContext(taskAttemptId = 1, partitionId = 0)
      TrampolineUtil.setTaskContext(context)
      try {
        val batches = cbRdd.compute(cbRdd.partitions.head, context)
        assert(batches.hasNext)
        val cb = batches.next()
        assert(cb.numRows() == numRows)
        val structCol = cb.column(0)
        val aChild = structCol.getChild(0)
        val codeChild = structCol.getChild(1)
        val topNull = cb.column(1)
        val arrCol = cb.column(2)
        val mapCol = cb.column(3)
        val arrStructCol = cb.column(4)
        for (i <- 0 until numRows) {
          assert(!structCol.isNullAt(i))
          assert(aChild.getInt(i) == values(i))
          assert(codeChild.isNullAt(i), s"nested struct NullType child must be null at row $i")
          assert(topNull.isNullAt(i), s"top-level NullType column must be null at row $i")
          val arr = arrCol.getArray(i)
          assert(arr.numElements() == 1)
          assert(arr.isNullAt(0), s"array NullType element must be null at row $i")
          val m = mapCol.getMap(i)
          assert(m.numElements() == 1)
          assert(m.keyArray().getInt(0) == values(i))
          assert(m.valueArray().isNullAt(0), s"map NullType value must be null at row $i")
          val arrStruct = arrStructCol.getArray(i)
          assert(arrStruct.numElements() == 1)
          val innerStruct = arrStruct.getStruct(0, 2)
          assert(innerStruct.getInt(0) == values(i), s"array<struct> int child at row $i")
          assert(innerStruct.isNullAt(1),
            s"array<struct> nested NullType child must be null at row $i")
        }
        assert(!batches.hasNext)
      } finally {
        TrampolineUtil.unsetTaskContext()
        context.markTaskComplete()
      }
    }
  }

  Seq("row", "columnar").foreach { entry =>
    test(s"$entry entry caches rows larger than the slice budget as one-row batches") {
      // Three 2 MiB values whose bytes depend on the row, so a reordered row is caught.
      val values = (0 until 3).map { row =>
        UTF8String.fromBytes(Array.tabulate(2 * 1024 * 1024)(j => ('a' + (row + j) % 26).toByte))
      }
      val attrs = Seq(AttributeReference("s", StringType, nullable = true)())
      withGpuSparkSession(spark => {
        val ser = new ParquetCachedBatchSerializer
        val cachedRdd = if (entry == "row") {
          val input = spark.sparkContext.parallelize(values.map(v => InternalRow(v)),
            numSlices = 1)
          ser.convertInternalRowToCachedBatch(input, attrs, MEMORY_ONLY,
            TrampolineUtil.getSparkConf(spark))
        } else {
          val batch = closeOnExcept(ColumnVector.fromUTF8Strings(values.map(_.getBytes): _*)) {
            cv => new ColumnarBatch(Array(GpuColumnVector.from(cv, StringType)), values.length)
          }
          cacheGpuBatch(spark, ser, batch, attrs)
        }
        val (cached, decoded) = buildAndReadBack(spark, ser, cachedRdd, attrs)
        assert(cached.map(_.numRows) == Seq.fill(values.length)(1))
        assert(decoded.map(_.length) == Seq.fill(values.length)(1))
        decoded.flatten.zip(values).zipWithIndex.foreach { case ((row, value), i) =>
          assert(!row.isNullAt(0), s"row $i is null")
          // A plain comparison would print megabytes of value on failure.
          val sameValue = row.getUTF8String(0) == value
          assert(sameValue, s"row $i differs")
        }
      }, oneMiBBatchConf)
    }
  }

  Seq(0, 5000).foreach { numRows =>
    test(s"row entry caches $numRows rows of a zero-column schema as row counts only") {
      withGpuSparkSession { spark =>
        val ser = new ParquetCachedBatchSerializer
        val input = spark.sparkContext.parallelize(Seq.fill(numRows)(InternalRow.empty),
          numSlices = 1)
        val cachedRdd = ser.convertInternalRowToCachedBatch(input, Seq.empty, MEMORY_ONLY,
          TrampolineUtil.getSparkConf(spark))
        val (cached, decoded) = buildAndReadBack(spark, ser, cachedRdd, Seq.empty)
        assert(cached.map(_.numRows).sum == numRows)
        assert(cached.forall(_.sizeInBytes == 0))
        assert(decoded.map(_.length).sum == numRows)
      }
    }
  }

  test("columnar entry caches every row when the slicing quotient is a multiple of 2^32") {
    val values = Seq(1L, -2L, 3L, Long.MaxValue, Long.MinValue)
    val attrs = Seq(AttributeReference("l", LongType, nullable = false)())
    // By the serializer's 0.5% metadata estimate this leaves a budget of 2^35 bytes, so an
    // 8-byte row gives a quotient of 2^32, which narrows to an Int step of 0.
    val conf = new SparkConf().set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "34532400370")
    withGpuSparkSession(spark => {
      val ser = new ParquetCachedBatchSerializer
      val batch = closeOnExcept(ColumnVector.fromLongs(values: _*)) { cv =>
        new ColumnarBatch(Array(GpuColumnVector.from(cv, LongType)), values.length)
      }
      closeOnExcept(batch) { _ =>
        // The row size the serializer estimates for a batch: device bytes over rows.
        val rowSize = batch.column(0).asInstanceOf[GpuColumnVector].getBase
          .getDeviceMemorySize / batch.numRows()
        val quotient = ser.getBytesAllowedPerBatch(TrampolineUtil.getSparkConf(spark)) / rowSize
        assert(quotient > 0)
        assert(quotient % (1L << 32) == 0)
      }
      val cachedRdd = cacheGpuBatch(spark, ser, batch, attrs)
      val (cached, decoded) = buildAndReadBack(spark, ser, cachedRdd, attrs)
      // The GPU budget stays below 2 GiB, so the rows stay one batch instead of a batch each.
      assert(cached.map(_.numRows) == Seq(values.length))
      assert(decoded.map(_.length) == cached.map(_.numRows))
      assert(decoded.flatten.map(_.getLong(0)) == values)
    }, conf)
  }

  test("row entry caches tiny rows correctly when batchSizeBytes is about 1e15") {
    val expected = Seq(1L -> "a", -3L -> "bb")
    val attrs = Seq(AttributeReference("l", LongType, nullable = true)(),
      AttributeReference("s", StringType, nullable = true)())
    val conf = new SparkConf().set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "1000000000000000")
    withGpuSparkSession(spark => {
      val ser = new ParquetCachedBatchSerializer
      val rows = expected.map { case (l, s) => InternalRow(l, UTF8String.fromString(s)) }
      val input = spark.sparkContext.parallelize(rows, numSlices = 1)
      val cachedRdd = ser.convertInternalRowToCachedBatch(input, attrs, MEMORY_ONLY,
        TrampolineUtil.getSparkConf(spark))
      // The builders' first buffers follow the 1 GiB cap, about 256 MiB for the LONG column,
      // not the setting, which would ask for Int.MaxValue rows.
      val (decoded, largest) = withRecordedHostAllocations { recorder =>
        val (_, decodedRows) = buildAndReadBack(spark, ser, cachedRdd, attrs)
        (decodedRows, recorder.largest)
      }
      assert(largest <= (1L << 30), s"a host allocation of $largest bytes")
      assert(decoded.flatten.map(r => (r.getLong(0), r.getUTF8String(1).toString)) == expected)
    }, conf)
  }

  test("row entry splits a partition into batches at a column's size limit") {
    // A 10-byte limit takes two of these 4-byte values per batch: a third would make 12.
    val values = Seq("aaaa", "bbbb", "cccc", "dddd", "eeee")
    val attrs = Seq(AttributeReference("s", StringType, nullable = true)())
    withGpuSparkSession(spark => {
      val ser = new ParquetCachedBatchSerializer
      val input = spark.sparkContext.parallelize(
        values.map(v => InternalRow(UTF8String.fromString(v))), numSlices = 1)
      val cachedRdd = ser.convertInternalRowToCachedBatch(input, attrs, MEMORY_ONLY,
        TrampolineUtil.getSparkConf(spark))
      // The limit reaches the builders because buildAndReadBack computes the partition here.
      val (cached, decoded) = withLimits(limits(stringBytes = 10)) {
        buildAndReadBack(spark, ser, cachedRdd, attrs)
      }
      assert(cached.map(_.numRows) == Seq(2, 2, 1))
      assert(decoded.flatten.map(_.getUTF8String(0).toString) == values)
    }, oneMiBBatchConf)
  }

  test("CPU record boundaries preserve rows backed by reused codegen buffers") {
    withCpuSparkSession(spark => {
      // Whole-stage codegen produces each row into one reused buffer when hasNext is called.
      // Generic rows can still refer to values in that buffer. Record boundaries must not
      // advance the input before writing the current row.
      val plan = spark.range(0, 20, 1, 1).selectExpr(
        "id",
        "lpad(cast(id as string), 128, '0') as s",
        "cast(lpad(cast(id as string), 128, '0') as binary) as b",
        "named_struct('s', lpad(cast(id as string), 128, '0')) as st",
        "array(cast(lpad(cast(id as string), 128, '0') as binary)) as a"
      ).queryExecution.executedPlan
      assert(plan.isInstanceOf[WholeStageCodegenExec], plan)
      val types = plan.output.map(_.dataType)
      val input = plan.execute().map[InternalRow](row =>
        new GenericInternalRow(row.toSeq(types).toArray))
      val conf = TrampolineUtil.getSparkConf(spark)
      val ser = new ParquetCachedBatchSerializer
      val cached = ser.convertInternalRowToCachedBatch(input, plan.output, MEMORY_ONLY, conf)
        .collect().toList
      assert(cached.length > 2, "the rows should span several batches")
      val decoded = ser.convertCachedBatchToInternalRow(
        spark.sparkContext.parallelize(cached, numSlices = 1), plan.output, plan.output, conf)
        .map(_.copy()).collect()
      val sources = plan.executeCollect()
      assert(decoded.length == sources.length)
      def values(row: InternalRow) = (row.getLong(0), row.getUTF8String(1),
        row.getBinary(2).toSeq, row.getStruct(3, 1).getUTF8String(0),
        row.getArray(4).getBinary(0).toSeq)
      decoded.zip(sources).foreach { case (row, source) =>
        assert(values(row) == values(source))
      }
    }, new SparkConf().set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "1k"))
  }

  private def writeAndConsumeEmptyBatch(spark: SparkSession): Unit = {
    setActiveSession(spark)
    val schema = Seq(AttributeReference("_col0", IntegerType, true)())
    val columnarBatch0 = FuzzerUtils.createColumnarBatch(schema.toStructType, 0)
    val columnarBatch = FuzzerUtils.createColumnarBatch(schema.toStructType, 10)
    // increase count to verify the result later
    columnarBatch.column(0).asInstanceOf[GpuColumnVector].getBase.incRefCount()
    columnarBatch0.column(0).asInstanceOf[GpuColumnVector].getBase.incRefCount()

    val rdd = spark.sparkContext.parallelize(Seq(columnarBatch, columnarBatch0))
    val storageLevel = MEMORY_ONLY
    val conf = TrampolineUtil.getSparkConf(spark)
    val context = new MockTaskContext(taskAttemptId = 1, partitionId = 0)

    // Default Serializer round trip
    val defaultSer = new DefaultCachedBatchSerializer
    val toClose = ListBuffer[ColumnarBatch]()
    val irRdd = rdd.flatMap { batch =>
      val hostBatch = if (batch.column(0).isInstanceOf[GpuColumnVector]) {
        withResource(batch) { batch =>
          new ColumnarBatch(batch.safeMap(_.copyToHost()).toArray, batch.numRows())
        }
      } else {
        batch
      }
      toClose += hostBatch
      hostBatch.rowIterator().asScala
    }

    val expectedCachedRdd = defaultSer
      .convertInternalRowToCachedBatch(irRdd, schema, storageLevel, conf)
    val expectedCbRdd = defaultSer
      .convertCachedBatchToColumnarBatch(expectedCachedRdd, schema, schema, conf)
    val defaultBatches = expectedCbRdd.compute(expectedCbRdd.partitions.head, context)

    // PCBS round trip
    val ser = new ParquetCachedBatchSerializer
    val cachedRdd = ser.convertColumnarBatchToCachedBatch(rdd, schema, storageLevel, conf)
    val cbRdd = ser.convertCachedBatchToColumnarBatch(cachedRdd, schema, schema, conf)
    TrampolineUtil.setTaskContext(context)
    try {
      val batches = cbRdd.compute(cbRdd.partitions.head, context)

      // Read the batches to consume the cache
      assert(batches.hasNext)
      assert(defaultBatches.hasNext)
      val cb = batches.next()
      val expectedCb = defaultBatches.next()
      val hostCol = cb.column(0)
      val hostColExpected = expectedCb.column(0)
      assert(cb.numRows() == 10)
      for (i <- 0 until 10) {
        assert(hostCol.isNullAt(i) == hostColExpected.isNullAt(i))
        if (!hostCol.isNullAt(i)) {
          assert(hostCol.getInt(i) == hostColExpected.getInt(i))
        }
      }
      assert(!batches.hasNext)
      assert(!defaultBatches.hasNext)
    } finally {
      toClose.foreach(cb => cb.close())
      TrampolineUtil.unsetTaskContext()
      context.markTaskComplete()
    }
  }

  val ROWS = 3 * 1024 * 1024

  private def getCudfAndGpuVectors(resources: TestResources): (ColumnVector, GpuColumnVector) = {
    val spyCol = spy(resources.byteCv1)
    when(spyCol.getRowCount).thenReturn(ROWS)
    val mockDtype = mock(classOf[DType])
    when(mockDtype.getSizeInBytes).thenReturn(1024)
    val spyGpuCol = spy(GpuColumnVector.from(spyCol, ByteType))
    when(spyCol.getDeviceMemorySize).thenReturn(1024L * ROWS)
    (spyCol, spyGpuCol)
  }

  val _2GB = 2L * 1024 * 1024 * 1024
  val APPROX_PAR_META_DATA = 10 * 1024 * 1024 // we are estimating 10MB
  val BYTES_ALLOWED_PER_BATCH = _2GB - APPROX_PAR_META_DATA

  private def whenSplitCalled(cb: ColumnarBatch, splitPoints: Int*): Unit = {
    scala.Range(0, cb.numCols()).indices.foreach { i =>
      val spyCol = cb.column(i).asInstanceOf[GpuColumnVector].getBase
      doAnswer { _ =>
        // A cuDF table checks that the native columns match its row count.
        withResource(Scalar.fromByte(0.toByte)) { value =>
          withResource(ColumnVector.fromScalar(value, cb.numRows())) { column =>
            column.split(splitPoints: _*)
          }
        }
      }.when(spyCol).split(splitPoints: _*)
    }
  }

  def checkSize(table: Table): Unit = {
    val tableSize = table.getColumn(0).getType.getSizeInBytes * table.getRowCount
    if (tableSize > Int.MaxValue) {
      fail(s"Parquet file went over the allowed limit of $BYTES_ALLOWED_PER_BATCH")
    }
  }

  private def testCompressColBatch(
     cudfCols: Array[ColumnVector],
     gpuCols: Array[org.apache.spark.sql.vectorized.ColumnVector], splitAt: Int*): Unit = {
    val writerFactory = classOf[Table].getMethod(
      "writeParquetChunked", classOf[ParquetWriterOptions], classOf[HostBufferConsumer])

    val theTableMock = mockStatic(classOf[Table], (invocation: InvocationOnMock) => {
      if (invocation.getMethod == writerFactory) {
        val writer = mock(classOf[ParquetTableWriter])
        doAnswer(inv => checkSize(inv.getArgument(0, classOf[Table])))
          .when(writer).write(isA(classOf[Table]))
        writer
      } else {
        invocation.callRealMethod()
      }
    })
    val cb = new ColumnarBatch(gpuCols, ROWS)
    try {
      whenSplitCalled(cb, splitAt: _*)
      val ser = new ParquetCachedBatchSerializer
      val dummySchema = new StructType(
        gpuCols.map( _ => StructField("empty", ByteType, false)))
      ser.compressColumnarBatchWithParquet(cb, dummySchema, dummySchema,
        BYTES_ALLOWED_PER_BATCH, false, rowGroupSizeBytes)
    } finally {
      theTableMock.close()
      gpuCols(0).close()
    }
  }

  private def testColumnarBatchToCachedBatchIterator(
      cb: ColumnarBatch,
      schema: Seq[AttributeReference]): Unit = {

    val cbIter = new Iterator[ColumnarBatch] {
      val queue = new mutable.Queue[ColumnarBatch]
      queue += cb

      override def hasNext: Boolean = queue.nonEmpty

      override def next(): ColumnarBatch = {
        queue.dequeue()
      }
    }
    val ser = new ParquetCachedBatchSerializer

    val producer = new ser.CachedBatchIteratorProducer[ColumnarBatch](cbIter, schema, schema,
      withCpuSparkSession(spark => spark.sparkContext.broadcast(new SQLConf().getAllConfs)))
    // Invocation history would retain an output buffer for every small record in this mock.
    val mockParquetOutputFileFormat = mock(classOf[ParquetOutputFileFormat],
      org.mockito.Mockito.withSettings().stubOnly())
    var totalSize = 0L
    val mockRecordWriter = new SizedParquetRecordWriter {
      val estimatedSize = schema.indices.length * 1024
      var thisBatchSize = 0L

      override def getDataSize: Long = thisBatchSize
      override def getWrittenValueBytes: Long = thisBatchSize

      override def write(k: Void, v: InternalRow): Unit = {
        thisBatchSize += estimatedSize
        if (thisBatchSize > BYTES_ALLOWED_PER_BATCH) {
          fail(s"Parquet file went over the allowed limit of $BYTES_ALLOWED_PER_BATCH")
        }
      }

      override def close(taskAttemptContext: TaskAttemptContext): Unit = {
        totalSize += thisBatchSize
        thisBatchSize = 0
      }
    }
    when(mockParquetOutputFileFormat.getRecordWriter(any(), any())).thenReturn(mockRecordWriter)
    withResource(producer.getColumnarBatchToCachedBatchIterator
        .asInstanceOf[producer.ColumnarBatchToCachedBatchIterator]) {
      cachedBatchIter =>
        cachedBatchIter.setParquetOutputFileFormat(mockParquetOutputFileFormat)
        val totalRows = cachedBatchIter.foldLeft(0)(_ + _.numRows)
        assert(totalRows == ROWS)
    }
    assert(totalSize == ROWS * schema.indices.length * 1024L)
  }

  private def buildNullTypeBatch(values: Array[Int], nestedType: StructType,
      arrayType: ArrayType, mapType: MapType, arrayOfStructType: ArrayType): ColumnarBatch = {
    val numRows = values.length
    val cols = new ArrayBuffer[GpuColumnVector]()
    closeOnExcept(cols) { buf =>
      // The code child is an all-null INT8 column (cudf models NullType as INT8).
      buf += withResource(ColumnVector.fromInts(values: _*)) { aChild =>
        withResource(GpuColumnVector.columnVectorFromNull(numRows, NullType)) { codeChild =>
          GpuColumnVector.from(
            ColumnVector.makeStruct(numRows.toLong, aChild, codeChild), nestedType)
        }
      }
      buf += GpuColumnVector.fromNull(numRows, NullType)
      // array<null>: makeList makes one entry per input column, so each row is a 1-element [null].
      buf += withResource(GpuColumnVector.columnVectorFromNull(numRows, NullType)) { elem =>
        GpuColumnVector.from(ColumnVector.makeList(elem), arrayType)
      }
      // map<int,null> is list<struct<key,value>> in cudf: one entry/row, int key -> null value.
      buf += withResource(ColumnVector.fromInts(values: _*)) { keyChild =>
        withResource(GpuColumnVector.columnVectorFromNull(numRows, NullType)) { valChild =>
          withResource(ColumnVector.makeStruct(numRows.toLong, keyChild, valChild)) { entry =>
            GpuColumnVector.from(ColumnVector.makeList(entry), mapType)
          }
        }
      }
      // One struct entry per row; its code child is all-null INT8 (NullType two levels deep).
      buf += withResource(ColumnVector.fromInts(values: _*)) { aChild =>
        withResource(GpuColumnVector.columnVectorFromNull(numRows, NullType)) { codeChild =>
          withResource(ColumnVector.makeStruct(numRows.toLong, aChild, codeChild)) { structElem =>
            GpuColumnVector.from(ColumnVector.makeList(structElem), arrayOfStructType)
          }
        }
      }
      new ColumnarBatch(buf.toArray, numRows)
    }
  }

  private def oneMiBBatchConf: SparkConf =
    new SparkConf().set(RapidsConf.GPU_BATCH_SIZE_BYTES.key, "1m")

  /** The columnar entry over one GPU batch, which the serializer closes as it consumes it. */
  private def cacheGpuBatch(
      spark: SparkSession,
      ser: ParquetCachedBatchSerializer,
      batch: ColumnarBatch,
      attrs: Seq[Attribute]): RDD[CachedBatch] = {
    closeOnExcept(batch) { _ =>
      ser.convertColumnarBatchToCachedBatch(
        spark.sparkContext.parallelize(Seq(batch), numSlices = 1), attrs, MEMORY_ONLY,
        TrampolineUtil.getSparkConf(spark))
    }
  }

  /**
   * Computes the only partition of a cached RDD on this thread, as a task would, then decodes
   * those cached batches on the GPU. Returns the cached batches and each decoded batch's rows.
   */
  private def buildAndReadBack(
      spark: SparkSession,
      ser: ParquetCachedBatchSerializer,
      cachedRdd: RDD[CachedBatch],
      attrs: Seq[Attribute]): (Seq[CachedBatch], Seq[Seq[InternalRow]]) = {
    val context = new MockTaskContext(taskAttemptId = 1, partitionId = 0)
    TrampolineUtil.setTaskContext(context)
    try {
      val cached = cachedRdd.compute(cachedRdd.partitions.head, context).toList
      val decodedRdd = ser.convertCachedBatchToColumnarBatch(
        spark.sparkContext.parallelize(cached, numSlices = 1), attrs, attrs,
        TrampolineUtil.getSparkConf(spark))
      // Rows are copied out because the iterator closes each batch when it moves past it.
      val decoded = decodedRdd.compute(decodedRdd.partitions.head, context).map { cb =>
        cb.rowIterator().asScala.map(_.copy()).toList
      }.toList
      (cached, decoded)
    } finally {
      TrampolineUtil.unsetTaskContext()
      context.markTaskComplete()
    }
  }
}
