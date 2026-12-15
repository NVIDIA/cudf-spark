/*
 * Copyright (c) 2026, NVIDIA CORPORATION.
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

/*** spark-rapids-shim-json-lines
{"spark":["500"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package com.nvidia.spark.rapids.shims

import com.nvidia.spark.rapids.{GpuProjectExec, GpuScan, NoRuleDataFromReplacementRule, RapidsConf,
  ScanMeta, SparkQueryCompareTestSuite}
import org.mockito.Mockito.{doReturn, spy}
import org.scalatestplus.mockito.MockitoSugar

import org.apache.spark.sql.catalyst.expressions.{AttributeReference, BloomFilterMightContain,
  EqualTo, Literal}
import org.apache.spark.sql.catalyst.optimizer.PerPartitionSizing
import org.apache.spark.sql.connector.catalog.Table
import org.apache.spark.sql.connector.read.{Batch, InputPartition, PartitionReaderFactory, Scan}
import org.apache.spark.sql.execution.{LocalTableScanExec, ProjectExec}
import org.apache.spark.sql.execution.datasources.v2.{BatchScanExec, PerPartitionBloomFilter}
import org.apache.spark.sql.types.{BinaryType, BooleanType, IntegerType, StringType, StructType}

class BatchScanExecMetaSuite extends SparkQueryCompareTestSuite with MockitoSugar {
  private object EmptyBatch extends Batch {
    override def planInputPartitions(): Array[InputPartition] = Array.empty
    override def createReaderFactory(): PartitionReaderFactory = null
  }

  private val gpuScan = new GpuScan {
    override def readSchema(): StructType = new StructType()
    override def toBatch: Batch = EmptyBatch
    override def withInputFile(): GpuScan = this
    override def description(): String = "batch-scan-meta-test-scan"
  }

  private val id = AttributeReference("id", IntegerType)()
  private val data = AttributeReference("data", StringType)()

  private def newMeta(exec: BatchScanExec): BatchScanExecMeta = {
    val conf = new RapidsConf(Map.empty[String, String])
    val scanMeta = new ScanMeta[Scan](
        exec.scan,
        conf,
        None,
        new NoRuleDataFromReplacementRule) {
      override def convertToGpu(): GpuScan = gpuScan
      override def supportsRuntimeFilters: Boolean = true
    }
    val meta = spy(new BatchScanExecMeta(
      exec,
      conf,
      None,
      new NoRuleDataFromReplacementRule))
    doReturn(Seq(scanMeta)).when(meta).childScans
    meta
  }

  test("ordinary Spark 5 batch scan converts to a GPU leaf") {
    val cpuScan = BatchScanExec(
      output = Seq(id, data),
      scan = mock[Scan],
      runtimeFilters = Nil,
      table = mock[Table])
    val meta = newMeta(cpuScan)

    meta.tagForGpu()

    assert(meta.canThisBeReplaced)
    assert(meta.convertToGpu().children.isEmpty)
  }

  test("Spark 5 storage filter state falls back to CPU") {
    val checkedColumn = AttributeReference("filter_checked", BooleanType, nullable = false)()
    val cpuScan = BatchScanExec(
      output = Seq(id, data, checkedColumn),
      scan = mock[Scan],
      runtimeFilters = Nil,
      table = mock[Table],
      storageFilters = Seq(EqualTo(id, Literal(1))),
      appendsCheckedColumn = true)
    val meta = newMeta(cpuScan)

    meta.tagForGpu()

    assert(!meta.canThisBeReplaced)
    val converted = meta.convertToCpu().asInstanceOf[BatchScanExec]
    assert(converted.storageFilters == cpuScan.storageFilters)
    assert(converted.appendsCheckedColumn)
  }

  test("Spark 5 storage filter without a checked column falls back to CPU") {
    val cpuScan = BatchScanExec(
      output = Seq(id, data),
      scan = mock[Scan],
      runtimeFilters = Nil,
      table = mock[Table],
      storageFilters = Seq(EqualTo(id, Literal(1))))
    val meta = newMeta(cpuScan)

    meta.tagForGpu()

    assert(!meta.canThisBeReplaced)
    val converted = meta.convertToCpu().asInstanceOf[BatchScanExec]
    assert(converted.storageFilters == cpuScan.storageFilters)
    assert(!converted.appendsCheckedColumn)
  }

  test("Spark 5 per-partition bloom filter state and child fall back to CPU") {
    val bloom = AttributeReference("bloom", BinaryType, nullable = false)()
    val aggregate = LocalTableScanExec(Seq(bloom), Nil, None)
    val perPartitionBloomFilter = PerPartitionBloomFilter(
      BloomFilterMightContain(bloom, Literal(1L)),
      PerPartitionSizing(numItems = 100L, numBits = Some(1000L), fpp = None,
        minPartitionKeys = 1L))
    // Spark requires the per-partition filter and its aggregate child to be defined together.
    val cpuScan = BatchScanExec(
      output = Seq(id, data),
      scan = mock[Scan],
      runtimeFilters = Nil,
      table = mock[Table],
      perPartitionBloomFilter = Some(perPartitionBloomFilter),
      bloomFilterAggregate = Some(aggregate))
    val meta = newMeta(cpuScan)

    meta.tagForGpu()

    assert(!meta.canThisBeReplaced)
    val converted = meta.convertToCpu().asInstanceOf[BatchScanExec]
    assert(converted.bloomFilterAggregate.exists(_.eq(aggregate)))
    assert(converted.children == Seq(aggregate))
  }

  test("Spark 5 per-partition bloom filter converts a GPU-compatible child") {
    val bloom = AttributeReference("bloom", BinaryType, nullable = false)()
    val aggregate = ProjectExec(Seq(bloom), LocalTableScanExec(Seq(bloom), Nil, None))
    val perPartitionBloomFilter = PerPartitionBloomFilter(
      BloomFilterMightContain(bloom, Literal(1L)),
      PerPartitionSizing(numItems = 100L, numBits = Some(1000L), fpp = None,
        minPartitionKeys = 1L))
    val cpuScan = BatchScanExec(
      output = Seq(id, data),
      scan = mock[Scan],
      runtimeFilters = Nil,
      table = mock[Table],
      perPartitionBloomFilter = Some(perPartitionBloomFilter),
      bloomFilterAggregate = Some(aggregate))
    val meta = newMeta(cpuScan)

    meta.tagForGpu()
    meta.tagForExplain()

    assert(!meta.canThisBeReplaced)
    assert(meta.childPlans.head.canThisBeReplaced)
    val converted = meta.convertToCpu().asInstanceOf[BatchScanExec]
    val convertedAggregate = converted.bloomFilterAggregate.get
    assert(convertedAggregate.isInstanceOf[GpuProjectExec])
    assert(!convertedAggregate.eq(aggregate))
    assert(converted.children == Seq(convertedAggregate))
  }
}
