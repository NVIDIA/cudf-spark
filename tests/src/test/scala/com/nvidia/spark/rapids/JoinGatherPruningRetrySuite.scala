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

package com.nvidia.spark.rapids

import ai.rapids.cudf.{ColumnVector, OutOfBoundsPolicy, Table}
import com.nvidia.spark.rapids.Arm.withResource
import com.nvidia.spark.rapids.spill.SpillFramework

import org.apache.spark.sql.types.{DataType, IntegerType, StringType}
import org.apache.spark.sql.vectorized.ColumnarBatch

class JoinGatherPruningRetrySuite extends RmmSparkRetrySuiteBase {
  test("full batch pruning preserves selected columns across a forced spill") {
    for (columns <- Seq(None, Some(Seq(1)), Some(Seq(1, 0)))) {
      val output = withResource(ColumnVector.fromInts(10, 20, 30)) { keys =>
        withResource(ColumnVector.fromStrings("one", "two", "three")) { values =>
          withResource(new Table(keys, values)) { table =>
            withResource(table.contiguousSplit()) { packed =>
              withResource(GpuColumnVectorFromBuffer.from(
                  packed.head, Array[DataType](IntegerType, StringType))) { batch =>
                assert(GpuColumnVectorFromBuffer.isFromBuffer(batch))
                withResource(LazySpillableColumnarBatch(batch, "pruning spill input")) { data =>
                  withResource(new JoinGathererSameTable(data, columns)) { gatherer =>
                    gatherer.gatherNext(3)
                  }
                }
              }
            }
          }
        }
      }
      // All other references to the input have gone, allowing an actual device-to-host spill.
      withResource(SpillableColumnarBatch(output, SpillPriorities.ACTIVE_ON_DECK_PRIORITY)) { sb =>
        assert(SpillFramework.stores.deviceStore.spill(Long.MaxValue) > 0)
        withResource(sb.getColumnarBatch()) { restored =>
          val selected = columns.getOrElse(Seq(0, 1))
          assert(restored.numRows() == 3)
          assert(restored.numCols() == selected.size)
          selected.zipWithIndex.foreach { case (original, index) =>
            withResource(restored.column(index).asInstanceOf[GpuColumnVector].copyToHost()) { h =>
              if (original == 0) {
                assert((0 until 3).map(h.getInt) == Seq(10, 20, 30))
              } else {
                val strings = (0 until 3).map(i => h.getUTF8String(i).toString)
                assert(strings == Seq("one", "two", "three"))
              }
            }
          }
        }
      }
    }
  }

  test("both gatherers handle zero-row size estimates with and without pruning") {
    withResource(ColumnVector.fromStrings(Array.empty[String]: _*)) { values =>
      withResource(new Table(values, values)) { table =>
        withResource(GpuColumnVector.from(table, Array[DataType](StringType, StringType))) {
          batch =>
            for {
              sameTable <- Seq(false, true)
              columns <- Seq(None, Some(Seq(1)))
            } {
              val data = LazySpillableColumnarBatch(batch, "empty estimate input")
              val gatherer = if (sameTable) {
                new JoinGathererSameTable(data, columns)
              } else {
                new JoinGathererImpl(LazySpillableGatherMap.leftCross(0, 1), data,
                  OutOfBoundsPolicy.DONT_CHECK, columns)
              }
              withResource(gatherer) { g =>
                assert(g.realCheapPerRowSizeEstimate == 1.0)
                assert(g.numRowsLeft == 0)
                assert(JoinGatherer.getRowsInNextBatch(g, 1024) == 0)
              }
            }
        }
      }
    }
  }

  test("both gatherers keep size estimates cheap even when pruned input is spilled") {
    for {
      sameTable <- Seq(false, true)
      columns <- Seq(None, Some(Seq(1)), Some(Seq(0, 1)))
    } {
      val (gatherer, expected) = withResource(ColumnVector.fromStrings("x" * 4096, "y" * 4096)) {
        wide =>
          withResource(ColumnVector.fromStrings("a", "bb")) { narrow =>
            withResource(new Table(wide, narrow)) { table =>
              withResource(GpuColumnVector.from(table, Array[DataType](StringType, StringType))) {
                batch =>
                  val data = new LazySpillableColumnarBatchImpl(batch, "size estimate input") {
                    override def getBatch: ColumnarBatch =
                      throw new AssertionError("Cheap size estimation must not materialize input")
                  }
                  val g = if (sameTable) {
                    new JoinGathererSameTable(data, columns)
                  } else {
                    new JoinGathererImpl(LazySpillableGatherMap.leftCross(2, 1), data,
                      OutOfBoundsPolicy.DONT_CHECK, columns)
                  }
                  (g, data.deviceMemorySize.toDouble / 2)
              }
            }
          }
      }
      withResource(gatherer) { g =>
        assert(g.realCheapPerRowSizeEstimate == expected)
        g.checkpoint
        assert(SpillFramework.stores.deviceStore.spill(Long.MaxValue) > 0)
        assert(g.realCheapPerRowSizeEstimate == expected)
      }
    }
  }
}
