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
{"spark":["350"],"carryForward":"sameMinor"}
{"spark":["400"],"carryForward":"all"}
spark-rapids-shim-json-lines ***/
package org.apache.iceberg.spark.source

import java.io.File
import java.nio.file.Files

import org.apache.commons.io.FileUtils
import org.scalatest.{BeforeAndAfterAll, Suite}

import org.apache.spark.SparkConf
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.rapids.execution.TrampolineUtil

/**
 * A local session with a hadoop Iceberg catalog `local` and two tables partitioned by `p`:
 * `local.db.t`, and `local.db.mor` with merge-on-read deletes. Files weigh their size in
 * Iceberg's groups (open-file-cost 1), not its 4 MiB per-file default.
 */
trait IcebergSplitTables extends BeforeAndAfterAll { self: Suite =>

  protected var spark: SparkSession = _
  protected val dir: File = Files.createTempDirectory(getClass.getSimpleName).toFile

  /** The suite's own session settings. */
  protected def sessionConf(conf: SparkConf): SparkConf = conf

  /** The `pad` column the tables are filled with. */
  protected def padColumn: String

  /** Runs the table setup; a GPU suite runs it on the CPU. */
  protected def setUp(body: => Unit): Unit = body

  protected def withSqlConf[T](pairs: (String, String)*)(body: => T): T = {
    val old = pairs.map { case (k, _) => k -> spark.conf.getOption(k) }
    pairs.foreach { case (k, v) => spark.conf.set(k, v) }
    try body finally old.foreach {
      case (k, Some(v)) => spark.conf.set(k, v)
      case (k, None) => spark.conf.unset(k)
    }
  }

  override def beforeAll(): Unit = {
    super.beforeAll()
    TrampolineUtil.cleanupAnyExistingSession()
    spark = SparkSession.builder().config(sessionConf(new SparkConf()
      .setMaster("local[2]")
      .setAppName(getClass.getSimpleName)
      .set("spark.ui.enabled", "false")
      .set("spark.sql.adaptive.enabled", "false")
      .set("spark.sql.catalog.local", "org.apache.iceberg.spark.SparkCatalog")
      .set("spark.sql.catalog.local.type", "hadoop")
      .set("spark.sql.catalog.local.warehouse", new File(dir, "wh").toURI.toString)
      .set("spark.sql.extensions",
        "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions")))
      .getOrCreate()
    setUp {
      spark.sql("CREATE NAMESPACE IF NOT EXISTS local.db")
      Seq("t" -> "", "mor" -> ", 'format-version'='2', 'write.delete.mode'='merge-on-read'")
        .foreach { case (name, props) =>
          spark.sql(s"CREATE TABLE local.db.$name (id bigint, p int, pad string) USING iceberg " +
            s"PARTITIONED BY (p) TBLPROPERTIES ('read.split.open-file-cost'='1'$props)")
          (0 until 3).foreach { _ =>
            spark.range(0, 30000).selectExpr("id", "cast(id % 4 as int) as p", s"$padColumn as pad")
              .repartition(4).writeTo(s"local.db.$name").append()
          }
        }
      spark.sql("DELETE FROM local.db.mor WHERE id % 7 = 0")
    }
  }

  override def afterAll(): Unit = {
    try {
      if (spark != null) {
        spark.stop()
        spark = null
      }
      TrampolineUtil.cleanupAnyExistingSession()
      FileUtils.deleteDirectory(dir)
    } finally {
      super.afterAll()
    }
  }
}
