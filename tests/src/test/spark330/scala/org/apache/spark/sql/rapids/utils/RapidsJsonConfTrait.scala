/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION.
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
{"spark":["330"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/
package org.apache.spark.sql.rapids.utils

import org.scalatest.{BeforeAndAfterAll, Suite}

import org.apache.spark.sql.internal.SQLConf

trait RapidsJsonConfTrait extends BeforeAndAfterAll { this: Suite =>
  private val nativeKey = "spark.cudf.sql.expression.native.enabled"
  private var previousNative: Option[String] = None

  override def beforeAll(): Unit = {
    super.beforeAll()
    previousNative = SQLConf.get.getAllConfs.get(nativeKey)
    SQLConf.get.setConfString(nativeKey, "true")
    SQLConf.get.setConfString("spark.rapids.sql.expression.GetJsonObject", true.toString)
    SQLConf.get.setConfString("spark.rapids.sql.expression.JsonToStructs", true.toString)
    SQLConf.get.setConfString("spark.rapids.sql.expression.StructsToJson", true.toString)
  }

  override def afterAll(): Unit = {
    SQLConf.get.unsetConf("spark.rapids.sql.expression.GetJsonObject")
    SQLConf.get.unsetConf("spark.rapids.sql.expression.JsonToStructs")
    SQLConf.get.unsetConf("spark.rapids.sql.expression.StructsToJson")
    previousNative match {
      case Some(value) => SQLConf.get.setConfString(nativeKey, value)
      case None => SQLConf.get.unsetConf(nativeKey)
    }
    super.afterAll()
  }
}
