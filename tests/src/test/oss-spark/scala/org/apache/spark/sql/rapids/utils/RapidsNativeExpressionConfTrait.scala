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

package org.apache.spark.sql.rapids.utils

import com.nvidia.spark.rapids.RapidsConf
import org.scalatest.{BeforeAndAfterAll, Suite}

import org.apache.spark.sql.internal.SQLConf

trait RapidsNativeExpressionConfTrait extends BeforeAndAfterAll { this: Suite =>
  private var prevNativeEnabled: Option[String] = None

  override def beforeAll(): Unit = {
    super.beforeAll()
    val conf = SQLConf.get
    val key = RapidsConf.ENABLE_NATIVE_EXPRESSIONS.key
    prevNativeEnabled = if (conf.contains(key)) Some(conf.getConfString(key)) else None
    conf.setConfString(key, "true")
  }

  override def afterAll(): Unit = try {
    val conf = SQLConf.get
    val key = RapidsConf.ENABLE_NATIVE_EXPRESSIONS.key
    prevNativeEnabled.fold(conf.unsetConf(key))(conf.setConfString(key, _))
  } finally {
    super.afterAll()
  }
}
