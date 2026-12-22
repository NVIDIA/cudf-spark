/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION.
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

import scala.collection.mutable.ArrayBuffer

import org.apache.spark.sql.internal.SQLConf

object UnshimmedTrampolineUtil {
  def sparkClassLoader: ClassLoader = {
    org.apache.spark.util.Utils.getContextOrSparkClassLoader
  }

  def classIsLoadable(className: String): Boolean =
    org.apache.spark.util.Utils.classIsLoadable(className)

  def getPrefixedSqlConfs(conf: SQLConf, prefixes: String*): Seq[(String, String)] = {
    val settings = conf.settings
    settings.synchronized {
      val matched = ArrayBuffer.empty[(String, String)]
      val iter = settings.entrySet().iterator()
      while (iter.hasNext) {
        val entry = iter.next()
        val key = entry.getKey
        if (prefixes.exists(key.startsWith)) {
          matched += ((key, entry.getValue))
        }
      }
      matched.toSeq
    }
  }
}
