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
package org.apache.spark.sql.rapids

import scala.io.Source

import com.nvidia.spark.rapids.{ConfEntry, ConfEntryWithDefault, OptionalConfEntry, ShimLoader}
import com.nvidia.spark.rapids.internal.config.CudfConfKeys

import org.apache.spark.internal.config.ConfigEntry

object RapidsPrivateUtil {

  private lazy val extraConfigs = 
    getPrivateConfigs("spark-rapids-extra-configs-classes", isStartup = false)
  private lazy val extraStartupConfigs = 
    getPrivateConfigs("spark-rapids-extra-startup-configs-classes", isStartup = true)

  val commonConfigKeys = List("filecache.enabled")

  def getPrivateConfigs(): Seq[ConfEntry[_]] = {
    extraConfigs ++ extraStartupConfigs
  }

  private def getPrivateConfigs(resourceName: String, isStartup: Boolean): Seq[ConfEntry[_]] = {
    // Will register configs, call this at most once for each resource.
    // The private module is packaged in the parallel worlds, which this root class's own loader
    // cannot see, so read the resource and load the class through the shim class loader.
    val loader = ShimLoader.getShimClassLoader()
    val reader = Source.fromResource(resourceName, loader).bufferedReader()
    val className = try {
      reader.readLine().trim
    } finally {
      reader.close()
    }
    loader.loadClass(className)
      .getDeclaredConstructor()
      .newInstance()
      .asInstanceOf[Iterable[ConfigEntry[_]]]
      .map(c => convert(c, isStartup)).toSeq
  }

  private def isCommonlyUsed(confName: String): Boolean = {
    commonConfigKeys.exists(key => confName.contains(key))
  }

  /** Convert Spark ConfigEntry to Spark RAPIDS ConfEntry */
  private def convert(e: ConfigEntry[_], isStartup: Boolean): ConfEntry[_] = {
    val isCommonly = isCommonlyUsed(e.key)
    // Private entries are supplied by extension modules which can still publish legacy names and
    // references. Exclude fully-qualified class names such as com.nvidia.spark.rapids.*.
    val doc = e.doc.replaceAll("(?<!\\.)spark\\.rapids\\.", CudfConfKeys.CANONICAL_PREFIX)
    e.defaultValue match {
      case None => createEntry[String](e.key, doc, _.toString, isStartup, isCommonly)
      case Some(value: Boolean) =>
        createEntryWithDefault[Boolean](e.key, doc, _.toBoolean, value, isStartup, isCommonly)
      case Some(value: Integer) =>
        createEntryWithDefault[Integer](e.key, doc, _.toInt, value, isStartup, isCommonly)
      case Some(value: Long) =>
        createEntryWithDefault[Long](e.key, doc, _.toLong, value, isStartup, isCommonly)
      case Some(value: Double) =>
        createEntryWithDefault[Double](e.key, doc, _.toDouble, value, isStartup, isCommonly)
      case Some(value: String) =>
        createEntryWithDefault[String](e.key, doc, _.toString, value, isStartup, isCommonly)
      case Some(other) => throw new IllegalStateException(
        s"Unsupported private config defaultValue type: $other")
    }
  }

  private def createEntryWithDefault[T](
      key: String,
      doc: String,
      converter: String => T,
      value: T,
      isStartup: Boolean,
      isCommonly: Boolean) = {
    new ConfEntryWithDefault[T](key, converter, doc, isInternal = false,
      isStartupOnly = isStartup, isCommonlyUsed = isCommonly, defaultValue = value)
  }

  private def createEntry[T](
      key: String,
      doc: String,
      converter: String => T,
      isStartup: Boolean,
      isCommonly: Boolean) = {
    new OptionalConfEntry[T](key, converter, doc, isInternal = false, isStartupOnly = isStartup,
      isCommonlyUsed = isCommonly)
  }
}
