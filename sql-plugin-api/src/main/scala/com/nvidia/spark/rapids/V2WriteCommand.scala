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

trait HasCustomTaggingData {
  private var customData: Option[Object] = None

  def setCustomTaggingData(data: Object): Unit = {
    assert(customData.isEmpty, "custom tagging data already exists")
    customData = Some(data)
  }

  def getCustomTaggingData: Option[Object] = customData
}

sealed trait V2WriteCommand {
  def execName: String
}

object V2WriteCommand {
  // These CPU commands are shared by writer implementations such as noop and Iceberg. Other
  // Iceberg write commands have provider-specific CPU plan classes and do not need recognition.
  case object Append extends V2WriteCommand {
    override val execName: String = "AppendDataExec"
  }

  case object OverwriteByExpression extends V2WriteCommand {
    override val execName: String = "OverwriteByExpressionExec"
  }

  val all: Seq[V2WriteCommand] = Seq(Append, OverwriteByExpression)
}
