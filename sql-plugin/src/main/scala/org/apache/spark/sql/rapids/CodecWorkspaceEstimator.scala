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

package org.apache.spark.sql.rapids

import java.io.InputStream

import org.apache.spark.SparkConf
import org.apache.spark.internal.config
import org.apache.spark.io.{CompressionCodec, ZStdCompressionCodec}

/** Codec-specific inspection without memory accounting or cached estimates.
 * On success the caller must use and close the returned input, which may replay inspected bytes.
 * On failure the implementation closes the input, including any wrapper it created.
 */
private[spark] trait CodecWorkspaceEstimator {
  def estimate(in: InputStream): CodecWorkspaceEstimate
}

private[spark] case class CodecWorkspaceEstimate(bytes: Long, input: InputStream)

private[spark] object CodecWorkspaceEstimator {
  def create(
      conf: SparkConf,
      accountingEnabled: Boolean,
      numReaderThreads: Int): CodecWorkspaceEstimator = {
    if (accountingEnabled && numReaderThreads > 1 && conf.get(config.SHUFFLE_COMPRESS)) {
      CompressionCodec.createCodec(conf) match {
        case _: ZStdCompressionCodec => new ZstdWorkspaceEstimator
        case _ => NoopCodecWorkspaceEstimator
      }
    } else {
      NoopCodecWorkspaceEstimator
    }
  }
}

/** Unsupported codecs retain their existing accounting, without changing compression. */
private[spark] object NoopCodecWorkspaceEstimator extends CodecWorkspaceEstimator {
  override def estimate(in: InputStream): CodecWorkspaceEstimate = CodecWorkspaceEstimate(0L, in)
}
