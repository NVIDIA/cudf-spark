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

/** Task-thread ownership of codec workspace before the fetcher returns its stream. */
private[spark] trait CodecReservation {
  def limiter: BytesInFlightLimiter

  /** Admit the next stream, retaining its charge until transferred or cancelled. */
  def reserve(): Boolean

  /** Optional preparation after decryption and before construction of the decompressor. */
  def prepareInput: Option[InputStream => InputStream]

  /** Transfer the pending charge to the returned stream, which releases it when closed. */
  def takeReservation(): Long

  /** Release any pending charge when fetching the stream fails. */
  def cancelReservation(): Unit
}

private[spark] object CodecReservation {
  def create(
      conf: SparkConf,
      accountingEnabled: Boolean,
      numReaderThreads: Int,
      maxBytesInFlight: Long): CodecReservation = {
    val limiter = new BytesInFlightLimiter(maxBytesInFlight)
    if (accountingEnabled && numReaderThreads > 1 && conf.get(config.SHUFFLE_COMPRESS) &&
        CompressionCodec.createCodec(conf).isInstanceOf[ZStdCompressionCodec]) {
      new ZstdCodecReservation(limiter)
    } else {
      new NoopCodecReservation(limiter)
    }
  }
}

/** Preserve existing accounting for unsupported codecs and disabled workspace accounting.
 * This does not change compression or imply that these codecs have no memory overhead.
 */
private[spark] class NoopCodecReservation(val limiter: BytesInFlightLimiter)
    extends CodecReservation {
  override def reserve(): Boolean = true
  override def prepareInput: Option[InputStream => InputStream] = None
  override def takeReservation(): Long = 0L
  override def cancelReservation(): Unit = ()
}
