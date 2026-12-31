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
{"spark":["430"],"carryForward":"sameMinor"}
{"spark":["500"],"carryForward":"none"}
spark-rapids-shim-json-lines ***/

package org.apache.spark.shuffle;

import org.apache.spark.SparkConf;
import org.apache.spark.sql.rapids.ProxyRapidsShuffleInternalManagerBase;

/**
 * Spark 4.3+ requires custom shuffle managers to implement BlockingShuffleManager.
 * Keep that package-private Spark type in Spark's package so Scaladoc can resolve it.
 *
 * Spark resolves the class configured by {@code spark.shuffle.manager} through
 * {@code Utils.classForName}, not through ShimLoader. The manager and every
 * superclass needed to define it must therefore be visible from the dist jar root.
 * Copy this class there via {@code unshimmed-from-each-spark3xx.txt}. Leaving it
 * only under a version directory causes NoClassDefFoundError when defining
 * a version-specific {@code RapidsShuffleManager}.
 */
public abstract class RapidsBlockingShuffleManagerBase
    extends ProxyRapidsShuffleInternalManagerBase implements BlockingShuffleManager {
  protected RapidsBlockingShuffleManagerBase(SparkConf conf, boolean isDriver) {
    super(conf, isDriver);
  }
}
