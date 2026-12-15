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

import java.lang.ref.WeakReference
import java.util.{ArrayList, HashMap, Objects}

import org.apache.hadoop.conf.Configuration

import org.apache.spark.SparkContext
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.util.SerializableConfiguration

/**
 * Reuses Broadcast[SerializableConfiguration] instances on the driver when consecutive scans,
 * writes, or HadoopFileIO instances share an identical Hadoop Configuration snapshot.
 * Uses a single-pass lock-free MRU check for the common hit path and a bounded LRU fallback cache.
 */
object GpuBroadcastHadoopConfCache {
  private final class Entry(
      val scRef: WeakReference[SparkContext],
      val hash: Long,
      val size: Int,
      val map: HashMap[String, String],
      val bc: Broadcast[SerializableConfiguration])

  private val MAX_ENTRIES = 8
  // Golden-ratio odd multiplier for mixing entry key and value hashes.
  private val HASH_MULTIPLIER = 0x9E3779B97F4A7C15L
  private val VALUE_HASH_ROTATE_BITS = 17

  private var ownerScRef: WeakReference[SparkContext] = new WeakReference[SparkContext](null)
  @volatile private var mruEntry: Entry = null
  private val entries = new ArrayList[Entry](MAX_ENTRIES)

  private def entryHash(key: String, value: String): Long = {
    val kh = key.hashCode.toLong * HASH_MULTIPLIER
    val vh = if (value != null) value.hashCode.toLong * HASH_MULTIPLIER else 0L
    kh ^ java.lang.Long.rotateLeft(vh, VALUE_HASH_ROTATE_BITS)
  }

  private def matchesEntry(
      conf: Configuration,
      map: HashMap[String, String]): Boolean = {
    val it = conf.iterator()
    var matched = 0
    var allMatch = true
    while (allMatch && it.hasNext) {
      val e = it.next()
      val k = e.getKey
      val v = e.getValue
      val cv = map.get(k)
      if (cv == null) {
        if (v != null || !map.containsKey(k)) {
          allMatch = false
        }
      } else if (!cv.equals(v)) {
        allMatch = false
      }
      matched += 1
    }
    allMatch && matched == map.size()
  }

  def getOrCreate(
      sc: SparkContext,
      hadoopConf: Configuration): Broadcast[SerializableConfiguration] = {
    Objects.requireNonNull(sc, "sc must not be null")
    Objects.requireNonNull(hadoopConf, "hadoopConf must not be null")
    if (sc.isStopped) {
      entries.synchronized {
        val owner = ownerScRef.get()
        if ((owner eq sc) || owner == null || owner.isStopped) {
          entries.clear()
          mruEntry = null
          ownerScRef = new WeakReference[SparkContext](null)
        }
      }
      sc.broadcast(new SerializableConfiguration(hadoopConf))
    } else {
      // Single-pass lock-free MRU verification: 1 iterator pass, zero extra cache allocation
      // on MRU hits.
      val mru = mruEntry
      val mruMap =
        if (mru != null && (mru.scRef.get() eq sc) && mru.bc.isValid) mru.map else null
      var mruMatch = mruMap != null
      var h = 0L
      var sz = 0
      val it = hadoopConf.iterator()
      while (it.hasNext) {
        val e = it.next()
        val k = e.getKey
        val v = e.getValue
        h += entryHash(k, v)
        sz += 1
        if (mruMatch) {
          val cv = mruMap.get(k)
          if (cv == null) {
            if (v != null || !mruMap.containsKey(k)) {
              mruMatch = false
            }
          } else if (!cv.equals(v)) {
            mruMatch = false
          }
        }
      }
      if (mruMatch && mru.size == sz && mru.hash == h && !sc.isStopped && mru.bc.isValid) {
        mru.bc
      } else {
        entries.synchronized {
          if (sc.isStopped) {
            val owner = ownerScRef.get()
            if ((owner eq sc) || owner == null || owner.isStopped) {
              entries.clear()
              mruEntry = null
              ownerScRef = new WeakReference[SparkContext](null)
            }
            sc.broadcast(new SerializableConfiguration(hadoopConf))
          } else {
            if (ownerScRef.get() ne sc) {
              entries.clear()
              mruEntry = null
              ownerScRef = new WeakReference[SparkContext](sc)
            }
            var hit: Entry = null
            var i = entries.size() - 1
            while (hit == null && i >= 0) {
              val e = entries.get(i)
              if (!e.bc.isValid) {
                entries.remove(i)
                if (mruEntry eq e) {
                  mruEntry = null
                }
              } else if (e.hash == h && e.size == sz && matchesEntry(hadoopConf, e.map)) {
                hit = e
                if (i != entries.size() - 1) {
                  entries.remove(i)
                  entries.add(e)
                }
              }
              i -= 1
            }
            if (hit != null) {
              mruEntry = hit
              hit.bc
            } else {
              // Clone before hashing and broadcasting so concurrent or subsequent mutations to
              // the caller's Configuration cannot corrupt the cached snapshot or broadcast value.
              val cloned = new Configuration(hadoopConf)
              val map = new HashMap[String, String](math.max(16, sz * 2))
              var clonedHash = 0L
              var clonedSize = 0
              val it2 = cloned.iterator()
              while (it2.hasNext) {
                val e = it2.next()
                val k = e.getKey
                val v = e.getValue
                map.put(k, v)
                clonedHash += entryHash(k, v)
                clonedSize += 1
              }
              val bc = sc.broadcast(new SerializableConfiguration(cloned))
              val ne = new Entry(ownerScRef, clonedHash, clonedSize, map, bc)
              if (entries.size() >= MAX_ENTRIES) {
                entries.remove(0)
              }
              entries.add(ne)
              mruEntry = ne
              bc
            }
          }
        }
      }
    }
  }
}
