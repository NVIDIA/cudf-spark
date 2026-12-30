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

package com.nvidia.spark.rapids.gsm.store

import java.io.File
import java.nio.file.Files

import java.util.concurrent.ConcurrentLinkedQueue

import org.apache.spark.network.shuffle.ExecutorDiskUtils
import org.scalatest.BeforeAndAfterEach
import org.scalatest.funsuite.AnyFunSuite

/** .cdata paths in the executor's registered dirs, unlink, and app removal. */
class GsmFileManagerSuite extends AnyFunSuite with BeforeAndAfterEach {

  private val SubDirs = 64

  /** Temporary dirs a test made, deleted after it. */
  private val tempRoots = new ConcurrentLinkedQueue[File]()

  override def afterEach(): Unit = {
    try {
      Iterator.continually(tempRoots.poll()).takeWhile(_ != null).foreach(deleteRecursively)
    } finally super.afterEach()
  }

  private def deleteRecursively(f: File): Unit = {
    Option(f.listFiles()).foreach(_.foreach(deleteRecursively))
    f.delete()
  }

  private def localDirs(): Array[String] = {
    val root = Files.createTempDirectory("gsm-file-manager-suite").toFile
    tempRoots.add(root)
    (0 until 2).map(i => new File(root, s"local$i").getAbsolutePath).toArray
  }

  test("a .cdata path is where the executor's DiskBlockManager would put it") {
    val fm = new GsmFileManager
    val dirs = localDirs()
    fm.registerExecutorDirs("app", "1", dirs, SubDirs)
    val f = fm.partFileCompressedBatch("app", "1", 3, 42L, 2)
    assert(f.getName === "shuffle_3_42_b2.cdata")
    assert(f.getPath === ExecutorDiskUtils.getFilePath(dirs, SubDirs, f.getName))
    assert(dirs.contains(f.getParentFile.getParentFile.getAbsolutePath))
    assert(f.getParentFile.getName.matches("[0-9a-f]{2}"))
    assert(f.getParentFile.isDirectory)
  }

  test("an unregistered executor has no path") {
    val fm = new GsmFileManager
    fm.registerExecutorDirs("app", "1", localDirs(), SubDirs)
    intercept[IllegalStateException](fm.partFileCompressedBatch("app", "2", 0, 0L, 0))
    intercept[IllegalStateException](fm.partFileCompressedBatch("other", "1", 0, 0L, 0))
  }

  test("unlinkCdataFiles deletes a map's batch files and leaves others") {
    val fm = new GsmFileManager
    fm.registerExecutorDirs("app", "1", localDirs(), SubDirs)
    val b0 = fm.partFileCompressedBatch("app", "1", 0, 7L, 0)
    val b1 = fm.partFileCompressedBatch("app", "1", 0, 7L, 1)
    val other = fm.partFileCompressedBatch("app", "1", 0, 8L, 0)
    Seq(b0, b1, other).foreach(f => assert(f.createNewFile()))
    fm.unlinkCdataFiles("app", "1", 0, 7L, Array(0, 1))
    assert(!b0.exists())
    assert(!b1.exists())
    assert(other.exists())
  }

  test("after removeApp, unlink leaves files to the dirs' owner and paths fail") {
    val fm = new GsmFileManager
    fm.registerExecutorDirs("app", "1", localDirs(), SubDirs)
    val f = fm.partFileCompressedBatch("app", "1", 0, 7L, 0)
    assert(f.createNewFile())
    fm.removeApp("app")
    fm.unlinkCdataFiles("app", "1", 0, 7L, Array(0))
    assert(f.exists())
    intercept[IllegalStateException](fm.partFileCompressedBatch("app", "1", 0, 7L, 0))
  }
}
