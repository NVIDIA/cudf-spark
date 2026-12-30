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

import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.{AtomicBoolean, AtomicReference}

import ai.rapids.cudf.HostMemoryBuffer
import org.scalatest.funsuite.AnyFunSuite

/** IngestBudget: accounting, blocking and admission order, a 0 budget, and failures. Order is
 *  checked through thread states, not timing. */
class IngestBudgetSuite extends AnyFunSuite {

  private val MiB = 1L << 20

  /** A started thread that borrows {@code size} bytes into the returned reference. */
  private def borrower(budget: IngestBudget,
                       size: Long): (Thread, AtomicReference[HostMemoryBuffer]) = {
    val slab = new AtomicReference[HostMemoryBuffer]()
    val t = new Thread(() => slab.set(budget.borrow(size)))
    t.setDaemon(true)
    t.start()
    (t, slab)
  }

  /** Wait until {@code t} waits in borrow. */
  private def awaitBlocked(t: Thread): Unit = {
    val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(30)
    while (t.getState != Thread.State.WAITING) {
      assert(t.isAlive, "the borrow returned instead of blocking")
      assert(System.nanoTime() < deadline, "the borrow did not block")
      Thread.sleep(1)
    }
  }

  private def awaitDone(t: Thread): Unit = {
    t.join(30000)
    assert(!t.isAlive, "the borrow did not return")
  }

  test("borrow and release return usedBytes to 0") {
    val budget = new IngestBudget(4 * MiB)
    val slab = budget.borrow(MiB)
    assert(slab.getLength === MiB)
    assert(budget.usedBytes() === MiB)
    budget.release(slab)
    assert(budget.usedBytes() === 0L)
    budget.release(null)
    assert(budget.usedBytes() === 0L)
  }

  test("a borrow that does not fit blocks until a release") {
    val budget = new IngestBudget(2 * MiB)
    val held = budget.borrow(2 * MiB)
    val (t, slab) = borrower(budget, MiB)
    awaitBlocked(t)
    assert(budget.usedBytes() === 2 * MiB)
    budget.release(held)
    awaitDone(t)
    assert(budget.usedBytes() === MiB)
    budget.release(slab.get)
    assert(budget.usedBytes() === 0L)
  }

  test("a borrow larger than the budget is admitted alone and not overtaken") {
    val budget = new IngestBudget(2 * MiB)
    val held = budget.borrow(MiB)
    val (large, largeSlab) = borrower(budget, 3 * MiB)
    awaitBlocked(large)

    // It would fit next to the held slab, but the large borrow came first.
    val (small, smallSlab) = borrower(budget, MiB)
    awaitBlocked(small)
    assert(budget.usedBytes() === MiB)

    budget.release(held)
    awaitDone(large)
    assert(budget.usedBytes() === 3 * MiB)
    awaitBlocked(small)

    budget.release(largeSlab.get)
    awaitDone(small)
    assert(budget.usedBytes() === MiB)
    budget.release(smallSlab.get)
    assert(budget.usedBytes() === 0L)
  }

  test("an interrupted large borrow does not hold back later borrows") {
    val budget = new IngestBudget(2 * MiB)
    val held = budget.borrow(MiB)
    val error = new AtomicReference[Throwable]()
    val large = new Thread(() =>
      try {
        budget.borrow(3 * MiB)
      } catch {
        case e: Throwable => error.set(e)
      })
    large.setDaemon(true)
    large.start()
    awaitBlocked(large)
    large.interrupt()
    large.join(30000)
    assert(!large.isAlive)
    assert(error.get.isInstanceOf[IllegalStateException])

    val (small, smallSlab) = borrower(budget, MiB)
    awaitDone(small)
    assert(budget.usedBytes() === 2 * MiB)
    budget.release(smallSlab.get)
    budget.release(held)
    assert(budget.usedBytes() === 0L)
  }

  test("a budget of 0 admits one slab at a time") {
    val budget = new IngestBudget(0L)
    assert(budget.budgetBytes() === 0L)
    val held = budget.borrow(MiB)
    val (t, slab) = borrower(budget, MiB)
    awaitBlocked(t)
    assert(budget.usedBytes() === MiB)
    budget.release(held)
    awaitDone(t)
    assert(budget.usedBytes() === MiB)
    budget.release(slab.get)
    assert(budget.usedBytes() === 0L)
  }

  test("a negative budget throws") {
    intercept[IllegalArgumentException](new IngestBudget(-1L))
  }

  test("a borrow of 0 or fewer bytes throws") {
    val budget = new IngestBudget(MiB)
    intercept[IllegalArgumentException](budget.borrow(0L))
    intercept[IllegalArgumentException](budget.borrow(-1L))
    assert(budget.usedBytes() === 0L)
  }

  test("releasing a slab twice throws and leaves usedBytes at 0") {
    val budget = new IngestBudget(MiB)
    val slab = budget.borrow(MiB)
    budget.release(slab)
    val e = intercept[IllegalStateException](budget.release(slab))
    assert(e.getMessage.contains("Close called too many times"))
    assert(e.getSuppressed.isEmpty)
    assert(budget.usedBytes() === 0L)
  }

  test("releasing a slab twice does not refund the bytes of another held slab") {
    val budget = new IngestBudget(2 * MiB)
    val a = budget.borrow(MiB)
    val b = budget.borrow(MiB)
    budget.release(a)
    assert(budget.usedBytes() === MiB)
    intercept[IllegalStateException](budget.release(a))
    assert(budget.usedBytes() === MiB)
    budget.release(b)
    assert(budget.usedBytes() === 0L)
  }

  test("an interrupted borrow throws and keeps the interrupt flag") {
    val budget = new IngestBudget(MiB)
    val held = budget.borrow(MiB)
    val error = new AtomicReference[Throwable]()
    val interrupted = new AtomicBoolean()
    val t = new Thread(() =>
      try {
        budget.borrow(MiB)
      } catch {
        case e: Throwable =>
          error.set(e)
          interrupted.set(Thread.currentThread().isInterrupted)
      })
    t.setDaemon(true)
    t.start()
    awaitBlocked(t)
    t.interrupt()
    t.join(30000)
    assert(error.get.isInstanceOf[IllegalStateException])
    assert(error.get.getCause.isInstanceOf[InterruptedException])
    assert(interrupted.get)
    assert(budget.usedBytes() === MiB)
    budget.release(held)
    assert(budget.usedBytes() === 0L)
  }
}
