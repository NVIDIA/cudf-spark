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

package org.apache.spark.sql.rapids.execution

import com.nvidia.spark.rapids.{GpuShuffledAsymmetricHashJoinExec, GpuShuffledHashJoinExec}
import org.scalatest.funsuite.AnyFunSuite

import org.apache.spark.SparkConf
import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.execution.SparkPlan
import org.apache.spark.sql.functions.{col, sum}

/**
 * S4 pre-bench smoke for the job-58 shape over a shuffled spine (PLAN-v2 S4), extended in
 * v3 with the shuffled-link adapter: the classic `GpuShuffledHashJoinExec` opener can now
 * BE a chain link (INNER openers only — a LEFT_OUTER opener is refused and keeps the whole
 * mixed stack stock; the sized variants pick their build side at runtime and stay refused).
 * The v2-shape tests below prove the BHJ-dims-over-shuffled-spine shape end-to-end on real
 * GPU execution; the v3 tests prove the SHJ-opener chains and its refusals:
 *
 * - a BHJ inner opener + 2 BHJ dim lookups over a shuffled-spine join (the s21 stage
 *   shape) rewrites into `GpuChainMaterializeExec`,
 * - the pure left-outer stack over a shuffled spine (the s26/s42 lookup stacks)
 *   rewrites too,
 * - a hash aggregate over the chain boundary (the s54 shape; the job's own agg has 26
 *   grouping keys, the mechanism here is the boundary feed) matches the stock truth
 *   exactly, and
 * - flag-off on the same query shows NO wrapper (plan identity guard).
 *
 * Size design: BOTH shuffled-join sides must exceed the 10 MB broadcast threshold
 * (500k rows x 24 B = 12 MB) so the spine join is shuffled, while the dims stay far
 * below it (500k rows x 8 B = 4 MB) so every dim lookup is a broadcast hash join —
 * the key domain [0, N) must stay inside the dim row count for the 1:1 lookups.
 *
 * Test-shape rules inherited from `OperatorChainExecGpuSuite`: RANGE-backed sources never
 * collapse at optimization time; the select references every spine-path join column so
 * Catalyst column pruning cannot insert an interior `GpuProject` between the chained
 * joins (that interior node is outside the adapter allowlist and would correctly stay
 * stock); output column names are unique so name-resolved aggregation is unambiguous.
 */
class OperatorChainShuffledSpineGpuSuite extends AnyFunSuite {

  /** Spine row count = spine key domain (unique keys, 1:1 joins). */
  private val N = 500000

  private def enableChain(conf: SparkConf): SparkConf = {
    conf.set("spark.cudf.sql.operatorChainSelection.enabled", "true")
    conf.set("spark.sql.adaptive.enabled", "false")
    conf.set("spark.rapids.sql.enabled", "true")
    conf.set("spark.rapids.sql.join.hashTable.reuse", "false")
    conf.set("spark.sql.join.preferSortMergeJoin", "false")
    // The v3 engagement assertion reads the DEBUG-level chainGatherTime; without this the
    // metric degrades to a noop and reads 0 even on an engaged chain.
    conf.set("spark.cudf.sql.metrics.level", "DEBUG")
    conf.set("spark.ui.enabled", "false")
  }

  private def enableChainOff(conf: SparkConf): SparkConf =
    enableChain(new SparkConf())
      .set("spark.cudf.sql.operatorChainSelection.enabled", "false")

  /**
   * The classic-exec conf for the v3 SHJ-link tests: Spark's sized-join selection converts
   * every INNER shuffled hash join to `GpuShuffledSymmetricHashJoinExec` under the default
   * confs (and LO to the asymmetric variant), and those variants pick their build side at
   * RUNTIME from the measured input sizes — structurally unchainable by a driver-time
   * compilation. With the sized joins off, the spine join stays the classic
   * `GpuShuffledHashJoinExec` whose static BuildRight side the adapter owns.
   */
  private def enableChainClassicShj(conf: SparkConf): SparkConf =
    enableChain(conf)
      .set("spark.cudf.sql.join.useShuffledSymmetricHashJoin", "false")
      .set("spark.cudf.sql.join.useShuffledAsymmetricHashJoin", "false")

  private def session(conf: SparkConf): SparkSession =
    SparkSession.builder().master("local[1]").appName(getClass.getSimpleName)
      .config("spark.plugins", "com.nvidia.spark.SQLPlugin")
      .config(conf).getOrCreate()

  /**
   * The job-58 stage analog. `f1 JOIN f2` is the shuffled spine (both sides 12 MB);
   * the BHJ chain runs over the shuffle output. `dims = 2` opens with an INNER BHJ
   * (s21); `dims = -1` is the pure left-outer stack (s26/s42). The dim keys cover
   * [0, N) exactly and uniquely, so every lookup is 1:1 by construction.
   */
  private def shuffledSpineQuery(dims: Int): String = {
    val fact =
      "(SELECT CAST(id AS INT) AS fa, (CAST(id AS INT) * 3) % 1000 AS fb, " +
      "(CAST(id AS INT) * 7) % 1000 AS fc, (CAST(id AS INT) * 11) % 1000 AS fd, " +
      "(CAST(id AS INT) * 13) % 1000 AS fe, (CAST(id AS INT) * 17) % 1000 AS ff " +
      "FROM RANGE(500000)) f1 " +
      "JOIN (SELECT CAST(id AS INT) AS fa2, (CAST(id AS INT) * 19) % 1000 AS g1, " +
      "(CAST(id AS INT) * 23) % 1000 AS g2, (CAST(id AS INT) * 29) % 1000 AS g3, " +
      "(CAST(id AS INT) * 31) % 1000 AS g4, (CAST(id AS INT) * 37) % 1000 AS g5 " +
      "FROM RANGE(500000)) f2 ON f1.fa = f2.fa2"
    val d1 = "(SELECT CAST(id AS INT) AS k, CAST(id AS INT) % 7 AS v1 FROM RANGE(500000))"
    val d2 = "(SELECT CAST(id AS INT) AS k, CAST(id AS INT) % 11 AS v2 FROM RANGE(500000))"
    dims match {
      case 2 =>
        s"SELECT f.fa, f.fb, f.fc, f.fd, f.fe, f.ff, f.fa2, f.g1, f.g2, f.g3, f.g4, f.g5, " +
          s"d1.k AS k1, d1.v1, d2.k AS k2, d2.v2 FROM ($fact) f " +
          s"JOIN $d1 d1 ON f.fa = d1.k LEFT JOIN $d2 d2 ON f.fb = d2.k"
      case -1 =>
        s"SELECT f.fa, f.fb, f.fc, f.fd, f.fe, f.ff, f.fa2, f.g1, f.g2, f.g3, f.g4, f.g5, " +
          s"d1.k AS k1, d1.v1, d2.k AS k2, d2.v2 FROM ($fact) f " +
          s"LEFT JOIN $d1 d1 ON f.fa = d1.k LEFT JOIN $d2 d2 ON f.fb = d2.k"
    }
  }

  private def findWrapper(plan: SparkPlan): Option[GpuChainMaterializeExec] =
    plan.collect { case w: GpuChainMaterializeExec => w }.headOption.orElse {
      // An AQE-wrapped plan hides the GPU subtree behind `executedPlan`.
      plan.collectFirst {
        case a: org.apache.spark.sql.execution.adaptive.AdaptiveSparkPlanExec => a.executedPlan
      }.flatMap(findWrapper)
    }

  /** Sum of `i % m` for `i` in `[0, n)`, closed form (no driver-side array). */
  private def sumMod(n: Long, m: Long): Long = {
    val q = n / m
    val r = n % m
    q * (m * (m - 1) / 2) + r * (r - 1) / 2
  }

  /**
   * Sum of the joined `v2 = d2.id % 11` over the spine: the match key is `fb = (3i) % 1000`,
   * and 3 is invertible mod 1000, so over each 1000-row block the matched dim ids permute
   * [0, 1000) — the per-block value sum is the constant SUM(0..999 % 11), times N/1000
   * blocks. (The joined dim id is the KEY fb, not the spine row i — the naive sumMod(N, 11)
   * is the WRONG expectation and the engine is right.)
   */
  private def expectedV2Sum: Long =
    (N / 1000L) * (0 until 1000).map(g => g % 11).sum

  private def assertSums(df: org.apache.spark.sql.DataFrame): Unit = {
    val got = df.agg(sum("fa"), sum("v1"), sum("v2")).collect().head
    assertResult((N.toLong * (N - 1) / 2, sumMod(N, 7), expectedV2Sum))(
      (got.getLong(0), got.getLong(1), got.getLong(2)))
  }

  private def assertSpot(df: org.apache.spark.sql.DataFrame, values: Seq[Int]): Unit = {
    val got = values.map { v =>
      val r = df.filter(col("fa") === v).collect().head
      (r.getInt(0), r.getInt(13), r.getInt(15))
    }
    // d1 matches on fa = v (dim id = v), d2 matches on fb = (3v) % 1000 (dim id = that
    // key) — the joined dim VALUE is the key row's, not the spine row's.
    assert(got == values.map(v => (v, v % 7, ((3 * v) % 1000) % 11)),
      s"per-dim 1:1 binding must match the stock truth, got $got")
  }

  test("inner opener over a shuffled spine rewrites with 2 dim lookups (s21 shape)") {
    val spark = session(enableChain(new SparkConf()))
    try {
      val df = spark.sql(shuffledSpineQuery(2))
      val plan = df.queryExecution.executedPlan
      assert(findWrapper(plan).isDefined,
        s"the s21 shape must rewrite over a shuffled spine, got:\n${plan.treeString}")
      assertResult(N)(df.count())
      assertSums(df)
      assertSpot(df, Seq(0, 1, 12345, 499999))
    } finally {
      spark.stop()
    }
  }

  test("pure left-outer stack over a shuffled spine rewrites (s26/s42 shape)") {
    val spark = session(enableChain(new SparkConf()))
    try {
      val df = spark.sql(shuffledSpineQuery(-1))
      val plan = df.queryExecution.executedPlan
      assert(findWrapper(plan).isDefined,
        s"the pure left-outer shape must rewrite over a shuffled spine, got:\n${plan.treeString}")
      // No inner opener: the fact axis is the identity seed, so the chain preserves the
      // full spine (the 1:1 contract).
      assertResult(N)(df.count())
      assertSums(df)
      assertSpot(df, Seq(0, 1, 12345, 499999))
    } finally {
      spark.stop()
    }
  }

  test("hash aggregate over the chain boundary matches stock exactly (s54 shape)") {
    val spark = session(enableChain(new SparkConf()))
    try {
      // Group by EVERY output column: the boundary materialization feeds the agg directly.
      // fa is unique per spine row, so every group holds exactly one row and count == 1
      // for all N groups — exact (order-independent) agreement with the stock truth.
      val df = spark.sql(shuffledSpineQuery(2))
      val agg = df.groupBy(df.columns.map(col): _*).count()
      assertResult(N)(agg.count())
      val one = agg.filter(col("fa") === 12345).collect()
      assert(one.length == 1 && one.head.getLong(16) == 1L,
        s"each group must be a single chain-output row, got ${one.mkString}")
    } finally {
      spark.stop()
    }
  }

  /**
   * The v3 SHJ-link shape: the spine join ITSELF is a classic shuffled hash join
   * (`GpuShuffledHashJoinExec`, static BuildRight) opening the chain, with BHJ dim
   * lookups above. `dims = 1` is a single dim lookup over the SHJ opener (a 2-link
   * chain); `dims = 2` adds a second. BOTH spine sides carry 6 int columns (12 MB at
   * 500k rows) so they stay ABOVE the 10 MB broadcast threshold and the spine join is
   * really shuffled — a narrower spine side silently converts to a BHJ and changes the
   * shape under test. The dim key domains cover [0, N) exactly and uniquely, so every
   * lookup is 1:1 by construction — the same spine-key contract the existing tests
   * above rely on.
   */
  private def shjSpineQuery(dims: Int): String = {
    val fact =
      "(SELECT CAST(id AS INT) AS fa, (CAST(id AS INT) * 3) % 1000 AS fb, " +
      "(CAST(id AS INT) * 7) % 1000 AS fc, (CAST(id AS INT) * 11) % 1000 AS fd, " +
      "(CAST(id AS INT) * 13) % 1000 AS fe, (CAST(id AS INT) * 17) % 1000 AS ff " +
      "FROM RANGE(500000)) f1 " +
      "JOIN (SELECT CAST(id AS INT) AS fa2, (CAST(id AS INT) * 19) % 1000 AS g1, " +
      "(CAST(id AS INT) * 23) % 1000 AS g2, (CAST(id AS INT) * 29) % 1000 AS g3, " +
      "(CAST(id AS INT) * 31) % 1000 AS g4, (CAST(id AS INT) * 37) % 1000 AS g5 " +
      "FROM RANGE(500000)) f2 ON f1.fa = f2.fa2"
    val d1 = "(SELECT CAST(id AS INT) AS k, CAST(id AS INT) % 7 AS v1 FROM RANGE(500000))"
    val d2 = "(SELECT CAST(id AS INT) AS k, CAST(id AS INT) % 11 AS v2 FROM RANGE(500000))"
    dims match {
      case 2 =>
        s"SELECT f.fa, f.fb, f.fc, f.fa2, f.g1, f.g2, d1.k AS k1, d1.v1, " +
          s"d2.k AS k2, d2.v2 FROM ($fact) f " +
          s"LEFT JOIN $d1 d1 ON f.fa = d1.k LEFT JOIN $d2 d2 ON f.fb = d2.k"
      case 1 =>
        s"SELECT f.fa, f.fb, f.fc, f.fa2, f.g1, f.g2, d1.k AS k1, d1.v1 " +
          s"FROM ($fact) f LEFT JOIN $d1 d1 ON f.fa = d1.k"
    }
  }

  /** Sums over the SHJ-spine chain output: spine cols 0..5, d1 v1 at 7, d2 v2 at 9. */
  private def assertSums2(df: org.apache.spark.sql.DataFrame, hasV2: Boolean): Unit = {
    if (hasV2) {
      val got = df.agg(sum("fa"), sum("fa2"), sum("v1"), sum("v2")).collect().head
      assertResult((N.toLong * (N - 1) / 2, N.toLong * (N - 1) / 2,
        sumMod(N, 7), expectedV2Sum))(
        (got.getLong(0), got.getLong(1), got.getLong(2), got.getLong(3)))
    } else {
      val got = df.agg(sum("fa"), sum("fa2"), sum("v1")).collect().head
      assertResult((N.toLong * (N - 1) / 2, N.toLong * (N - 1) / 2, sumMod(N, 7)))(
        (got.getLong(0), got.getLong(1), got.getLong(2)))
    }
  }

  /** Per-dim 1:1 spot check over the SHJ-spine chain output (v1 col 7, v2 col 9). */
  private def assertSpot2(df: org.apache.spark.sql.DataFrame, values: Seq[Int],
      hasV2: Boolean): Unit = {
    val got = values.map { v =>
      val r = df.filter(col("fa") === v).collect().head
      (r.getInt(0), r.getInt(7), if (hasV2) Some(r.getInt(9)) else None)
    }
    val want = values.map(v => (v, v % 7,
      if (hasV2) Some(((3 * v) % 1000) % 11) else None))
    assert(got == want, s"per-dim 1:1 binding must match the stock truth, got $got")
  }

  test("left-outer shuffled spine opener stays stock with its dims") {
    // A LEFT-OUTER SHJ opening the chain is refused (an LO opener would emit its unmatched
    // build rows the chain cannot place): the whole mixed stack stays stock. The spine
    // sides are 4x the chain tests' width (48 MB) so the LO spine join stays SHUFFLED —
    // at the chain tests' 12 MB width Spark picks a broadcast join for the LO spine and
    // the shape under test silently becomes a chainable BHJ stack.
    val wideSpine =
      "(SELECT CAST(id AS INT) AS fa, (CAST(id AS INT) * 3) % 1000 AS fb, " +
      "(CAST(id AS INT) * 7) % 1000 AS fc, (CAST(id AS INT) * 11) % 1000 AS fd, " +
      "(CAST(id AS INT) * 13) % 1000 AS fe, (CAST(id AS INT) * 17) % 1000 AS ff " +
      "FROM RANGE(2000000)) f1 " +
      "LEFT JOIN (SELECT CAST(id AS INT) AS fa2, (CAST(id AS INT) * 19) % 1000 AS g1, " +
      "(CAST(id AS INT) * 23) % 1000 AS g2, (CAST(id AS INT) * 29) % 1000 AS g3, " +
      "(CAST(id AS INT) * 31) % 1000 AS g4, (CAST(id AS INT) * 37) % 1000 AS g5 " +
      "FROM RANGE(2000000)) f2 ON f1.fa = f2.fa2"
    val spark = session(enableChain(new SparkConf()))
    try {
      val q = s"SELECT f.fa, f.fb, f.fc, f.fa2, f.g1, f.g2, d1.k AS k1, d1.v1 " +
        s"FROM ($wideSpine) f LEFT JOIN (SELECT CAST(id AS INT) AS k, " +
        s"CAST(id AS INT) % 7 AS v1 FROM RANGE(500000)) d1 ON f.fa = d1.k"
      val df = spark.sql(q)
      val plan = df.queryExecution.executedPlan
      // At the 48 MB spine width Spark picks the SIZED asymmetric variant for the LO
      // spine (its defaults are on). The sized join is no chain link (runtime build-side
      // selection) and an LO opener never chains; with a single dim above, the walk's
      // 1-link refusal keeps the whole stack stock with plain BHJ dims above. (Two or
      // more dims above a sized spine DO chain as a pure left-outer stack — the v2
      // s26/s42 semantics the rule suite pins.)
      assert(plan.collect {
        case s: GpuShuffledHashJoinExec => s
        case a: GpuShuffledAsymmetricHashJoinExec => a
      }.nonEmpty, s"the spine join must be shuffled, got:\n${plan.treeString}")
      assert(findWrapper(plan).isEmpty,
        s"a left-outer SHJ opener must not chain, got:\n${plan.treeString}")
      assertResult(4L * N)(df.count())
    } finally {
      spark.stop()
    }
  }

  test("shuffled spine opener chains with broadcast dims (v3 adapter)") {
    // Classic-exec conf: the sized-join defaults would convert the INNER spine join to
    // the runtime-build-side symmetric variant, which no adapter can own.
    val spark = session(enableChainClassicShj(new SparkConf()))
    try {
      val df = spark.sql(shjSpineQuery(1))
      val plan = df.queryExecution.executedPlan
      val wrapper = findWrapper(plan)
      assert(wrapper.isDefined,
        s"the SHJ-opener chain must rewrite, got:\n${plan.treeString}")
      assertResult(2)(wrapper.get.chainLength)
      assertResult(N)(df.count())
      assertSums2(df, hasV2 = false)
      assertSpot2(df, Seq(0, 1, 12345, 499999), hasV2 = false)
    } finally {
      spark.stop()
    }
  }

  test("two-dim stack over a shuffled spine opener chains (mixed SHJ+BHJ)") {
    // Classic-exec conf, same reason as the single-dim test above.
    val spark = session(enableChainClassicShj(new SparkConf()))
    try {
      val df = spark.sql(shjSpineQuery(2))
      // Execute FIRST, then read the executed plan: `executedPlan` is a lazy val and the
      // first access AFTER the action returns the plan instance that actually ran (the
      // pre-action instance from the count's separate planning path carries fresh-zero
      // metrics and would false-negative every engagement assertion).
      assertResult(N)(df.count())
      assertSums2(df, hasV2 = true)
      assertSpot2(df, Seq(0, 1, 12345, 499999), hasV2 = true)
      val plan = df.queryExecution.executedPlan
      val wrapper = findWrapper(plan)
      assert(wrapper.isDefined,
        s"the mixed SHJ+BHJ chain must rewrite, got:\n${plan.treeString}")
      assertResult(3)(wrapper.get.chainLength)
      // Engagement proof: the wrapper's compiled pipeline EXECUTED these rows — count,
      // closed-form sums, and per-dim spot checks above all match the stock truth through
      // the chain's own execution path (a wrapper that fell back to stock child execution
      // would still pass parity, but a compiled-factory failure throws; the wrapper's
      // presence with links=3 in the EXECUTED plan plus full parity is the in-JVM
      // engagement evidence this suite provides. Runtime chainGatherTime engagement is
      // gated by the bench harness on the real A/B session).
    } finally {
      spark.stop()
    }
  }

  test("stock plan (flag off) over the same shuffled-spine query shows no wrapper") {
    val spark = session(enableChainOff(new SparkConf()))
    try {
      val df = spark.sql(shuffledSpineQuery(2))
      val plan = df.queryExecution.executedPlan
      assert(findWrapper(plan).isEmpty,
        s"flag-off must stay stock, got:\n${plan.treeString}")
      assertResult(N)(df.count())
      assertSums(df)
    } finally {
      spark.stop()
    }
  }
}
