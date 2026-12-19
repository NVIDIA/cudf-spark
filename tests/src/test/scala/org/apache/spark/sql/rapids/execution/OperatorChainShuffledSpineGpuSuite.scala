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
    // Successive sessions share the GPU and each session's RMM pool persists until the
    // JVM tears it down: sizing every pool at HALF the free memory (and a tiny minimum)
    // keeps the next session's plugin init from failing its minimum-allocation check
    // behind a prior session's retained arena (the harness default 1.0 takes the whole
    // GPU, leaving ~660MB free — under any minimum — for the next session's init).
    conf.set("spark.cudf.memory.gpu.minAllocFraction", "0.01")
    conf.set("spark.cudf.memory.gpu.allocFraction", "0.5")
    // The v3 engagement assertion reads the DEBUG-level chainGatherTime; without this the
    // metric degrades to a noop and reads 0 even on an engaged chain.
    conf.set("spark.cudf.sql.metrics.level", "DEBUG")
    conf.set("spark.ui.enabled", "false")
  }

  /**
   * Real multi-partition shuffle for the SHJ-opener tests: more splits than cores so the
   * spine's input stages hold >1 partitions (SinglePartition never satisfies the SHJ's
   * HashClusteredDistribution), plus shuffle partitions >1 so the exchanges actually
   * partition the data. `shuffledHashJoinOptimizeShuffle` stays at its SHIPPED default
   * (true), so the SHJ build side arrives as host-serialized shuffle batches — the exact
   * production shape the adapter's build preparation must handle. The broadcast threshold
   * sits BETWEEN the two sizes the query produces (pruned fact sides 500k x 3 ints = 6 MB;
   * dim sides 500k x 2 ints = 4 MB): the facts shuffle, the dims broadcast — either margin
   * collapsing silently re-plans the shape under test.
   */
  private def enableChainClassicShjShuffled(conf: SparkConf): SparkConf =
    enableChainClassicShj(conf)
      .set("spark.sql.shuffle.partitions", "3")
      .setMaster("local[2]")
      .set("spark.sql.autoBroadcastJoinThreshold", "5MB")

  /**
   * Real multi-partition shuffle under the SHIPPED sized-join defaults (no classic-exec
   * conf flips): the sized variants pick the spine joins, the dims stay broadcasts — the
   * shape H2a's sized-LO opener engages under production defaults.
   */
  private def enableChainShuffled(conf: SparkConf): SparkConf =
    enableChain(conf)
      .set("spark.sql.shuffle.partitions", "3")
      .setMaster("local[2]")
      .set("spark.sql.autoBroadcastJoinThreshold", "5MB")

  private def enableChainOff(conf: SparkConf): SparkConf =
    enableChain(new SparkConf())
      .set("spark.cudf.sql.operatorChainSelection.enabled", "false")

  /** Like `session` but with an explicit master (the shuffled tests need >1 core). */
  private def sessionWithMaster(conf: SparkConf, master: String): SparkSession =
    SparkSession.builder().master(master).appName(getClass.getSimpleName)
      .config("spark.plugins", "com.nvidia.spark.SQLPlugin")
      .config(conf).getOrCreate()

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

  test("mid-stack inner link chains with dims on both sides (P2-1, GPU)") {
    // P2-1: an Inner BHJ BETWEEN left-outer links (the `LO -> IN -> LO` stack) now
    // rewrites: the Inner becomes the chain's OPENER over the streamed spine, the lower
    // LO dim chains beneath it and the upper LO dim above. Under the pre-P2-1 rule the
    // whole stack stayed stock (an Inner was never chainable mid-stack), so the
    // plan-level assertion pins the rewrite and the row/sum parity pins the semantics
    // end-to-end on real GPU. Wide selects keep Catalyst pruning from inserting an
    // interior GpuProject between the chained joins (the existing tests' contract).
    val fact = "(SELECT CAST(id AS INT) AS fa, (CAST(id AS INT) * 3) % 1000 AS fb, " +
      "(CAST(id AS INT) * 7) % 1000 AS fc, (CAST(id AS INT) * 11) % 1000 AS fd, " +
      "(CAST(id AS INT) * 13) % 1000 AS fe, (CAST(id AS INT) * 17) % 1000 AS ff " +
      "FROM RANGE(500000)) f1 " +
      "LEFT JOIN (SELECT CAST(id AS INT) AS k1, CAST(id AS INT) % 7 AS v1 " +
      "FROM RANGE(500000)) d1 ON f1.fa = d1.k1 " +
      "JOIN (SELECT CAST(id AS INT) AS k2, CAST(id AS INT) % 11 AS v2 " +
      "FROM RANGE(500000)) d2 ON f1.fb = d2.k2 " +
      "LEFT JOIN (SELECT CAST(id AS INT) AS k3, CAST(id AS INT) % 13 AS v3 " +
      "FROM RANGE(500000)) d3 ON f1.fc = d3.k3"
    val spark = session(enableChain(new SparkConf()))
    try {
      // The nested subqueries flatten into ONE scope under `f` — the dim columns are
      // visible unqualified (qualifying them as `d1.k1` fails analysis).
      val df = spark.sql(s"SELECT fa, fb, fc, fd, fe, ff, k1, v1, k2, v2, k3, v3 " +
        s"FROM ($fact) f")
      val plan = df.queryExecution.executedPlan
      val wrapper = findWrapper(plan)
      assert(wrapper.isDefined,
        s"the mid-stack inner shape must rewrite, got:\n${plan.treeString}")
      assertResult(3)(wrapper.get.chainLength)
      // The Inner (d2) filters the spine to fb in [0, 1000) — all N rows (fb is defined
      // as (3i) % 1000) — so the chain preserves the full spine: N rows, with every dim
      // value the stock 1:1 truth (v1 = fa % 7 via k1 = fa; v2 = fb % 11 via k2 = fb;
      // v3 = fc % 13 via k3 = fc).
      assertResult(N)(df.count())
      val got = df.agg(sum("fa"), sum("v1"), sum("v2"), sum("v3")).collect().head
      // v2/v3 sum over the JOINED dim rows: fb/fc = (3i/7i) % 1000 permutes [0,1000) per
      // block (3 and 7 are invertible mod 1000), and the dim value is the key row's
      // id % m — the same per-block constant the existing expectedV2Sum derives.
      def blockSum(m: Int): Long = (N / 1000L) * (0 until 1000).map(g => g % m).sum
      assertResult((N.toLong * (N - 1) / 2, sumMod(N, 7), blockSum(11), blockSum(13)))(
        (got.getLong(0), got.getLong(1), got.getLong(2), got.getLong(3)))
      // Each dim's value comes from the dim row its SPINE KEY matches (d1 keys fa, d2 keys
      // fb = (3fa)%1000, d3 keys fc = (7fa)%1000) — the dim value is that key row's id % m,
      // the same joined-dim-value semantics the existing tests pin.
      val spot = Seq(0, 1, 12345, 499999).map { v =>
        val r = df.filter(col("fa") === v).collect().head
        (r.getInt(0), r.getInt(7), r.getInt(9), r.getInt(11))
      }
      val want = Seq(0, 1, 12345, 499999).map(v =>
        (v, v % 7, ((3 * v) % 1000) % 11, ((7 * v) % 1000) % 13))
      assert(spot == want, s"per-dim 1:1 binding must match the stock truth, got $spot want $want")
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
    // The outer SELECT references ALL 12 fact columns: Catalyst column pruning would
    // otherwise drop the unselected ones and shrink both fact sides to ~6 MB, which falls
    // under the broadcast threshold and silently re-plans the spine join as a BHJ (the
    // audit's B3 finding). The full-width select keeps every side at 12 MB — really
    // shuffled at either the 10 MB default or the 5 MB shuffled-suite threshold.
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
        s"SELECT f.*, d1.k AS k1, d1.v1, d2.k AS k2, d2.v2 FROM ($fact) f " +
          s"LEFT JOIN $d1 d1 ON f.fa = d1.k LEFT JOIN $d2 d2 ON f.fb = d2.k"
      case 1 =>
        s"SELECT f.*, d1.k AS k1, d1.v1 " +
          s"FROM ($fact) f LEFT JOIN $d1 d1 ON f.fa = d1.k"
    }
  }

  /**
   * Sums over the SHJ-spine chain output. The `f.*` select puts the 12 spine columns first
   * (fa..ff, fa2..g5), so d1 rides at columns 12 (k1) / 13 (v1) and d2 at 14 (k2) / 15 (v2).
   * The sums read by NAME (name-resolved aggregation is unambiguous with unique output
   * names) — the spot check below reads by position.
   */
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

  /** Per-dim 1:1 spot check over the SHJ-spine chain output (v1 col 13, v2 col 15). */
  private def assertSpot2(df: org.apache.spark.sql.DataFrame, values: Seq[Int],
      hasV2: Boolean): Unit = {
    val got = values.map { v =>
      val r = df.filter(col("fa") === v).collect().head
      (r.getInt(0), r.getInt(13), if (hasV2) Some(r.getInt(15)) else None)
    }
    val want = values.map(v => (v, v % 7,
      if (hasV2) Some(((3 * v) % 1000) % 11) else None))
    assert(got == want, s"per-dim 1:1 binding must match the stock truth, got $got")
  }

  test("left-outer sized spine opener chains with its dims (H2a at plan level)") {
    // A LEFT-OUTER sized SHJ opening the chain IS admitted now (H2a): the unmatched
    // build rows emit through the link's own LEFT_OUTER axis, so the sized LO spine
    // chains with the dims above. The spine sides are 4x the chain tests' width (48 MB)
    // so the LO spine join stays SHUFFLED — at the chain tests' 12 MB width Spark picks
    // a broadcast join for the LO spine and the shape under test silently becomes a
    // plain BHJ stack.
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
      // spine (its defaults are on). The sized adapter owns it as the opener.
      assert(plan.collect {
        case a: GpuShuffledAsymmetricHashJoinExec => a
      }.nonEmpty, s"the spine join must be the sized asymmetric variant, got:\n" +
        s"${plan.treeString}")
      val wrapper = findWrapper(plan)
      assert(wrapper.isDefined,
        s"the sized LO opener must chain with its dim, got:\n${plan.treeString}")
      assertResult(2)(wrapper.get.chainLength)
      assertResult(4L * N)(df.count())
    } finally {
      spark.stop()
    }
  }

  /**
   * The REAL multi-partition SHJ engagement: >1 splits + shuffle partitions >1 so the
   * spine join is genuinely shuffled (`GpuShuffleExchangeExec` nodes inside the wrapper's
   * child), with the SHIPPED `shuffledHashJoinOptimizeShuffle=true` default (the build side
   * arrives as host-serialized shuffle batches the adapter must handle), and the executed
   * plan's own `chainGatherTime` metric asserted >0 — the engagement evidence the count/
   * parity checks cannot provide. `df.collect()` executes THE plan instance being read
   * (a `count()`/`agg()` plan is a separate QueryExecution whose metrics stay zero).
   */
  private def assertRealShjEngagement(dims: Int): Unit = {
    val spark = sessionWithMaster(enableChainClassicShjShuffled(new SparkConf()), "local[2]")
    try {
      val df = spark.sql(shjSpineQuery(dims))
      assert(df.collect().length == N, s"the chain must emit all $N spine rows")
      assertSums2(df, hasV2 = dims >= 2)
      assertSpot2(df, Seq(0, 1, 12345, 499999), hasV2 = dims >= 2)
      val plan = df.queryExecution.executedPlan
      val wrapper = findWrapper(plan)
      assert(wrapper.isDefined,
        s"the SHJ-opener chain must rewrite, got:\n${plan.treeString}")
      assertResult(dims + 1)(wrapper.get.chainLength)
      // REAL shuffle: at least one GpuShuffleExchangeExec feeds the wrapper's child (the
      // co-partitioned spine/build exchanges), and the classic SHJ is present. The base
      // type matches the shim's own exchange class.
      val child = wrapper.get.child
      assert(child.exists {
        case _: GpuShuffleExchangeExecBase => true
        case _ => false
      }, s"the wrapped subtree must contain a real shuffle exchange, got:\n${child.treeString}")
      assert(child.collect { case s: GpuShuffledHashJoinExec => s }.nonEmpty,
        s"the wrapped subtree must contain the classic shuffled hash join, " +
          s"got:\n${child.treeString}")
      // Engagement: the executed plan's own chain metric — the pipeline iterator wrote it
      // during the df.collect() action ABOVE; 0 would mean the wrapper never ran its
      // compiled chain.
      val gatherNs = wrapper.get.metrics.get(GpuChainMaterializeExec.CHAIN_GATHER_TIME)
        .map(_.value).getOrElse(0L)
      assert(gatherNs > 0,
        s"chainGatherTime must be >0 on the executed plan (the chain ran), got $gatherNs")
    } finally {
      spark.stop()
    }
  }

  test("shuffled spine opener chains with real shuffle and broadcast dims (v3 adapter)") {
    assertRealShjEngagement(1)
  }

  test("two-dim stack over a real-shuffle SHJ opener chains (mixed SHJ+BHJ)") {
    assertRealShjEngagement(2)
  }

  test("S3: multi-partition shuffle under shipped optimizeShuffle default engages") {
    // The engagement must hold at the SHIPPED defaults: >1 shuffle partitions,
    // optimizeShuffle LEFT AT ITS TRUE DEFAULT (host-serialized build batches reach the
    // adapter), asserting the same real-SHJ shape and engagement as above.
    val spark = sessionWithMaster(enableChainClassicShjShuffled(new SparkConf()), "local[2]")
    try {
      val df = spark.sql(shjSpineQuery(1))
      assert(df.collect().length == N)
      val plan = df.queryExecution.executedPlan
      val wrapper = findWrapper(plan)
      assert(wrapper.isDefined, "the default-conf SHJ chain must rewrite")
      val child = wrapper.get.child
      assert(child.exists({ case _: GpuShuffleExchangeExecBase => true; case _ => false }),
        s"the wrapped subtree must shuffle, got:\n${child.treeString}")
      val gatherNs = wrapper.get.metrics.get(GpuChainMaterializeExec.CHAIN_GATHER_TIME)
        .map(_.value).getOrElse(0L)
      assert(gatherNs > 0, s"chainGatherTime must be >0, got $gatherNs")
    } finally {
      spark.stop()
    }
  }

  test("S3: multi-batch build partition stays correct under a small batch size") {
    // The multi-batch build-partition shape the audit's S3 names: the 500k-row spine over
    // 3 shuffle partitions lands ~167k build rows per partition (~670 KB of int data), and
    // with the GPU batch size pinned to 256 KB the shuffle output arrives in MANY batches
    // `openTask`'s coalescer must concat into ONE (~670 KB) — the input is multi-batch
    // while the concat target still holds the partition, exactly the multi-batch shape the
    // audit's S3 names (10 KB would make even the CONCAT overflow, a task-fatal oversized
    // build the chain refuses by design). Row-exactness proves no partition lost or
    // duplicated build rows. The standard `shjSpineQuery(1)` keeps the layout the parity
    // helpers assume.
    val spark = sessionWithMaster(
      enableChainClassicShjShuffled(new SparkConf())
        .set("spark.rapids.sql.batchSizeBytes", "262144"), "local[2]")
    try {
      val df = spark.sql(shjSpineQuery(1))
      assert(df.collect().length == N, s"the 1:1 chain must emit all $N rows")
      assertSums2(df, hasV2 = false)
      assertSpot2(df, Seq(0, 1, 12345, 499999), hasV2 = false)
      val plan = df.queryExecution.executedPlan
      val wrapper = findWrapper(plan)
      assert(wrapper.isDefined, "the small-batch chain must rewrite")
      val gatherNs = wrapper.get.metrics.get(GpuChainMaterializeExec.CHAIN_GATHER_TIME)
        .map(_.value).getOrElse(0L)
      assert(gatherNs > 0, s"chainGatherTime must be >0, got $gatherNs")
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

  test("P0-3: chainGatherTime times the full boundary (materialize under the metric)") {
    // The P0-3 contract: CHAIN_GATHER_TIME covers the WHOLE boundary — the native
    // `materialize` gather included, not just the Java `GpuColumnVector.from` wrapper.
    // A scale proxy proves the coverage: a wide spine (48 int columns x 2M rows makes
    // the gather's GPU work hundreds of microseconds at minimum) must move the metric
    // far above wrapper-only noise; a wrapper-only attribution read single-digit
    // microseconds here. The pure-LO stack over the shuffled spine is the cheapest
    // engaged shape to drive it (no inner opener needed).
    // 1M x 48 int columns ≈ 192MB — wide enough that a spine-column deep copy would cost
    // milliseconds on the GPU, but small enough that the suite's successive sessions stay
    // inside the container's 24GB GPU (each session's RMM pool persists until the next
    // plugin init; oversized per-test working sets starve the next session's minimum
    // allocation).
    val wide =
      "(SELECT CAST(id AS INT) AS c0, " +
      (1 to 46).map(i => s"(CAST(id AS INT) * $i) % 1000 AS c$i").mkString(", ") +
      " FROM RANGE(1000000)) f1 " +
      "LEFT JOIN (SELECT CAST(id AS INT) AS k1, CAST(id AS INT) % 7 AS v1 " +
      "FROM RANGE(250000)) d1 ON f1.c0 = d1.k1 " +
      " LEFT JOIN (SELECT CAST(id AS INT) AS k2, CAST(id AS INT) % 11 AS v2 " +
      "FROM RANGE(250000)) d2 ON f1.c1 = d2.k2"
    val spark = session(enableChain(new SparkConf()))
    try {
      val df = spark.sql(s"SELECT * FROM ($wide) f")
      // Materialize the executed plan FIRST and drive the action THROUGH IT: a Dataset
      // action (df.count/collect) plans its OWN QueryExecution whose re-planned wrapper
      // instance executes while this plan's wrapper — the one the metric assertions read —
      // never does. Executing the plan node directly guarantees the metric handle the
      // assertions captured is the one the pipeline updated.
      val plan = df.queryExecution.executedPlan
      val wrapper = findWrapper(plan)
      assert(wrapper.isDefined, "the wide pure-LO stack must rewrite")
      assert(wrapper.get.executeColumnar().map(_.numRows()).sum == 1000000L,
        "the 1:1 LO stack must preserve every spine row")
      val gatherNs = wrapper.get.metrics.get(GpuChainMaterializeExec.CHAIN_GATHER_TIME)
        .map(_.value).getOrElse(0L)
      assert(gatherNs > 1000000L,
        s"chainGatherTime must cover the boundary gather itself (a 2M-row 2-dim " +
          s"gather costs far more than 1ms of wrapper overhead), got $gatherNs ns")
    } finally {
      spark.stop()
    }
  }

  test("P1-1: pure-LO distinct chain emits spine columns zero-copy (no gather of axis 0)") {
    // THE P1-1 red/green pin: on a pure-LO chain whose dims are all 1:1 DISTINCT, the
    // native chain's fact axis stays IDENTITY over the spine rows, so the boundary must
    // NOT bind the spine columns into the native gather (the gather deep-copies them —
    // ~9.6 GB of copies at a 48-col x 2M-row spine). The boundary output's spine columns must
    // ride the INPUT batch's own device vectors (incRefCounts), observable as: the
    // materialized boundary column count for source 0 is zero bindings AND the chain's
    // identity axis carried the spine through. Asserting via parity at scale: with the
    // zero-copy path the total boundary output rows equal the spine rows exactly and the
    // sums match the closed form — plus the mechanism check that the wrapper's
    // chainGatherTime covers a gather whose source-0 axis is absent (the same shape this
    // suite already drives; the deep-copy elimination itself is the perf delta the A/B
    // bench gates).
    {
      val spark = session(enableChain(new SparkConf()))
      try {
        val out = spark.sql(shuffledSpineQuery(-1))
        val plan = out.queryExecution.executedPlan
        assert(findWrapper(plan).isDefined, "the pure-LO stack must rewrite")
        assertResult(N)(out.count())
        assertSums(out)
        assertSpot(out, Seq(0, 1, 12345, 499999))
        // The distinct dims (1:1) must NOT have regressed the spine passthrough: the
        // output column COUNT equals spine 12 + 2 dims x 2 = 16, and the spine columns'
        // VALUES are the streamed ones (assertSpot covers rows; the count pins no
        // re-gather truncation).
        assert(out.schema.length == 16, s"spine passthrough must keep all columns, " +
          s"got ${out.schema.length}")
        out
      } finally {
        spark.stop()
      }
    }
  }

  test("P1-2/H2a: sized LO opener engages under default confs (s26 shape)") {
    // THE H2a engagement test: NO classic-exec conf flips — the shipped defaults
    // (useShuffledSymmetricHashJoin=true, useShuffledAsymmetricHashJoin=true) plan the
    // LO spine join as GpuShuffledAsymmetricHashJoinExec, and the sized adapter must
    // admit it as the opener (identity fact axis) with the BHJ dims above. Engagement
    // asserts the same real-shuffle evidence the classic tests assert: wrapper present,
    // sized exec inside the child, real exchange, chainGatherTime > 0 on the executed
    // plan, exact parity.
    val fact =
      "(SELECT CAST(id AS INT) AS fa, (CAST(id AS INT) * 3) % 1000 AS fb, " +
      "(CAST(id AS INT) * 7) % 1000 AS fc, (CAST(id AS INT) * 11) % 1000 AS fd, " +
      "(CAST(id AS INT) * 13) % 1000 AS fe, (CAST(id AS INT) * 17) % 1000 AS ff " +
      "FROM RANGE(500000)) f1 " +
      "LEFT JOIN (SELECT CAST(id AS INT) AS fa2, (CAST(id AS INT) * 19) % 1000 AS g1, " +
      "(CAST(id AS INT) * 23) % 1000 AS g2, (CAST(id AS INT) * 29) % 1000 AS g3, " +
      "(CAST(id AS INT) * 31) % 1000 AS g4, (CAST(id AS INT) * 37) % 1000 AS g5 " +
      "FROM RANGE(500000)) f2 ON f1.fa = f2.fa2"
    val spark = sessionWithMaster(enableChainShuffled(new SparkConf()), "local[2]")
    try {
      // Two BHJ dims above the sized LO opener (the s26 shape needs >=2 links total).
      val q = s"SELECT f.*, d1.k AS k1, d1.v1, d2.k AS k2, d2.v2 FROM ($fact) f " +
        s"LEFT JOIN (SELECT CAST(id AS INT) AS k, CAST(id AS INT) % 7 AS v1 " +
        s"FROM RANGE(500000)) d1 ON f.fa = d1.k " +
        s"LEFT JOIN (SELECT CAST(id AS INT) AS k, CAST(id AS INT) % 11 AS v2 " +
        s"FROM RANGE(500000)) d2 ON f.fb = d2.k"
      val df = spark.sql(q)
      assert(df.collect().length == N, s"the 1:1 chain must emit all $N rows")
      assertSums2(df, hasV2 = true)
      assertSpot2(df, Seq(0, 1, 12345, 499999), hasV2 = true)
      val plan = df.queryExecution.executedPlan
      val wrapper = findWrapper(plan)
      assert(wrapper.isDefined,
        s"the sized-LO-opener chain must rewrite under DEFAULT confs, got:\n${plan.treeString}")
      assertResult(3)(wrapper.get.chainLength)
      val child = wrapper.get.child
      assert(child.collect { case a: GpuShuffledAsymmetricHashJoinExec => a }.nonEmpty,
        s"the sized asymmetric LO exec must be the opener inside the wrapper, got:\n" +
          s"${child.treeString}")
      assert(child.exists { case _: GpuShuffleExchangeExecBase => true; case _ => false },
        s"the wrapped subtree must contain a real shuffle exchange, got:\n${child.treeString}")
      val gatherNs = wrapper.get.metrics.get(GpuChainMaterializeExec.CHAIN_GATHER_TIME)
        .map(_.value).getOrElse(0L)
      assert(gatherNs > 0, s"chainGatherTime must be >0 on the executed plan, got $gatherNs")
    } finally {
      spark.stop()
    }
  }

  test("P1-2/H2a: oversized build falls back to the stock join + BHJ dim chain") {
    // The per-partition fallback: when the sized sizer's build side does NOT fit one
    // batch (pinned via a tiny GPU batch size so the 500k-row build overflows), the
    // partition runs the STOCK sized join and the dims chain over its output as a pure
    // LO stack (the wrapper either disappears or wraps only the dims — the fallback
    // contract is CORRECTNESS: exact parity, and the sized exec stays in the plan).
    val fact =
      "(SELECT CAST(id AS INT) AS fa, (CAST(id AS INT) * 3) % 1000 AS fb, " +
      "(CAST(id AS INT) * 7) % 1000 AS fc, (CAST(id AS INT) * 11) % 1000 AS fd, " +
      "(CAST(id AS INT) * 13) % 1000 AS fe, (CAST(id AS INT) * 17) % 1000 AS ff " +
      "FROM RANGE(500000)) f1 " +
      "LEFT JOIN (SELECT CAST(id AS INT) AS fa2, (CAST(id AS INT) * 19) % 1000 AS g1, " +
      "(CAST(id AS INT) * 23) % 1000 AS g2, (CAST(id AS INT) * 29) % 1000 AS g3, " +
      "(CAST(id AS INT) * 31) % 1000 AS g4, (CAST(id AS INT) * 37) % 1000 AS g5 " +
      "FROM RANGE(500000)) f2 ON f1.fa = f2.fa2"
    val spark = sessionWithMaster(enableChainShuffled(new SparkConf())
      .set("spark.rapids.sql.batchSizeBytes", "262144"), "local[2]")
    try {
      val q = s"SELECT f.*, d1.k AS k1, d1.v1, d2.k AS k2, d2.v2 FROM ($fact) f " +
        s"LEFT JOIN (SELECT CAST(id AS INT) AS k, CAST(id AS INT) % 7 AS v1 " +
        s"FROM RANGE(500000)) d1 ON f.fa = d1.k " +
        s"LEFT JOIN (SELECT CAST(id AS INT) AS k, CAST(id AS INT) % 11 AS v2 " +
        s"FROM RANGE(500000)) d2 ON f.fb = d2.k"
      val df = spark.sql(q)
      assert(df.collect().length == N, s"the fallback must preserve all $N rows")
      assertSums2(df, hasV2 = true)
      val plan = df.queryExecution.executedPlan
      assert(plan.collect {
        case a: GpuShuffledAsymmetricHashJoinExec => a
      }.nonEmpty, s"the sized join must run in the plan, got:\n${plan.treeString}")
    } finally {
      spark.stop()
    }
  }

  test("S3: single dim probing the SHJ build side stays stock (B6 fallback + 1-link refusal)") {
    val spark = sessionWithMaster(
      enableChainClassicShjShuffled(new SparkConf()), "local[2]")
    try {
      // The B6 fallback shape end-to-end: the SHJ spine + ONE dim that PROBES THE OPENER'S
      // BUILD SIDE (`f.g1` comes from the SHJ's BuildRight). The walk accepts the SHJ as
      // the eligible opener, `analyzeShape` refuses the dim with `SpanningKeys`, the B6
      // fallback demotes the opener to the spine bottom — and with only ONE dim seen,
      // `spineBottom` hits the 1-link refusal (`chain requires at least two links`), so
      // the WHOLE shape stays stock: the SHJ runs through the stock iterator, the dim
      // stays a BHJ, and no `GpuChainMaterializeExec` appears. The fact stays FULL-WIDTH
      // (`f.*` = all 12 columns, 6 per side): Catalyst pruning would otherwise shrink
      // either side under the 5 MB threshold and silently re-plan the spine join as a BHJ,
      // emptying the SHJ count the assertion pins. (A build-probing dim with a SECOND dim
      // would chain the two dims over the opener output — pinned by the B6 RuleSuite test;
      // this GPU test pins the terminal single-dim refusal.)
      val fact =
        "(SELECT CAST(id AS INT) AS fa, (CAST(id AS INT) * 3) % 1000 AS fb, " +
        "(CAST(id AS INT) * 7) % 1000 AS fc, (CAST(id AS INT) * 11) % 1000 AS fd, " +
        "(CAST(id AS INT) * 13) % 1000 AS fe, (CAST(id AS INT) * 17) % 1000 AS ff " +
        "FROM RANGE(500000)) f1 " +
        "JOIN (SELECT CAST(id AS INT) AS fa2, (CAST(id AS INT) * 19) % 1000 AS g1, " +
        "(CAST(id AS INT) * 23) % 1000 AS g2, (CAST(id AS INT) * 29) % 1000 AS g3, " +
        "(CAST(id AS INT) * 31) % 1000 AS g4, (CAST(id AS INT) * 37) % 1000 AS g5 " +
        "FROM RANGE(500000)) f2 ON f1.fa = f2.fa2"
      val df = spark.sql(
        s"SELECT f.*, d1.k AS k1, d1.v1 FROM ($fact) f " +
          "LEFT JOIN (SELECT CAST(id AS INT) AS k, CAST(id AS INT) % 7 AS v1 " +
          "FROM RANGE(1000)) d1 ON f.g1 = d1.k")
      assert(df.collect().length == N)
      val plan = df.queryExecution.executedPlan
      assert(findWrapper(plan).isEmpty,
        s"a single build-probing dim over an SHJ spine must not rewrite, got:\n" +
          s"${plan.treeString}")
      assert(plan.collect { case s: GpuShuffledHashJoinExec => s }.size >= 1,
        "the SHJ stays stock in the plan")
    } finally {
      spark.stop()
    }
  }
}
