#!/usr/bin/env python3
"""job-58-shape flag-off vs flag-on Spark A/B runner (PLAN-v2 S4).

Runs the 13-join job-58 analog (join/stage map in job58_gen.py) once per
(stage, arm, rep) — arms INTERLEAVED (off,on per rep) so clock/thermal drift hits
both arms alike, preceded by one unmeasured warmup sweep per arm (plan compile +
JIT costs land in the warmup, never in a rep). The session conf is not trusted to
be runtime-mutable: EACH ARM RUNS IN ITS OWN `SparkSession.newSession()` with the
flag set statically at session creation (views are session-scoped and re-registered).

Materialization: every stage runs as `SELECT COUNT(*) c, SUM(hash(cols...)) h FROM
(<stage query>)` — the count/hash aggregate stays ON the GPU plan (no row bridge,
which would add an arm-neutral constant large enough to drown the join signal);
the (count, hash-sum) pair is a per-stage row-multiset parity fingerprint over the
deterministic integer tables (order-independent; the exact-output guarantees come
from the GPU suites at small scale — this is the volume-parity signal).

Engagement: the chain hook (GpuTransitionOverrides) is registered PER SESSION and
reads THAT session's SQLConf at plan time, so every arm-conf — the chain flag,
AQE off, SMJ preference, shuffle partitions, explain/metrics level — is set
statically on the arm session itself right after `newSession()`; nothing is
flipped between reps. The TIMED DataFrame's final executedPlan is gated per rep
(`GATE` lines): the on arm must carry `GpuChainMaterialize(links>=2)` for
s21/s26/s42 with `chainGatherTime > 0` (a DEBUG-level metric, live under
`spark.cudf.sql.metrics.level=DEBUG`), the off arm must carry no wrapper — any
miss raises and the run dies loudly (no silent stock numbers).

Ladder per PLAN.md:199-222: smoke (scale arg) -> rung (a) spill headroom ->
(b) 1/2 scale -> (c) 1/4 scale; a non-1x result is TITLED in the report and
OOM-rung numbers are never extrapolated. Run this runner once per rung/scale.

Usage (via the dispatcher):
  cudf-spark run --app=bench/job58_run.py --spark-version=355 \
    --spark-conf=spark.sql.adaptive.enabled=false \
    --spark-conf=spark.sql.shuffle.partitions=16 \
    --spark-conf=job58.data=/workspace/join-chain-bench/data \
    --spark-conf=job58.scale=0.03125 \
    --spark-conf=job58.reps=5
  # rung (a) adds, e.g.: --spark-conf=spark.cudf.sql.batchSizeBytes=256m \
  #                      --spark-conf=spark.sql.shuffle.partitions=64
"""
import json
import os
import re
import sys
import time
from fractions import Fraction

from pyspark.sql import SparkSession

DIMS = ["d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8"]

# Stages whose top join is a dim broadcast lookup: the only stages the chain rule
# may rewrite (s54's INNER top is refused by design, s2 has no joins).
CHAIN_REQUIRED = ("s21", "s26", "s42")

# Conf recipe every timed arm session gets at creation. shuffle.partitions=16
# cuts the 200-partition shuffle overhead that dominated the 1/32-scale walls;
# explain=NONE kills driver plan logging; metrics.level=DEBUG keeps the
# chainGatherTime engagement metric live (it is a DEBUG-level metric).
ARM_CONFS = [
    ("spark.cudf.sql.operatorChainSelection.enabled", None),  # arm-specific
    ("spark.sql.adaptive.enabled", "false"),
    ("spark.sql.join.preferSortMergeJoin", "false"),
    ("spark.sql.shuffle.partitions", "16"),
    ("spark.cudf.sql.explain", "NONE"),
    ("spark.cudf.sql.metrics.level", "DEBUG"),
]


def stage_queries():
    """{stage: (stage query, [projection columns for the hash fingerprint])}.

    Stage shapes mirror the job-58 eventlog analysis (docs/step4b-spark-impl-plan.md):
    s21 BHJ-inner + 1 BHJ dim; s26 shuffled-LO spine + 2 BHJ dims; s42 shuffled-LO
    spine + 4 BHJ dims; s54 shuffled-sym-INNER spine + 2 BHJ dims + 26-key agg.
    The shuffled openings are NOT chain links (BHJ-only adapter registry) — they stay
    stock and stream the spine, exactly the production shape.
    """
    s21_cols = ["k1a", "k2a", "p1", "p2", "dim_id", "a1", "d2id", "a2"]
    s26_cols = ["k3a", "k4a", "k5a", "p3", "p4", "d3id", "d3a1", "d4id", "d4a1",
                "d5id", "d5a2"]
    s42_cols = ["k6a", "k7a", "k8a", "k7b", "k8b", "p5", "p6", "d6id", "d6a3", "d7id",
                "d7a1", "d8id", "d8a1", "d7bid", "d7b", "d8bid", "d8b"]
    s54_cols = ["g%d" % i for i in range(26)] + ["s5", "s6", "s7", "c"]
    # Every spine-path join-output column is referenced (join keys d1.dim_id/d2.dim_id
    # included): Catalyst column pruning would otherwise insert a GpuProject BETWEEN the
    # chained joins, an interior node the chain adapter refuses (the suite documents the
    # same contract at OperatorChainExecGpuSuite). The fingerprint sums hash() over the
    # FULL projection, so parity still holds across arms.
    s21 = ("SELECT fact.k1a, fact.k2a, fact.p1, fact.p2, d1.dim_id, d1.a1, "
           "d2.dim_id AS d2id, d2.a2 FROM fact "
           "JOIN d1 ON fact.k1a = d1.dim_id LEFT JOIN d2 ON fact.k2a = d2.dim_id")
    s26 = ("SELECT fact.k3a, fact.k4a, fact.k5a, fact.p3, fact.p4, "
           "d3.dim_id AS d3id, d3.a1 AS d3a1, d4.dim_id AS d4id, d4.a1 AS d4a1, "
           "d5.dim_id AS d5id, d5.a2 AS d5a2 "
           "FROM fact LEFT JOIN d3 ON fact.k3a = d3.dim_id "
           "LEFT JOIN d4 ON fact.k4a = d4.dim_id LEFT JOIN d5 ON fact.k5a = d5.dim_id")
    s42 = ("SELECT fact.k6a, fact.k7a, fact.k8a, fact.k7b, fact.k8b, fact.p5, fact.p6, "
           "d6.dim_id AS d6id, d6.a3 AS d6a3, d7.dim_id AS d7id, d7.a1 AS d7a1, "
           "d8.dim_id AS d8id, d8.a1 AS d8a1, "
           "d7b.dim_id AS d7bid, d7b.a2 AS d7b, d8b.dim_id AS d8bid, d8b.a2 AS d8b "
           "FROM fact LEFT JOIN d6 ON fact.k6a = d6.dim_id "
           "LEFT JOIN d7 ON fact.k7a = d7.dim_id LEFT JOIN d8 ON fact.k8a = d8.dim_id "
           "LEFT JOIN d7 d7b ON fact.k7b = d7b.dim_id LEFT JOIN d8 d8b ON fact.k8b = d8b.dim_id")
    # The 26 grouping keys come ONLY from the joined sources (d6/d2/d1 attrs + fact
    # keys/payloads) — mirroring the job's agg keyed on join-produced dim attributes.
    s54 = ("SELECT d6.a1 AS g0, d6.a2 AS g1, d6.a3 AS g2, d2.a1 AS g3, d2.a2 AS g4, "
           "d2.a3 AS g5, d1.a1 AS g6, d1.a2 AS g7, d1.a3 AS g8, fact.k4a AS g9, "
           "fact.k5a AS g10, fact.k2b AS g11, fact.k1b AS g12, (fact.k3a % 1024) AS g13, "
           "(fact.k6b % 1024) AS g14, (fact.k1a % 1024) AS g15, (fact.k7a % 1024) AS g16, "
           "(fact.k8a % 1024) AS g17, (fact.k2a % 1024) AS g18, (fact.p1 % 100) AS g19, "
           "(fact.p2 % 100) AS g20, (fact.p4 % 100) AS g21, (fact.p5 % 1024) AS g22, "
           "(fact.k6a % 1024) AS g23, (fact.p6 % 1024) AS g24, (fact.p3 % 100) AS g25, "
           "SUM(fact.p5) AS s5, SUM(fact.p6) AS s6, SUM(fact.p7) AS s7, COUNT(*) AS c "
           "FROM fact LEFT JOIN d6 ON fact.k6b = d6.dim_id "
           "LEFT JOIN d2 ON fact.k2b = d2.dim_id LEFT JOIN d1 ON fact.k1b = d1.dim_id "
           "GROUP BY d6.a1, d6.a2, d6.a3, d2.a1, d2.a2, d2.a3, d1.a1, d1.a2, d1.a3, "
           "fact.k4a, fact.k5a, fact.k2b, fact.k1b, fact.k3a % 1024, fact.k6b % 1024, "
           "fact.k1a % 1024, fact.k7a % 1024, fact.k8a % 1024, fact.k2a % 1024, "
           "fact.p1 % 100, fact.p2 % 100, fact.p4 % 100, fact.p5 % 1024, "
           "fact.k6a % 1024, fact.p6 % 1024, fact.p3 % 100")
    s2 = ("SELECT SUM(p5) AS x5, SUM(p6) AS x6, SUM(p7) AS x7, "
          "AVG(p8) AS x8, AVG(p9) AS x9 FROM fact")
    return {
        "s2": (s2, ["x5", "x6", "x7", "x8", "x9"]),  # control: no join; identical arms
        "s21": (s21, s21_cols),
        "s26": (s26, s26_cols),
        "s42": (s42, s42_cols),
        "s54": (s54, s54_cols),
    }


def materialize_sql(stage_sql, cols):
    """Wrap a stage query in a GPU-side count + hash-sum fingerprint."""
    col_list = ", ".join(cols)
    return f"SELECT COUNT(*) AS c, SUM(hash({col_list})) AS h FROM ({stage_sql})"


def engagement_check(spark, stages, arm):
    """Per-stage engagement probe: for each stage query, print whether the FINAL
    executedPlan carries the chain wrapper (GpuChainMaterialize), BHJ dim-lookup
    links, or a stock SMJ. Runs ONE plan compile per stage (no data pass). The
    dispatcher's explain dump shows the PRE-hook plan - the wrapper is inserted at
    the GpuTransitionOverrides hook, AFTER that dump, so it can never appear there;
    executedPlan is the only authoritative engagement surface."""
    queries = stage_queries()
    for s in stages:
        sql, cols = queries[s]
        df = spark.sql(materialize_sql(sql, cols))
        txt = df._jdf.queryExecution().executedPlan().toString()
        wrapped = "GpuChainMaterialize" in txt
        smj = "SortMergeJoin" in txt
        bhj = "GpuBroadcastHashJoin" in txt
        # Pre-rep engagement contract on the arm session itself: chain-eligible
        # stages must show the wrapper here exactly as the timed gate will demand.
        if arm == "on" and s in CHAIN_REQUIRED and not wrapped:
            raise RuntimeError(
                f"ENGAGEMENT-FAIL {s} arm=on pre-rep: no wrapper on the arm session "
                "(stock-timed run — aborting, no silent stock numbers)")
        if arm == "off" and s in CHAIN_REQUIRED and wrapped:
            raise RuntimeError(
                f"ENGAGEMENT-FAIL {s} arm=off pre-rep: wrapper present")
        print(f"ENGAGE {s}: wrapper={wrapped} smj={smj} bhj={bhj}")


def register_views(spark, data, scale):
    """Register the fact + dim temp views on this session (session-scoped)."""
    root = f"{data}/scale_{scale}"
    fact = spark.read.parquet(f"{root}/fact")
    fact.createOrReplaceTempView("fact")
    for n in DIMS:
        spark.read.parquet(f"{root}/{n}").createOrReplaceTempView(n)


def walk_chain_node(spark, plan):
    """BFS the executed plan for the GpuChainMaterialize node; None when absent."""
    stack = [plan]
    while stack:
        node = stack.pop()
        if "GpuChainMaterialize" in node.nodeName():
            return node
        kids = spark._jvm.scala.collection.JavaConverters \
            .seqAsJavaListConverter(node.children()).asJava()
        stack.extend(kids)
    return None


def chain_gate(spark, df, stage, arm):
    """Hard engagement gate on the TIMED DataFrame's FINAL executed plan.

    on arm: the wrapper must be present with links>=2 for the chain-eligible
    stages and its chainGatherTime must be > 0 — a stock-timed run can never
    pass. off arm: the wrapper must be absent. Any failure raises, killing the
    run loudly (no silent stock numbers). Returns the gate record for the
    result JSON."""
    plan = df._jdf.queryExecution().executedPlan()
    node = walk_chain_node(spark, plan)
    wrapped = node is not None
    links = gather_ns = out_batches = None
    if wrapped:
        m = re.search(r"links=(\d+)", node.simpleString(200))
        links = int(m.group(1)) if m else None
        jmap = spark._jvm.scala.collection.JavaConverters \
            .mapAsJavaMapConverter(node.metrics()).asJava()
        gather = jmap.get("chainGatherTime")
        batches = jmap.get("numOutputBatches")
        if gather is not None:
            gather_ns = gather.value()
        if batches is not None:
            out_batches = batches.value()
    if arm == "on" and stage in CHAIN_REQUIRED:
        if not wrapped or not links or links < 2:
            raise RuntimeError(
                f"ENGAGEMENT-FAIL {stage} arm=on: wrapper={wrapped} links={links} "
                "(stock-timed run — aborting, no silent stock numbers)")
        if not gather_ns:
            raise RuntimeError(
                f"ENGAGEMENT-FAIL {stage} arm=on: chainGatherTime={gather_ns} "
                f"numOutputBatches={out_batches} (metric must be > 0)")
    if arm == "off" and stage in CHAIN_REQUIRED and wrapped:
        raise RuntimeError(
            f"ENGAGEMENT-FAIL {stage} arm=off: wrapper present (flag-off must be stock)")
    print(f"GATE {stage} arm={arm}: wrapper={wrapped} links={links} "
          f"chainGatherTime={gather_ns} numOutputBatches={out_batches}")
    return {"wrapper": wrapped, "links": links,
            "chainGatherTimeNs": gather_ns, "numOutputBatches": out_batches}


def run_session(spark, data, scale, stages, reps, arm):
    """One arm's measured loop. Returns {stage: [(wall, count, hash, gate) per rep]}.

    ALL hook-facing confs (chain flag, AQE off, SMJ preference, shuffle
    partitions, explain/metrics level) were set statically on THIS arm session
    at creation — the per-session GpuTransitionOverrides reads that same
    session's SQLConf at plan time, so nothing is flipped between reps.
    """
    register_views(spark, data, scale)
    queries = stage_queries()
    out = {s: [] for s in stages}
    for _ in range(reps):
        for s in stages:
            sql, cols = queries[s]
            t0 = time.perf_counter()
            df = spark.sql(materialize_sql(sql, cols))
            row = df.collect()[0]
            dt = time.perf_counter() - t0
            gate = chain_gate(spark, df, s, arm)
            out[s].append((round(dt, 3), row["c"], row["h"], gate))
    return out


def diag():
    """Engagement diagnostic: conf values + s21 FINAL executed plan (wrapper check).

    The dispatcher's explain output shows the plan BEFORE the transition overrides
    finish — the chain wrapper is inserted at
    GpuTransitionOverrides hook time, after every other pass, so it can never appear
    there. The FINAL `executedPlan` is what actually runs and is authoritative for
    engagement. Refusal reasons from OperatorChainRule log at DEBUG.
    """
    spark = SparkSession.builder.appName("job58-diag").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    # OperatorChainRule refusal reasons log at DEBUG - surface them for the diagnosis.
    logger = spark._jvm.org.apache.log4j.LogManager.getLogger(
        "com.nvidia.spark.rapids.chain.OperatorChainRule")
    logger.setLevel(spark._jvm.org.apache.log4j.Level.DEBUG)
    conf_names = ("spark.cudf.sql.operatorChainSelection.enabled",
                  "spark.sql.adaptive.enabled",
                  "spark.sql.shuffle.partitions",
                  "spark.sql.join.preferSortMergeJoin",
                  "spark.cudf.sql.join.useShuffledSymmetricHashJoin",
                  "spark.cudf.sql.shuffledHashJoin.optimizeShuffle",
                  "spark.cudf.sql.enabled")
    data = os.environ.get("JOB58_DATA", "/workspace/join-chain-bench/data")
    scale = os.environ.get("JOB58_SCALE", "0.03125")
    register_views(spark, data, scale)
    for name in conf_names:
        try:
            print(f"DIAG-CONF {name}={spark.conf.get(name)}")
        except Exception:  # noqa: BLE001 - unset conf key surfaces here
            print(f"DIAG-CONF {name}=<unset>")
    sql, cols = stage_queries()["s21"]
    spark.conf.set("spark.cudf.sql.operatorChainSelection.enabled", "true")
    spark.conf.set("spark.sql.adaptive.enabled", "false")
    df = spark.sql(materialize_sql(sql, cols))
    txt = df._jdf.queryExecution().executedPlan().toString()
    # Executed-plan node names differ from Scala class names: the wrapper prints
    # `GpuChainMaterialize(links=N)`, joins print `GpuBroadcastHashJoin`/`GpuShuffled*`.
    print(f"DIAG-PLAN-ON has_wrapper={'GpuChainMaterialize' in txt} "
          f"has_bhj={'GpuBroadcastHashJoin' in txt} "
          f"has_asym={'GpuShuffledAsymmetric' in txt} "
          f"has_sym={'GpuShuffledSymmetric' in txt}")
    print(txt)


def main(argv):
    data = argv.get("job58.data", "/workspace/join-chain-bench/data")
    scale = argv.get("job58.scale", "0.03125")
    stages = [s for s in argv.get("job58.stage", "s2,s21,s26,s42,s54").split(",") if s]
    reps = int(argv.get("job58.reps", "5"))
    budget_s = float(argv.get("job58.budget_s", "270"))
    frac = Fraction(scale).limit_denominator(64)
    print(f"RUN-SCALE scale={scale} fraction={frac.numerator}/{frac.denominator} "
          f"reps={reps} budget_s={budget_s}")
    base = SparkSession.builder.appName("job58-ab").getOrCreate()
    base.sparkContext.setLogLevel("WARN")
    results = {"off": {}, "on": {}}
    # ONE session per arm for the WHOLE run: `SparkSession.stop()` on a child session
    # tears down the shared SparkContext (there is no per-session stop), so per-arm
    # sessions are created ONCE and never stopped; each run_session call re-registers
    # the temp views (session-scoped) on its own arm session.
    # An arm session's SQLConf starts from SparkContext.conf (the dispatcher's
    # properties file pins AQE=true there) and IGNORES base-session runtime sets, so
    # each arm gets its full static conf recipe here — the per-session
    # GpuTransitionOverrides reads THAT session's SQLConf at plan time. The chain flag
    # differs per arm; everything else is identical so the arms differ ONLY in the
    # feature flag.
    arms = {}
    for flag in (False, True):
        arm = "on" if flag else "off"
        arms[arm] = base.newSession()
        for name, val in ARM_CONFS:
            if val is not None:
                arms[arm].conf.set(name, val)
        arms[arm].conf.set(ARM_CONFS[0][0], "true" if flag else "false")
        # Ladder rung (a): optional spill-headroom / shuffle-partitions knobs, passed
        # as raw-tail app args (job58.conf.<name>=<value>) — any Spark/Rapids conf,
        # applied to the TIMED arm sessions (the only sessions that plan queries).
        for k, v in argv.items():
            if k.startswith("job58.conf."):
                name = k[len("job58.conf."):]
                arms[arm].conf.set(name, v)
                print(f"RUNG-CONF arm={arm} {name}={v}")
        register_views(arms[arm], data, scale)
        engagement_check(arms[arm], stages, arm)
        for name, _ in ARM_CONFS:
            print(f"CONF {arm} {name}={arms[arm].conf.get(name)}")
    # Warmup sweep (unmeasured): one full pass per arm so plan compile + JIT land
    # here; the gate runs here too, so a disengaged config dies before any rep.
    # NOT stored in `results` — the measured reps own indices 0..reps-1 per stage.
    for arm in ("off", "on"):
        arm_out = run_session(arms[arm], data, scale, stages, 1, arm)
        print(f"WARMUP ARM {arm}: " + "; ".join(
            f"{s}={arm_out[s][0][0]}s c={arm_out[s][0][1]} h={arm_out[s][0][2]}"
            for s in stages))
    # Interleaved measured reps: per rep, flag-off arm then flag-on arm; per-rep
    # fingerprint parity is asserted on the spot (off vs on, same stage, same rep).
    # RUN BUDGET: the whole main() must finish < 5 min (user directive 2026-12-14);
    # a rep boundary past the budget aborts loudly instead of silently overrunning.
    for rep in range(reps):
        for arm in ("off", "on"):
            arm_out = run_session(arms[arm], data, scale, stages, 1, arm)
            for s in stages:
                results[arm].setdefault(s, []).extend(arm_out[s])
            print(f"REP {rep} ARM {arm}: " + "; ".join(
                f"{s}={arm_out[s][0][0]}s c={arm_out[s][0][1]} h={arm_out[s][0][2]}"
                for s in stages))
            elapsed = time.perf_counter() - T_START[0]
            if elapsed > budget_s:
                raise RuntimeError(
                    f"BUDGET-FAIL {elapsed:.1f}s > {budget_s}s at rep {rep} arm {arm} "
                    "(user directive: every run <5 min; aborting a too-long run)")
            if arm == "on":
                for s in stages:
                    off_t = results["off"][s][rep]
                    on_t = results["on"][s][rep]
                    if (off_t[1], off_t[2]) != (on_t[1], on_t[2]):
                        raise RuntimeError(
                            f"PARITY-FAIL {s} rep {rep}: off=({off_t[1]},{off_t[2]}) "
                            f"on=({on_t[1]},{on_t[2]})")

    print(f"RUN-WALL total={time.perf_counter() - T_START[0]:.1f}s budget_s={budget_s}")
    print("=== RESULT BLOCK (machine-readable) ===")
    print(json.dumps({"scale": scale, "scale_fraction": f"{frac.numerator}/{frac.denominator}",
                      "reps": reps, "results": results}, indent=1))
    print("=== END RESULT BLOCK ===")


T_START = [time.perf_counter()]


def _argv_map():
    return dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)


if __name__ == "__main__":
    args = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    if args.get("job58.diag") == "1" or os.environ.get("JOB58_DIAG") == "1":
        diag()
    else:
        main(args)
