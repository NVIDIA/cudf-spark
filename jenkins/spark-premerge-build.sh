#!/bin/bash
#
# Copyright (c) 2020-2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

contains_shim() {
    local requested=$1 shim
    shift
    for shim in "$@"; do
        if [[ "$shim" == "$requested" ]]; then
            return 0
        fi
    done
    return 1
}

ensure_utf8_locale() {
    # Default premerge unit and integration tests to a UTF-8 locale unless the caller
    # explicitly pinned LC_ALL (e.g., LC_ALL=C for non-UTF-8 fallback tests).
    if [[ -z "${LC_ALL:-}" && "$(locale charmap 2>/dev/null || true)" != "UTF-8" ]]; then
        local candidate charmap
        for candidate in en_US.UTF-8 C.UTF-8 C.utf8; do
            if charmap=$(LC_ALL="$candidate" locale charmap 2>/dev/null) && [[ "$charmap" == "UTF-8" ]]; then
                export LC_ALL="$candidate"
                return 0
            fi
        done
        echo "ERROR: Set LC_ALL to an installed UTF-8 locale before running premerge tests." >&2
        return 1
    fi
}

run_non_utf8_regexp_tests() {
    local project="${1:-.}"
    local target_dir run_dir
    mkdir -p "$project/integration_tests/target"
    target_dir="$(cd "$project/integration_tests/target" && pwd -P)"
    while true; do
        run_dir="$(mktemp -p "$target_dir" -d "run_dir-regexp-no-unicode-$(date +%Y%m%d%H%M%S)-XXXX")"
        # Reject generated names that can trigger SPARK-44242.
        if [[ ! "${run_dir##*/}" =~ [xX][mM][xXsS] ]]; then
            break
        fi
        rmdir "$run_dir"
    done
    SPARK_HOME="${SPARK_HOME:?}" PYTHONPATH="${PYTHONPATH:-}" \
        LC_ALL=C RUN_DIR="$run_dir" TEST='' TESTS="regexp_no_unicode_test.py" RANDOM_SELECT='' \
        ./integration_tests/run_pyspark_from_build.sh
    python3 - "$run_dir" <<'PY'
import pathlib, sys, xml.etree.ElementTree as ET
reports = sorted(pathlib.Path(sys.argv[1]).glob("TEST-pytest-*.xml"))
if not reports:
    raise SystemExit("regexp_no_unicode_test.py produced no JUnit XML report")
cases = [tc for r in reports for tc in ET.parse(r).getroot().iter("testcase")]
executed = sum(tc.find("skipped") is None for tc in cases)
if not cases or executed != len(cases):
    raise SystemExit(
        f"Expected all regexp_no_unicode_test.py cases to execute under LC_ALL=C, "
        f"got {executed}/{len(cases)} executed"
    )
PY
}

run_unit_shim() {
    local mode=$1 shim=$2 project=${3:-.}
    local pom_args=()
    if [[ "$project" != "." ]]; then
        pom_args=(-f "$project/")
    fi
    case $mode in
        package)
            env -u SPARK_HOME $MVN "${pom_args[@]}" -U -B $MVN_URM_MIRROR -Dbuildver="$shim" \
                clean package $MVN_BUILD_ARGS -Dpytest.TEST_TAGS=''
            return
            ;;
        filecache) ;;
        *) echo "ERROR: unknown unit-test mode: $mode" >&2; return 1 ;;
    esac
    env -u SPARK_HOME $MVN "${pom_args[@]}" -U -B $MVN_URM_MIRROR -Dbuildver="$shim" \
        clean install $MVN_BUILD_ARGS -Dpytest.TEST_TAGS=''

    if [[ "$BUILD_TYPE" == ci_unit ]]; then
        # Both passes use the same XML filenames. Keep their evidence separate on the GPU worker.
        local target="$project/tests/target/spark$shim"
        mv "$target/surefire-reports" "$target/unit-reports"
    fi
    env -u SPARK_HOME SPARK_CONF=spark.rapids.filecache.enabled=true \
        $MVN "${pom_args[@]}" -B $MVN_URM_MIRROR -Dbuildver="$shim" test -rf tests $MVN_BUILD_ARGS \
        -Dpytest.TEST_TAGS='' -DwildcardSuites=org.apache.spark.sql.rapids.filecache.FileCacheIntegrationSuite
}

run_delta43_shim_tests() {
    local shim=$1 delta=$2
    local suites=org.apache.spark.sql.delta.rapids.DeltaRuntimeShimSuite
    if [[ "$shim" == 411 ]]; then
        suites+=,org.apache.spark.sql.delta.rapids.GpuDeletionVectorWriterSuite
        # Build against Delta 4.3.0 before testing the plugin with Delta 4.3.1.
        env -u SPARK_HOME \
            $MVN -f scala2.13/ -B $MVN_URM_MIRROR -pl tests -am -Dbuildver="$shim" -Pdelta43-tests \
            -DskipTests install $MVN_BUILD_ARGS -Dpytest.TEST_TAGS=''
    fi
    env -u SPARK_HOME \
        $MVN -f scala2.13/ -B $MVN_URM_MIRROR -pl tests -Dbuildver="$shim" -Pdelta43-tests \
        -Ddelta.test.version="$delta" test $MVN_BUILD_ARGS -Dpytest.TEST_TAGS='' \
        -Dtest=none -Dsurefire.failIfNoSpecifiedTests=false \
        -DwildcardSuites="$suites"
}

ci_unit() {
    local shim=${SPARK_SHIM:?Set SPARK_SHIM to one premerge unit-test shim}
    local project supported
    local shims=()
    case $SCALA_BINARY_VER in
        2.12) project=. ;;
        2.13) project=scala2.13 ;;
        *) echo "ERROR: unsupported Scala binary version: $SCALA_BINARY_VER" >&2; return 1 ;;
    esac
    # The GPU workflow selects the group; only verify that its shim exists for this Scala build.
    supported=$(python build/get_buildvers.py snap_and_no_snap "$project/pom.xml")
    IFS=', ' read -r -a shims <<< "$supported"
    if ! contains_shim "$shim" "${shims[@]}"; then
        echo "ERROR: Spark shim $shim is not supported by $project/pom.xml" >&2
        return 1
    fi
    run_unit_shim "${UNIT_TEST_MODE:?Set UNIT_TEST_MODE to package or filecache}" "$shim" "$project"
    if [[ "$project" == scala2.13 && "$shim" == 401 && "$UNIT_TEST_MODE" == filecache ]]; then
        # This lane owns both Delta checks. The 401 Delta and FileCache runs share a report directory.
        mv "$project/tests/target/spark401/surefire-reports" "$project/tests/target/spark401/filecache-reports"
        run_delta43_shim_tests 401 4.3.0
        run_delta43_shim_tests 411 4.3.1
    fi
}

mvn_verify() {
    echo "Run mvn verify..."
    export JAVA_HOME=$(echo /usr/lib/jvm/java-1.17.0-*)
    update-java-alternatives --set $JAVA_HOME
    java -version

    # Download a Scala 2.12 build of spark
    prepare_spark $SPARK_VER 2.12

    # get merge BASE from merged pull request. Log message e.g. "Merge HEAD into BASE"
    BASE_REF=$(git --no-pager log --oneline -1 | awk '{ print $NF }')
    # file size check for pull request. The size of a committed file should be less than 1.5MiB
    pre-commit run check-added-large-files --from-ref $BASE_REF --to-ref HEAD

    MVN_INSTALL_CMD="env -u SPARK_HOME $MVN -U -B $MVN_URM_MIRROR clean install $MVN_BUILD_ARGS -DskipTests -pl aggregator -am"

    # For snapshot versions, we do mvn[compile,RAT,scalastyle,docgen] CI in github actions
    for version in "${SPARK_SHIM_VERSIONS_NOSNAPSHOTS_TAIL[@]}"
    do
        echo "Spark version: $version"
        # build and run unit tests on one specific version for each sub-version (e.g. 330) except base version
        # separate the versions to two ci stages (mvn_verify, ci_2) for balancing the duration
        if contains_shim "$version" "${SPARK_SHIM_VERSIONS_PREMERGE_UT_1[@]}"; then
            run_unit_shim filecache "$version"
        fi
    done
    # build base shim version for following test step with PREMERGE_PROFILES
    $MVN_INSTALL_CMD -DskipTests -Dbuildver=$SPARK_BASE_SHIM_VERSION

    # enable UTF-8 for regular expression tests and for tests that use multi-byte file names
    for version in "${SPARK_SHIM_VERSIONS_PREMERGE_UTF8[@]}"
    do
        echo "Spark version (regex): $version"
        env -u SPARK_HOME LC_ALL="en_US.UTF-8" $MVN $MVN_URM_MIRROR -Dbuildver=$version package $MVN_BUILD_ARGS \
          -Dpytest.TEST_TAGS='' \
          -DwildcardSuites=com.nvidia.spark.rapids.ConditionalsSuite,com.nvidia.spark.rapids.RegularExpressionSuite,com.nvidia.spark.rapids.RegularExpressionTranspilerSuite,com.nvidia.spark.rapids.InputFileNameLongPathSuite
    done

    # Here run Python integration tests tagged with 'premerge_ci_1' only, that would help balance test duration and memory
    # consumption from two k8s pods running in parallel, which executes 'mvn_verify()' and 'ci_2()' respectively.
    $MVN -B $MVN_URM_MIRROR $PREMERGE_PROFILES clean verify $MVN_PARALLEL_UT_ARGS \
        -Dpytest.TEST_TAGS="premerge_ci_1" \
        -Dpytest.TEST_TYPE="pre-commit" -Dcuda.version=$CLASSIFIER

    # The jacoco coverage should have been collected, but because of how the shade plugin
    # works and jacoco we need to clean some things up so jacoco will only report for the
    # things we care about
    SPK_VER=${JACOCO_SPARK_VER:-"330"}
    mkdir -p target/jacoco_classes/
    FILE=$(ls dist/target/cudf-spark_2.12-*.jar | grep -v test | xargs readlink -f)
    UDF_JAR=$(ls ./udf-compiler/target/spark${SPK_VER}/cudf-spark-udf_2.12-*-spark${SPK_VER}.jar | grep -v test | xargs readlink -f)
    pushd target/jacoco_classes/
    jar xf $FILE com org rapids spark-shared "spark${JACOCO_SPARK_VER:-330}/"
    # extract the .class files in udf jar and replace the existing ones in spark3xx-ommon and spark$SPK_VER
    # because the class files in udf jar will be modified in aggregator's shade phase
    jar xf "$UDF_JAR" com/nvidia/spark/udf
    rm -rf com/nvidia/shaded/ \
      org/openucx/ spark-shared/com/nvidia/spark/udf/ \
      spark${SPK_VER}/com/nvidia/spark/udf/ \
      spark${SPK_VER}/META-INF/versions/*
    popd

    # Triggering here until we change the jenkins file
    rapids_shuffle_smoke_test

    # Test a portion of cases for non-UTC time zone because of limited GPU resources.
    # Here testing: parquet scan, orc scan, csv scan, cast, TimeZoneAwareExpression, FromUTCTimestamp
    # Nightly CIs will cover all the cases.
    source "$(dirname "$0")"/test-timezones.sh
    for tz in "${time_zones_test_cases[@]}"
    do
        TZ=$tz ./integration_tests/run_pyspark_from_build.sh -m tz_sensitive_test
    done

}

rapids_shuffle_smoke_test() {
    local SPARK_VER=${1:-${SPARK_VER}}
    echo "Run rapids_shuffle_smoke_test for Spark version: $SPARK_VER..."

    # basic ucx check
    ucx_info -d

    ensure_utf8_locale

    # run in standalone mode
    export SPARK_MASTER_HOST=localhost
    local -x PYSP_TEST_spark_master="spark://${SPARK_MASTER_HOST}:7077"
    "$SPARK_HOME/sbin/start-master.sh" -h "$SPARK_MASTER_HOST"
    "$SPARK_HOME/sbin/spark-daemon.sh" start org.apache.spark.deploy.worker.Worker 1 "$PYSP_TEST_spark_master"

    # using UCX shuffle
    invoke_shuffle_integration_test UCX ./integration_tests/run_pyspark_from_build.sh premerge $SPARK_VER

    # using MULTITHREADED shuffle
    invoke_shuffle_integration_test MULTITHREADED ./integration_tests/run_pyspark_from_build.sh premerge $SPARK_VER

    $SPARK_HOME/sbin/spark-daemon.sh stop org.apache.spark.deploy.worker.Worker 1
    $SPARK_HOME/sbin/stop-master.sh
}

run_iceberg_version_detect_tests() {
    local spark_ver=${1:?'spark_ver is required'}
    local scala_ver=${2:?'scala_ver is required'}
    echo "Running Iceberg version detection tests for Spark $spark_ver (Scala $scala_ver)..."

    local iceberg_versions
    iceberg_versions=$(python scripts/get_iceberg_versions.py list \
        --spark-version "$spark_ver") || return 1
    if [[ -z "$iceberg_versions" ]]; then
        # Profiles without a packaged Iceberg runtime have an empty selection.
        echo "!!!! Skipping Iceberg version detection. No matrix-selected version for Spark $spark_ver"
        return 0
    fi

    local iceberg_spark_ver
    iceberg_spark_ver=$(echo "$spark_ver" | cut -d. -f1,2)
    for ICEBERG_VERSION in $iceberg_versions; do
        echo "!!! Running iceberg version detection test for Iceberg $ICEBERG_VERSION"
        EXPECTED_ICEBERG_VERSION=${ICEBERG_VERSION} \
        PYSP_TEST_spark_jars_packages=org.apache.iceberg:iceberg-spark-runtime-${iceberg_spark_ver}_${scala_ver}:${ICEBERG_VERSION} \
            PYSP_TEST_spark_sql_extensions="org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions" \
            PYSP_TEST_spark_sql_catalog_spark__catalog="org.apache.iceberg.spark.SparkSessionCatalog" \
            PYSP_TEST_spark_sql_catalog_spark__catalog_type="hadoop" \
            PYSP_TEST_spark_sql_catalog_spark__catalog_warehouse="/tmp/spark-warehouse-$RANDOM" \
            TEST_TAGS=iceberg ./integration_tests/run_pyspark_from_build.sh --iceberg -k test_iceberg_version_detection
    done
}

run_iceberg_extra_classpath_tests() {
    local spark_ver=${1:?'spark_ver is required'}
    local scala_ver=${2:?'scala_ver is required'}
    local iceberg_version=${3:?'iceberg_version is required'}
    local iceberg_spark_ver
    iceberg_spark_ver=$(echo "$spark_ver" | cut -d. -f1,2)
    local iceberg_runtime_artifact="iceberg-spark-runtime-${iceberg_spark_ver}_${scala_ver}"
    local iceberg_runtime_jar=${4:-}
    if [[ -z "$iceberg_runtime_jar" ]]; then
        local iceberg_extra_classpath_dir="$ARTF_ROOT/iceberg-extra-classpath"
        iceberg_runtime_jar="${iceberg_extra_classpath_dir}/${iceberg_runtime_artifact}-${iceberg_version}.jar"
        mkdir -p "$iceberg_extra_classpath_dir"
        wget -q -O "$iceberg_runtime_jar" \
            "$SPARK_REPO/org/apache/iceberg/${iceberg_runtime_artifact}/${iceberg_version}/${iceberg_runtime_artifact}-${iceberg_version}.jar"
    elif [[ ! -f "$iceberg_runtime_jar" || ! -s "$iceberg_runtime_jar" ]]; then
        echo "ERROR: missing or empty Iceberg runtime JAR: $iceberg_runtime_jar" >&2
        return 1
    fi

    # Loading Iceberg from extraClassPath creates the app/shim classloader split.
    echo "!!! Running targeted Iceberg extraClassPath tests for Iceberg $iceberg_version"
    EXPECTED_ICEBERG_VERSION="${iceberg_version}" \
        ICEBERG_EXTRA_CLASSPATH="${iceberg_runtime_jar}" \
        PYSP_TEST_spark_sql_extensions="org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions" \
        PYSP_TEST_spark_sql_catalog_spark__catalog="org.apache.iceberg.spark.SparkSessionCatalog" \
        PYSP_TEST_spark_sql_catalog_spark__catalog_type="hadoop" \
        PYSP_TEST_spark_sql_catalog_spark__catalog_warehouse="/tmp/spark-warehouse-$RANDOM" \
        TESTS="iceberg/iceberg_test.py::test_iceberg_read_appended_table \
iceberg/iceberg_test.py::test_iceberg_spj_partition_filter_with_runtime_filter_cpu_fails_gpu_succeeds \
iceberg/iceberg_test.py::test_iceberg_spj_runtime_filter_with_trailing_join_key \
iceberg/iceberg_append_test.py::test_insert_into_unpartitioned_table \
noop_write_test.py" \
        ./integration_tests/run_pyspark_from_build.sh --iceberg
}

ci_2() {
    echo "Run premerge ci 2 testings..."
    export JAVA_HOME=$(echo /usr/lib/jvm/java-1.17.0-*)
    update-java-alternatives --set $JAVA_HOME
    java -version

    $MVN -U -B $MVN_URM_MIRROR clean package $MVN_BUILD_ARGS -DskipTests=true
    export TEST_TAGS="not premerge_ci_1"
    export TEST_TYPE="pre-commit"

    # Download a Scala 2.12 build of spark
    prepare_spark $SPARK_VER 2.12
    ./integration_tests/run_pyspark_from_build.sh

    # enable avro test separately
    INCLUDE_SPARK_AVRO_JAR=true TEST='avro_test.py' ./integration_tests/run_pyspark_from_build.sh
    # export 'LC_ALL' to set locale with UTF-8 so regular expressions are enabled
    LC_ALL="en_US.UTF-8" TEST="regexp_test.py" ./integration_tests/run_pyspark_from_build.sh
    run_non_utf8_regexp_tests .

    # put some mvn tests here to balance durations of parallel stages
    echo "Run mvn package..."
    for version in "${SPARK_SHIM_VERSIONS_PREMERGE_UT_2[@]}"
    do
        run_unit_shim package "$version"
    done
}

ci_scala213() {
    echo "Run premerge ci (Scala 2.13) testing..."
    export JAVA_HOME=$(echo /usr/lib/jvm/java-1.17.0-*)
    update-java-alternatives --set $JAVA_HOME
    java -version

    # build Scala 2.13 versions
    for version in "${SPARK_SHIM_VERSIONS_PREMERGE_SCALA213[@]}"
    do
        echo "Spark version (Scala 2.13): $version"
        run_unit_shim filecache "$version" scala2.13
        if [[ "$version" == "401" ]]; then
            run_delta43_shim_tests 401 4.3.0
        fi
    done

    run_delta43_shim_tests 411 4.3.1

    # Download a Scala 2.13 version of Spark (use Spark 4.0.1 for Spark 4 shuffle testing)
    # don't leak the new version here, it's only for use within this function
    local SPARK_VER=4.0.1
    local buildver="${SPARK_VER//./}"
    prepare_spark $SPARK_VER 2.13

    # We are going to run integration tests against Spark 4.0.1
    $MVN -f scala2.13/ -U -B $MVN_URM_MIRROR -Dbuildver=$buildver clean package $MVN_BUILD_ARGS -DskipTests=true

    export TEST_TAGS="not premerge_ci_1"
    export TEST_TYPE="pre-commit"
    # SPARK_HOME (and related) must be set to a Spark built with Scala 2.13
    SPARK_HOME=$SPARK_HOME PYTHONPATH=$PYTHONPATH \
        ./integration_tests/run_pyspark_from_build.sh
    # enable avro test separately
    SPARK_HOME=$SPARK_HOME PYTHONPATH=$PYTHONPATH \
        INCLUDE_SPARK_AVRO_JAR=true TEST='avro_test.py' ./integration_tests/run_pyspark_from_build.sh
    # export 'LC_ALL' to set locale with UTF-8 so regular expressions are enabled
    SPARK_HOME=$SPARK_HOME PYTHONPATH=$PYTHONPATH \
        LC_ALL="en_US.UTF-8" TEST="regexp_test.py" ./integration_tests/run_pyspark_from_build.sh
    run_non_utf8_regexp_tests scala2.13

    run_premerge_unity_catalog_tests "$SPARK_VER"

    # Trigger the RapidsShuffleManager tests for scala 2.13
    rapids_shuffle_smoke_test $SPARK_VER

    # Iceberg version detection (requires JDK 17, available in this stage).
    # Moved out of spark-tests.sh DEFAULT mode where JDK 8 causes
    # UnsupportedClassVersionError for Iceberg 1.9+ runtime JARs.
    run_iceberg_version_detect_tests $SPARK_VER 2.13
    if [[ "$SPARK_VER" == 4.0.* ]]; then
        run_iceberg_extra_classpath_tests $SPARK_VER 2.13 1.10.1
    fi
}

run_premerge_unity_catalog_tests() {
    local SPARK_VER=${1:?'spark_ver is required'}
    # Exercise one catalog-managed Delta 4.2 operation in the actual Blossom premerge entrypoint.
    # TEST_MODE=DELTA_LAKE_UC_ONLY exposes the full operation/failure matrix for external jobs
    # that must be scheduled separately for Spark 4.0.1 and 4.1.1.
    MVN="$MVN" SPARK_VER="$SPARK_VER" SCALA_BINARY_VER=2.13 \
        SPARK_HOME=$SPARK_HOME PYTHONPATH=$PYTHONPATH \
        TESTS=delta_lake_catalog_managed_test.py \
        TEST=catalog_managed_ctas_insert_and_deletion_vector_scan \
        ./integration_tests/run_unity_catalog_server.sh \
          --run-dir "${WORKSPACE:-${TMPDIR:-/tmp}}" -- \
          ./integration_tests/run_pyspark_from_build.sh \
            -m unity_catalog --delta_lake --unity_catalog

    # Delta 4.3 defaults the Unity Catalog Delta REST API on. Exercise the complete routing,
    # metadata-intent, validation, and abort-safety matrix.
    MVN="$MVN" SPARK_VER="$SPARK_VER" SCALA_BINARY_VER=2.13 \
        SPARK_HOME=$SPARK_HOME PYTHONPATH=$PYTHONPATH \
        TEST_PARALLEL=1 \
        TESTS=delta_lake_catalog_rest_test.py \
        TEST='' \
        ./integration_tests/run_unity_catalog_server.sh \
          --delta-version 4.3.0 --run-dir "${WORKSPACE:-${TMPDIR:-/tmp}}" -- \
          ./integration_tests/run_pyspark_from_build.sh \
            -m unity_catalog --delta_lake --unity_catalog

}

prepare_spark() {
    spark_version=${1:-'3.3.0'}
    scala_ver=${2:-'2.12'}

    ARTF_ROOT="$(pwd)/.download"
    rm -rf $ARTF_ROOT && mkdir -p $ARTF_ROOT
    # Download a full version of spark
    . jenkins/hadoop-def.sh $spark_version $scala_ver
    wget -P $ARTF_ROOT $SPARK_REPO/org/apache/spark/$spark_version/spark-$spark_version-$BIN_HADOOP_VER.tgz

    export SPARK_HOME="$ARTF_ROOT/spark-$spark_version-$BIN_HADOOP_VER"
    export PATH="$SPARK_HOME/bin:$SPARK_HOME/sbin:$PATH"
    tar zxf $SPARK_HOME.tgz -C $ARTF_ROOT && rm -f $SPARK_HOME.tgz
    # copy python path libs to container /tmp instead of workspace to avoid ephemeral PVC issue
    TMP_PYTHON=/tmp/$(date +"%Y%m%d")
    rm -rf $TMP_PYTHON && cp -R $SPARK_HOME/python $TMP_PYTHON
    export PYTHONPATH=$TMP_PYTHON/python:$TMP_PYTHON/python/pyspark/:$(echo -n $TMP_PYTHON/python/lib/py4j-*-src.zip)
}

# The GHA integration worker sources the test functions with its own image and dependencies.
if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
    return 0
fi

set -ex

BUILD_TYPE=all

if [[ $# -eq 1 ]]; then
    BUILD_TYPE=$1

elif [[ $# -gt 1 ]]; then
    >&2 echo "ERROR: too many parameters are provided"
    exit 1
fi

CUDA_CLASSIFIER=${CUDA_CLASSIFIER:-'cuda12'}
CLASSIFIER=${CLASSIFIER:-"$CUDA_CLASSIFIER"} # default as CUDA_CLASSIFIER for compatibility
MVN_SETTINGS=${MVN_SETTINGS:-"jenkins/settings.xml"}
MVN=${MVN:-"mvn -s $MVN_SETTINGS -Dmaven.wagon.http.retryHandler.count=3"}
if [[ -z "${PARALLEL_UT:-}" ]]; then
    echo "NOTE: premerge CI runs unit tests in parallel; this run is serial. Set PARALLEL_UT=true to match CI."
fi
PARALLEL_UT=${PARALLEL_UT:-false}
PARALLEL_UT_FORK_COUNT=${PARALLEL_UT_FORK_COUNT:-}

if [[ "$PARALLEL_UT" != "true" && "$PARALLEL_UT" != "false" ]]; then
    >&2 echo "ERROR: PARALLEL_UT must be true or false"
    exit 1
fi

if [[ -n "$PARALLEL_UT_FORK_COUNT" &&
      ! "$PARALLEL_UT_FORK_COUNT" =~ ^([2-9]|[1-9][0-9]+)$ ]]; then
    >&2 echo "ERROR: PARALLEL_UT_FORK_COUNT must be an integer greater than 1"
    exit 1
fi

MVN_PARALLEL_UT_ARGS=""
if [[ "$PARALLEL_UT" == "true" ]]; then
    MVN_PARALLEL_UT_ARGS="-Drapids.parallelUnitTests=true"
    if [[ -n "$PARALLEL_UT_FORK_COUNT" ]]; then
        MVN_PARALLEL_UT_ARGS+=" -DparallelForkCount=$PARALLEL_UT_FORK_COUNT"
    fi
fi

MVN_BUILD_ARGS="-Drat.skip=true -Dmaven.scaladoc.skip -Dmaven.scalastyle.skip=true \
  -Dcuda.version=$CLASSIFIER $MVN_PARALLEL_UT_ARGS"

echo "Parallel unit tests: enabled=$PARALLEL_UT, \
forks=${PARALLEL_UT_FORK_COUNT:-Maven default}"

nvidia-smi

ensure_utf8_locale

if [[ "$BUILD_TYPE" == ci_unit ]]; then
    ci_unit
    exit
fi

. jenkins/version-def.sh
. jenkins/shuffle-common.sh

PREMERGE_PROFILES="-Ppre-merge"

case $BUILD_TYPE in

    all)
        echo "Run all testings..."
        mvn_verify
        ci_2
        ci_scala213
        ;;

    mvn_verify)
        mvn_verify
        ;;

    ci_2 )
        ci_2
        ;;

    ci_scala213 )
        ci_scala213
        ;;

    *)
        echo "ERROR: unknown parameter: $BUILD_TYPE"
        ;;
esac
