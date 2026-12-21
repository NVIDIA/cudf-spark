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

# This script sets the  environment to run tests of RAPIDS Accelerator for Apache Spark on DB.
# All the environments can be overwritten by shell variables:
#   LOCAL_JAR_PATH: Directory containing the prebuilt RAPIDS jars and pytest bundle
#   SPARK_CONF: Spark configuration parameters
#   BASE_SPARK_VERSION: Spark version. Default is read from the current instance.
#   SHUFFLE_SPARK_SHIM: Set the default value for the shuffle shim. For Databricks
#                       versions, use the matching buildver, such as spark400db173
#   TEST_MODE: Can be one of the following (`DEFAULT` is the default value):
#       - DEFAULT: all tests except cudf_udf tests
#       - DELTA_LAKE_ONLY: delta_lake tests only
#       - MULTITHREADED_SHUFFLE: shuffle tests only
# Usage:
# - Running tests on DBR 17.3/Spark 4.0.0:
#       `BASE_SPARK_VERSION=4.0.0 ./jenkins/databricks/test.sh`
# To add support of a new runtime:
#   1. Check if any more dependencies need to be added to the apt/pip install commands.
#   2. If you had to go beyond the above steps to support the new runtime, then update the
#      instructions accordingly.
#
# This file parallely runs pytests with python-xdist(e.g., TEST_PARALLEL=4).

set -ex

## 'foo=abc,bar=123,...' to 'export foo=abc bar=123 ...'
if [[ "${EXTRA_ENVS:-}" == *"DB_TARGET_TESTS="* ]]; then
    echo "DB_TARGET_TESTS must be passed directly in the environment, not via EXTRA_ENVS" >&2
    exit 1
fi
[[ -n "$EXTRA_ENVS" ]] && export ${EXTRA_ENVS//','/' '}
# TEST_MODE
# - DEFAULT: all tests except cudf_udf tests
# - DELTA_LAKE_ONLY: delta_lake tests only
# - MULTITHREADED_SHUFFLE: shuffle tests only
# - PYARROW_ONLY: pyarrow tests only
# - TARGETED: explicit DB_TARGET_TESTS targets only
# - CI_PART1 or CI_PART2 : part1 or part2 of the tests run in parallel from CI.
#   CI_PART2 includes nightly resource-consuming tests to keep the split runtimes closer.
TEST_MODE=${TEST_MODE:-'DEFAULT'}
case "$TEST_MODE" in
    DEFAULT|CI_PART1|CI_PART2|DELTA_LAKE_ONLY|MULTITHREADED_SHUFFLE|PYARROW_ONLY|TARGETED) ;;
    *) echo "Unsupported TEST_MODE=$TEST_MODE" >&2; exit 1 ;;
esac

# CI_PART2 untars the spark-rapids tgz built by CI_PART1 instead of rebuilding it.
PLUGIN_BUILT_TGZ=${PLUGIN_BUILT_TGZ:-"$1"}
if [[ "$TEST_MODE" == "CI_PART2"  && -z "$LOCAL_JAR_PATH" && -f "$PLUGIN_BUILT_TGZ" ]]; then
    tar -zxf "$PLUGIN_BUILT_TGZ"
fi

SOURCE_PATH="/home/ubuntu/spark-rapids"
if [[ -n "$LOCAL_JAR_PATH" ]]; then
    if [[ ! -d "$LOCAL_JAR_PATH" ]]; then
        echo "Prebuilt jar directory does not exist: $LOCAL_JAR_PATH" >&2
        exit 1
    fi
    cd -- "$LOCAL_JAR_PATH"
else
    cd "$SOURCE_PATH"
fi

if [[ -f /databricks/DBR_VERSION && "${SPARK_READINESS_ONLY:-0}" != "1" && -z "${LOCAL_JAR_PATH:-}" ]]; then
    mkdir -p scala2.13/integration_tests/target/run_dir-validate
    cat <<'PY' > /tmp/db_failure_diagnostics_validation_test.py
import pytest


def _check_gpu_vs_cpu(expected, actual):
    assert actual == expected, "Synthetic Databricks IT validation mismatch"


@pytest.fixture
def broken_setup():
    raise RuntimeError("Synthetic Databricks IT fixture setup failure")


def test_passing_case():
    assert 1 + 1 == 2


def test_failing_assertion_with_context():
    _check_gpu_vs_cpu([1, 2, 3], [1, 2, 4])


def test_fixture_error_with_context(broken_setup):
    assert broken_setup is not None
PY
    PY_BIN=$(command -v python || command -v python3)
    if ! "$PY_BIN" -m pytest --version >/dev/null 2>&1; then
        "$PY_BIN" -m pip install -q --user pytest
    fi
    exec "$PY_BIN" -m pytest -v \
        --junitxml=scala2.13/integration_tests/target/run_dir-validate/TEST-pytest-validate.xml \
        /tmp/db_failure_diagnostics_validation_test.py
fi

# Install python packages for integration tests
source jenkins/databricks/setup.sh
# Init common variables like SPARK_HOME, spark configs
source jenkins/databricks/common_vars.sh

# common_vars.sh reimports EXTRA_ENVS. Use the directory selected above for jar lookup.
if [[ -n "$LOCAL_JAR_PATH" ]]; then
    export LOCAL_JAR_PATH="$PWD"
fi

SPARK_READINESS_ONLY=${SPARK_READINESS_ONLY:-0}
if [[ "$SPARK_READINESS_ONLY" == "1" ]]; then
    if [[ -z "${SPARK_STARTUP_CHECK:-}" ]]; then
        echo "Readiness-only mode requires the CI Spark readiness hook" >&2
        exit 1
    fi
    case "$TEST_MODE" in
        DEFAULT|CI_PART1|CI_PART2) ;;
        *) echo "Readiness-only mode does not support TEST_MODE=$TEST_MODE" >&2; exit 1 ;;
    esac
fi

if [[ -n "${DB_TARGET_TESTS:-}" ]]; then
    if [[ -n "${LOCAL_JAR_PATH:-}" ]]; then
        echo "DB_TARGET_TESTS is not supported with LOCAL_JAR_PATH" >&2
        exit 1
    fi
    if [[ "$SPARK_READINESS_ONLY" == "1" ]]; then
        echo "DB_TARGET_TESTS is not supported with SPARK_READINESS_ONLY=1" >&2
        exit 1
    fi
    case "$TEST_MODE" in
        DELTA_LAKE_ONLY|TARGETED) ;;
        *) echo "DB_TARGET_TESTS is only supported with TEST_MODE=DELTA_LAKE_ONLY or TARGETED (got $TEST_MODE)" >&2; exit 1 ;;
    esac
elif [[ "$TEST_MODE" == "TARGETED" ]]; then
    echo "TEST_MODE=TARGETED requires non-empty DB_TARGET_TESTS" >&2
    exit 1
fi

BASE_SPARK_VERSION=${BASE_SPARK_VERSION:-$(< /databricks/spark/VERSION)}

# For Spark 4.x (Scala 2.13), the upstream base shim is 350 (Spark 3.5.0).
# For Spark 3.x (Scala 2.12), the upstream base shim is 330 (Spark 3.3.0).
if [[ "$BASE_SPARK_VERSION" == 4.* ]]; then
    # TODO: Revisit UPSTREAM_SHIM_VER when new Spark 4.x Databricks runtimes are introduced
    # that may pair with a different upstream shim (e.g., spark360).
    UPSTREAM_SPARK_VERSION="3.5.0"
    UPSTREAM_SHIM_VER="spark350"
    UPSTREAM_SPARK_SCALA_SUFFIX="-scala2.13"
else
    UPSTREAM_SPARK_VERSION="3.3.0"
    UPSTREAM_SHIM_VER="spark330"
    UPSTREAM_SPARK_SCALA_SUFFIX=""
fi

WITH_DEFAULT_UPSTREAM_SHIM=${WITH_DEFAULT_UPSTREAM_SHIM:-1}

# CI-only hook installed by fallback.groovy, not a prerequisite for local build/test commands.
# Leave SPARK_STARTUP_CHECK unset for local usage; ordinary callers keep their existing behavior.
if [[ -n "${SPARK_STARTUP_CHECK:-}" ]]; then
    bash "$SPARK_STARTUP_CHECK" databricks
fi

if [[ "$SPARK_READINESS_ONLY" == "1" &&
      ("$TEST_MODE" == "CI_PART2" || "$WITH_DEFAULT_UPSTREAM_SHIM" == "0") ]]; then
    echo "Required Spark readiness checks completed; product tests remain disabled"
    exit 0
fi

IS_SPARK_321_OR_LATER=0
[[ "$(printf '%s\n' "3.2.1" "$BASE_SPARK_VERSION" | sort -V | head -n1)" = "3.2.1" ]] && IS_SPARK_321_OR_LATER=1

# Classloader config is here to work around classloader issues with
# --packages in distributed setups, should be fixed by
# https://github.com/NVIDIA/spark-rapids/pull/5646
rapids_shuffle_smoke_test() {
    echo "Run rapids_shuffle_smoke_test..."

    # using MULTITHREADED shuffle
    TEST_PARALLEL=0 \
    PYSP_TEST_spark_rapids_shuffle_mode=MULTITHREADED \
    PYSP_TEST_spark_rapids_shuffle_multiThreaded_writer_threads=2 \
    PYSP_TEST_spark_rapids_shuffle_multiThreaded_reader_threads=2 \
    PYSP_TEST_spark_shuffle_manager=com.nvidia.spark.rapids.$SPARK_SHIM_VER.RapidsShuffleManager \
    SPARK_SUBMIT_FLAGS="$SPARK_CONF" \
    bash integration_tests/run_pyspark_from_build.sh -m shuffle_test --runtime_env="databricks" --test_type=$TEST_TYPE
}

run_pyarrow_tests() {
    SPARK_SUBMIT_FLAGS="$SPARK_CONF" \
        bash integration_tests/run_pyspark_from_build.sh -m pyarrow_test --pyarrow_test --runtime_env="databricks" --test_type=$TEST_TYPE
}

run_delta_tests() {
    local -a delta_env=(DRIVER_MEMORY=4g)
    local delta_run_dir
    if [[ -n "${DB_TARGET_TESTS:-}" ]]; then
        delta_env+=("TESTS=$DB_TARGET_TESTS" "TEST=" "TEST_TAGS=" "RANDOM_SELECT=")
    fi
    if [[ -n "$LOCAL_JAR_PATH" ]]; then
        # Isolate this pass from other pytest reports and keep it discoverable by Jenkins.
        mkdir -p integration_tests/target
        while true; do
            delta_run_dir=$(mktemp -d "$PWD/integration_tests/target/run_dir-delta-XXXXXX")
            # Reject generated names that can trigger SPARK-44242.
            if [[ ! "${delta_run_dir##*/}" =~ [xX][mM][xXsS] ]]; then
                break
            fi
            rmdir "$delta_run_dir"
        done
        delta_env+=("RUN_DIR=$delta_run_dir")
    fi

    env "${delta_env[@]}" bash integration_tests/run_pyspark_from_build.sh \
        --runtime_env=databricks -m delta_lake --delta_lake --test_type="$TEST_TYPE"

    if [[ -n "$LOCAL_JAR_PATH" ]]; then
        # Pytest can return zero when every selected test is skipped or xfailed.
        "${PYSPARK_PYTHON:-python3}" - "$delta_run_dir" <<'PY'
import sys
from pathlib import Path
from xml.etree import ElementTree

report_dir = Path(sys.argv[1])
for report in report_dir.glob("TEST-pytest-*.xml"):
    if any(all(case.find(outcome) is None for outcome in ("skipped", "failure", "error"))
           for case in ElementTree.parse(report).iter("testcase")):
        sys.exit(0)
sys.exit(f"No passing Delta Lake tests found in {report_dir}")
PY
    fi
}

# Move selected tests to CI_PART2 so the split CI jobs finish closer together.
# Keep DEFAULT unchanged so manual/default runs still cover everything in the historical order.
# Include files whose names also match the CI_PART1 substring expression.
CI_PART2_BALANCED_TESTS="json_test get_json_test orc_test parquet_test parquet_testing_test sort_test window_function_test"
CI_PART2_BALANCED_TEST_EXPR="${CI_PART2_BALANCED_TESTS// / or }"
part2_files="${CI_PART2_BALANCED_TESTS// /.py }.py"
part1_ignores=()
# Repartition only the normal source premerge pass. SSH, prebuilt and custom selections retain their old split.
if [[ "$TEST_MODE" == CI_PART[12] && "$TEST_TYPE" == pre-commit && -z "${LOCAL_JAR_PATH:-}" &&
      -z "${TESTS:-}" && "${DB_TEST_LAYOUT:-legacy}" == timed ]]; then
    # pytest resolves --ignore from its per-invocation run directory, not from the checkout.
    module_root=$(cd -- "${LOCAL_ROOTDIR:-integration_tests}/src/main/python" && pwd -P)
    while IFS= read -r module || [[ -n "$module" ]]; do
        [[ -z "$module" || "$module" == "#"* ]] && continue
        if [[ ! "$module" =~ ^[a-z0-9_]+_test\.py$ || ! -f "$module_root/$module" ]]; then
            echo "Invalid Databricks split module: $module" >&2
            exit 1
        fi
        part1_ignores+=("--ignore=$module_root/$module")
        part2_files+=" $module"
    done < jenkins/databricks/premerge-part2-modules.txt
fi

## Separate the integration tests into "CI_PART1" and "CI_PART2", run each part in parallel on separate Databricks clusters to speed up the testing process.
if [[ $TEST_MODE == "DEFAULT" || $TEST_MODE == "CI_PART1" ]]; then
    # Run two-shim smoke test with the base Spark build
    if [[ "$WITH_DEFAULT_UPSTREAM_SHIM" != "0" ]]; then
        if [[ ! -d $HOME/spark-${UPSTREAM_SPARK_VERSION}-bin-hadoop3${UPSTREAM_SPARK_SCALA_SUFFIX} ]]; then
            # DBFS cache for Spark
            DBFS_CACHE_DIR=${DBFS_CACHE_DIR:-"/dbfs/cached_jars"}
            JAR_FILE_NAME=${JAR_FILE_NAME:-"spark-${UPSTREAM_SPARK_VERSION}-bin-hadoop3${UPSTREAM_SPARK_SCALA_SUFFIX}.tgz"}
            SPARK_CACHE_FILE=${SPARK_CACHE_FILE:-"$DBFS_CACHE_DIR/$JAR_FILE_NAME"}
            SPARK_URL=${SPARK_URL:-"https://archive.apache.org/dist/spark/spark-${UPSTREAM_SPARK_VERSION}/$JAR_FILE_NAME"}
            (
                stage=$(mktemp -d "$HOME/.spark-install.XXXXXXXX")
                tmp_cache=""
                trap 'rm -rf -- "$stage"; if [[ -n "$tmp_cache" ]]; then rm -f -- "$tmp_cache" || true; fi' EXIT
                trap 'exit 130' INT
                trap 'exit 143' TERM
                distribution="spark-${UPSTREAM_SPARK_VERSION}-bin-hadoop3${UPSTREAM_SPARK_SCALA_SUFFIX}"
                mkdir "$stage/cached"
                if [[ -f "$SPARK_CACHE_FILE" ]] && tar -xzf "$SPARK_CACHE_FILE" -C "$stage/cached" &&
                        [[ -f "$stage/cached/$distribution/bin/spark-submit" && -x "$stage/cached/$distribution/bin/spark-submit" ]]; then
                    echo "Using cached Spark distribution"
                    mv -- "$stage/cached/$distribution" "$HOME/"
                else
                    # A truncated cache may have extracted some files. Start the download in a clean directory.
                    rm -rf -- "$stage/cached"
                    mkdir "$stage/download"
                    echo "Cached Spark distribution missing or unusable; downloading from $SPARK_URL..."
                    wget --tries=3 --timeout=60 --waitretry=5 -O "$stage/archive" "$SPARK_URL"
                    tar -xzf "$stage/archive" -C "$stage/download"
                    [[ -f "$stage/download/$distribution/bin/spark-submit" && -x "$stage/download/$distribution/bin/spark-submit" ]]
                    mv -- "$stage/download/$distribution" "$HOME/"
                    cache_dir=$(dirname -- "$SPARK_CACHE_FILE")
                    if [[ ! -d "$SPARK_CACHE_FILE" ]] && mkdir -p -- "$cache_dir" &&
                            tmp_cache=$(mktemp "$cache_dir/.spark-cache.XXXXXXXX"); then
                        if cp -- "$stage/archive" "$tmp_cache" &&
                                { mv -f -- "$tmp_cache" "$SPARK_CACHE_FILE" ||
                                  { rm -f -- "$SPARK_CACHE_FILE" && mv -- "$tmp_cache" "$SPARK_CACHE_FILE"; }; }; then
                            tmp_cache=""
                        else
                            rm -f -- "$tmp_cache" || true
                            tmp_cache=""
                            echo "Could not cache Spark in DBFS; using the downloaded distribution" >&2
                        fi
                    else
                        echo "Could not cache Spark in DBFS; using the downloaded distribution" >&2
                    fi
                fi
            )
        fi
        # Spark 3.5.0 bundles Scala 2.13.8, whose compiler is incompatible with JDK 21.
        # Keep JDK 17 scoped to upstream processes; native Databricks uses its own JDK.
        upstream_java_env=()
        if [[ "$UPSTREAM_SPARK_VERSION" == "3.5.0" ]]; then
            upstream_java_home=""
            for candidate in "${JAVA_HOME:-}" /usr/lib/jvm/zulu17 /usr/lib/jvm/java-17-openjdk-*; do
                if [[ -n "$candidate" && -x "$candidate/bin/java" ]]; then
                    candidate_version=$("$candidate/bin/java" -XshowSettings:properties -version 2>&1) || continue
                    if [[ "$candidate_version" =~ java\.specification\.version[[:space:]]*=[[:space:]]*17([[:space:]]|$) ]]; then
                        upstream_java_home="$candidate"
                        break
                    fi
                fi
            done
            if [[ -z "$upstream_java_home" ]]; then
                echo "Upstream Spark 3.5.0 requires an installed JDK 17" >&2
                exit 1
            fi
            upstream_java_env=("JAVA_HOME=$upstream_java_home" "PATH=$upstream_java_home/bin:$PATH")
        fi
        # The same CI-only hook checks upstream Spark; local runs leave it unset.
        if [[ -n "${SPARK_STARTUP_CHECK:-}" ]]; then
            env "${upstream_java_env[@]}" \
            "SPARK_HOME=$HOME/spark-${UPSTREAM_SPARK_VERSION}-bin-hadoop3${UPSTREAM_SPARK_SCALA_SUFFIX}" \
                bash "$SPARK_STARTUP_CHECK" upstream
        fi
        if [[ "$SPARK_READINESS_ONLY" == "1" ]]; then
            echo "Required Spark readiness checks completed; product tests remain disabled"
            exit 0
        fi
        env "${upstream_java_env[@]}" \
        "SPARK_HOME=$HOME/spark-${UPSTREAM_SPARK_VERSION}-bin-hadoop3${UPSTREAM_SPARK_SCALA_SUFFIX}" \
        SPARK_SHELL_SMOKE_TEST=1 \
        PYSP_TEST_spark_shuffle_manager=com.nvidia.spark.rapids.${UPSTREAM_SHIM_VER}.RapidsShuffleManager \
            bash integration_tests/run_pyspark_from_build.sh
    fi
    if [[ "$TEST_MODE" == "CI_PART1" ]]; then
        bash integration_tests/run_pyspark_from_build.sh --runtime_env="databricks" \
            --test_type=$TEST_TYPE -k "not ($CI_PART2_BALANCED_TEST_EXPR)" "${part1_ignores[@]}"
    else
        bash integration_tests/run_pyspark_from_build.sh --runtime_env="databricks" --test_type=$TEST_TYPE
    fi
fi

if [[ "$TEST_MODE" == "CI_PART2" ]]; then
    ## Run the balanced integration tests moved out of CI_PART1
    TESTS="$part2_files" \
        bash integration_tests/run_pyspark_from_build.sh --runtime_env="databricks" \
            --test_type=$TEST_TYPE
fi

## Run cache tests
if [[ "$IS_SPARK_321_OR_LATER" -eq "1" && ("$TEST_MODE" == "DEFAULT" || "$TEST_MODE" == "CI_PART2") ]]; then
    PYSP_TEST_spark_sql_cache_serializer=${PCBS_CONF} \
        bash integration_tests/run_pyspark_from_build.sh --runtime_env="databricks" --test_type=$TEST_TYPE -k cache_test
fi

if [[ "$TEST_MODE" == "DEFAULT" || "$TEST_MODE" == "CI_PART2" || "$TEST_MODE" == "DELTA_LAKE_ONLY" ]]; then
    run_delta_tests
fi

if [[ "$TEST_MODE" == "DEFAULT" || "$TEST_MODE" == "CI_PART2" || "$TEST_MODE" == "MULTITHREADED_SHUFFLE" ]]; then
    rapids_shuffle_smoke_test
fi
if [[ "$TEST_MODE" == "DEFAULT" || "$TEST_MODE" == "CI_PART2" || "$TEST_MODE" == "PYARROW_ONLY" ]]; then
    run_pyarrow_tests
fi

if [[ "$TEST_MODE" == "TARGETED" ]]; then
    env "TESTS=$DB_TARGET_TESTS" "TEST=" "TEST_TAGS=" "RANDOM_SELECT=" \
        bash integration_tests/run_pyspark_from_build.sh \
        --runtime_env="databricks" --test_type="$TEST_TYPE"
fi
