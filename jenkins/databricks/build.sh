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

# This script installs dependencies required to build RAPIDS Accelerator for Apache Spark on DB.
# All the environments can be overwritten by shell variables:
#   SPARKSRCTGZ: Archive file location of the plugin repository. Default is empty.
#   BASE_SPARK_VERSION: Spark version. Default is read from the current instance.
#   MVN_OPT: Options to be passed to the MVN commands. Note that "-DskipTests" is hardcoded in the
#       build command.
#   RUN_UNIT_TESTS: Set to true to run the Scala unit tests in the tests module after the build.
#       Default is false.
# Usage:
# - build for DBR 17.3/Spark 4.0.0:
#       `BASE_SPARK_VERSION=4.0.0 ./jenkins/databricks/build.sh`
# The Databricks runtime jars are not installed into the local Maven repository. Instead,
# thirdparty/spark-rapids-common/spark-home-deps/gen-spark-home-deps.py renders
# shim-deps/databricks/pom.xml.template into a BOM that references
# every jar under /databricks/jars as a system-scoped dependency.

set -ex

# Map of software versions for each dependency.
declare -A sw_versions
# Map of jar file locations of all dependencies
declare -A dep_jars
# Map of string arrays to hold the groupId and the artifactId for each JAR
declare -A artifacts

# Initializes the scripts and the variables based on teh arguments passed to the script.
initialize()
{
    # Print DB runtime version details
    if [[ -f /databricks/BUILDINFO ]]; then
        echo "DB runtime version details:"
        cat /databricks/BUILDINFO
    else
        echo "No /databricks/BUILDINFO file found"
    fi

    # ubuntu22
    sudo sed -i -e 's|http://archive.ubuntu.com/ubuntu|https://archive.ubuntu.com/ubuntu|g' \
      -e 's|http://security.ubuntu.com/ubuntu|https://security.ubuntu.com/ubuntu|g' \
      /etc/apt/sources.list
    # ubuntu24
    sudo find /etc/apt/sources.list.d/ -name '*.sources' -exec sed -i \
      -e "s|http://archive.ubuntu.com/ubuntu|https://archive.ubuntu.com/ubuntu|g" \
      -e "s|http://security.ubuntu.com/ubuntu|https://security.ubuntu.com/ubuntu|g" {} +

    # force cache refresh
    sudo apt-get clean
    sudo rm -rf /var/lib/apt/lists/*
    sudo apt-get update
    # install rsync to be used for copying onto the databricks nodes
    sudo apt install -y rsync openjdk-17-jdk
    if [[ ! -d $HOME/apache-maven-3.8.1 ]]; then
        # DBFS cache for Maven
        DBFS_CACHE_DIR=${DBFS_CACHE_DIR:-"/dbfs/cached_jars"}
        JAR_FILE_NAME=${JAR_FILE_NAME:-"apache-maven-3.8.1-bin.tar.gz"}
        MAVEN_CACHE_FILE=${MAVEN_CACHE_FILE:-"$DBFS_CACHE_DIR/$JAR_FILE_NAME"}
        MAVEN_URL=${MAVEN_URL:-"https://archive.apache.org/dist/maven/maven-3/3.8.1/binaries/$JAR_FILE_NAME"}
        (
            stage=$(mktemp -d "$HOME/.maven-install.XXXXXXXX")
            tmp_cache=""
            trap 'rm -rf -- "$stage"; if [[ -n "$tmp_cache" ]]; then rm -f -- "$tmp_cache" || true; fi' EXIT
            trap 'exit 130' INT
            trap 'exit 143' TERM
            mkdir "$stage/cached"
            if [[ -f "$MAVEN_CACHE_FILE" ]] && tar -xzf "$MAVEN_CACHE_FILE" -C "$stage/cached" &&
                    [[ -f "$stage/cached/apache-maven-3.8.1/bin/mvn" && -x "$stage/cached/apache-maven-3.8.1/bin/mvn" ]]; then
                echo "Using cached Maven distribution"
                mv -- "$stage/cached/apache-maven-3.8.1" "$HOME/"
            else
                # A truncated cache may have extracted some files. Start the download in a clean directory.
                rm -rf -- "$stage/cached"
                mkdir "$stage/download"
                echo "Cached Maven distribution missing or unusable; downloading from $MAVEN_URL..."
                wget --tries=3 --timeout=60 --waitretry=5 -O "$stage/archive" "$MAVEN_URL"
                tar -xzf "$stage/archive" -C "$stage/download"
                [[ -f "$stage/download/apache-maven-3.8.1/bin/mvn" && -x "$stage/download/apache-maven-3.8.1/bin/mvn" ]]
                mv -- "$stage/download/apache-maven-3.8.1" "$HOME/"
                cache_dir=$(dirname -- "$MAVEN_CACHE_FILE")
                if [[ ! -d "$MAVEN_CACHE_FILE" ]] && mkdir -p -- "$cache_dir" &&
                        tmp_cache=$(mktemp "$cache_dir/.maven-cache.XXXXXXXX"); then
                    if cp -- "$stage/archive" "$tmp_cache" &&
                            { mv -f -- "$tmp_cache" "$MAVEN_CACHE_FILE" ||
                              { rm -f -- "$MAVEN_CACHE_FILE" && mv -- "$tmp_cache" "$MAVEN_CACHE_FILE"; }; }; then
                        tmp_cache=""
                    else
                        rm -f -- "$tmp_cache" || true
                        tmp_cache=""
                        echo "Could not cache Maven in DBFS; using the downloaded distribution" >&2
                    fi
                else
                    echo "Could not cache Maven in DBFS; using the downloaded distribution" >&2
                fi
            fi
        )
        sudo ln -sf -- "$HOME/apache-maven-3.8.1/bin/mvn" /usr/local/bin/mvn
    fi

    # Set JDK 17 as the default for nightly builds across both:
    # scala2.12 and scala2.13 (with maven.compiler.source as 1.8)
    export JAVA_HOME=$(echo /usr/lib/jvm/java-1.17.0-*)
    mvn -version

    # Archive file location of the plugin repository
    SPARKSRCTGZ=${SPARKSRCTGZ:-''}

    # Version of Apache Spark we are building against
    BASE_SPARK_VERSION=${BASE_SPARK_VERSION:-$(< /databricks/spark/VERSION)}

    ## '-Pfoo=1,-Dbar=2,...' to '-Pfoo=1 -Dbar=2 ...'
    MVN_OPT=${MVN_OPT//','/' '}
    BUILDVER=$(echo ${BASE_SPARK_VERSION} | sed 's/\.//g')db

     # Determine Scala version based on Spark version
    # Spark 4.0+ uses Scala 2.13, earlier versions use 2.12
    if [[ "$BASE_SPARK_VERSION" == 4.* ]]; then
        export SCALA_BINARY_VER=2.13
    fi

    DBR_VER=$(cat /databricks/DBR_VERSION)
    if [[ "$DBR_VER" == '17.3' || "$DBR_VER" == '18.3' ]]; then
        # The Databricks build version identifies both the Spark and DBR versions.
        BUILDVER="$BUILDVER${DBR_VER//./}"
    fi

    # Databricks runtime jars referenced as system-scoped dependencies.
    JARDIR=/databricks/jars

    if [[ -n $SPARKSRCTGZ ]]
    then
        rm -rf spark-rapids
        mkdir spark-rapids
        echo  "tar -zxf $SPARKSRCTGZ -C spark-rapids"
        tar -zxf $SPARKSRCTGZ -C spark-rapids
        cd spark-rapids
    fi

    # Now, we can set the WORKSPACE
    export WORKSPACE=$PWD
    # Limit HTTP 429 backoff to 5 + 10 + 20 seconds before repository fallback.
    MVN_CMD="mvn -s jenkins/databricks/maven-settings.xml \
        -Dmaven.wagon.http.retryHandler.count=3 \
        -Dmaven.wagon.httpconnectionManager.maxBackoffSeconds=30"

    # Determine which pom to use based on Scala version
    if [[ "$SCALA_BINARY_VER" == "2.13" ]]; then
        POM_FILE="scala2.13/pom.xml"
    else
        POM_FILE="pom.xml"
    fi

    # getting the versions of CUDA, SCALA and SPARK_PLUGIN
    SPARK_PLUGIN_JAR_VERSION=$($MVN_CMD help:evaluate -q -f $POM_FILE -pl dist -Dexpression=project.version -DforceStdout)
    SCALA_VERSION=$($MVN_CMD help:evaluate -q -f $POM_FILE -pl dist -Dexpression=scala.binary.version -DforceStdout)
    CUDA_VERSION=$($MVN_CMD help:evaluate -q -f $POM_FILE -pl dist -Dexpression=cuda.version -DforceStdout)
    RAPIDS_BUILT_JAR=cudf-spark_$SCALA_VERSION-$SPARK_PLUGIN_JAR_VERSION.jar
    # whether to build a two-shim jar with the lowest supported upstream Spark version
    WITH_DEFAULT_UPSTREAM_SHIM=${WITH_DEFAULT_UPSTREAM_SHIM:-1}


    # Print a banner of the build configurations.
    printf '+ %*s +\n' 100 '' | tr ' ' =
    echo "Initializing build for Databricks:"
    echo
    echo "tgz                                           : ${SPARKSRCTGZ}"
    echo "Base Spark version                            : ${BASE_SPARK_VERSION}"
    echo "maven options                                 : ${MVN_OPT}"
    echo "workspace                                     : ${WORKSPACE}"
    echo "Scala version                                 : ${SCALA_VERSION}"
    echo "CUDA version                                  : ${CUDA_VERSION}"
    echo "Rapids build jar                              : ${RAPIDS_BUILT_JAR}"
    echo "Build Version                                 : ${BUILDVER}"
    echo "Include Default Spark Shim                    : ${WITH_DEFAULT_UPSTREAM_SHIM}"
    echo "Extra environments                            : ${EXTRA_ENVS}"
    printf '+ %*s +\n' 100 '' | tr ' ' =
}

# Generate the Databricks BOM referencing the runtime jars as system-scoped dependencies.
generate_dependencies()
{
    local pomDir=$(dirname $POM_FILE)
    local generatedPom="$pomDir/shim-deps/databricks/pom.xml"
    python thirdparty/spark-rapids-common/spark-home-deps/gen-spark-home-deps.py \
        --output-pom "$generatedPom" \
        --project-pom "$POM_FILE" \
        --scala-binary-version "$SCALA_VERSION" \
        --jar-dir "$JARDIR" \
        shim-deps/databricks/pom.xml.template
    sed -i "s|<!--DATABRICKS_BUILDVER_PROPERTY-->|<rapids.audit.databricks.buildver>${BUILDVER}</rapids.audit.databricks.buildver>|" "$generatedPom"
}

##########################
# Main script starts here
##########################
## 'foo=abc,bar=123,...' to 'export foo=abc bar=123 ...'
if [ -n "$EXTRA_ENVS" ]; then
    export ${EXTRA_ENVS//','/' '}
fi

initialize
./build/prepare-common-submodule.sh
generate_dependencies

if [[ "$WITH_BLOOP" == "1" ]]; then
    MVN_OPT="-DbloopInstall $MVN_OPT"
    MVN_PHASES="clean install"
    for jdk_ver in 17 11 8; do
      if [[ $jdk_ver == 8 ]]; then
        echo "WARNING: could not find an 11+ JDK. Bloop Project might not be fully functional" >&2
        exit 1
      fi

      jdk_home="/usr/lib/jvm/zulu${jdk_ver}"
      if ls $jdk_home > /dev/null; then
        export JAVA_HOME=$jdk_home
        break
      fi
    done

    WITH_DEFAULT_UPSTREAM_SHIM=0
else
    MVN_PHASES="clean package"
fi

# Build the RAPIDS plugin by running package command for databricks
$MVN_CMD -B -f $POM_FILE -Ddatabricks -Dbuildver=$BUILDVER $MVN_PHASES -DskipTests $MVN_OPT

if [[ "$RUN_UNIT_TESTS" == "true" ]]; then
    $MVN_CMD -B -f $POM_FILE -Ddatabricks -Dbuildver=$BUILDVER package -pl tests -am \
        -Dmaven.scaladoc.skip $MVN_OPT
fi

if [[ "$WITH_DEFAULT_UPSTREAM_SHIM" != "0" ]]; then
    echo "Building the default Spark shim and creating a two-shim dist jar"
    UPSTREAM_BUILDVER=$($MVN_CMD help:evaluate -q -f $POM_FILE -pl dist -Dexpression=buildver -DforceStdout)
    $MVN_CMD -B -f $POM_FILE -Dbuildver=$UPSTREAM_BUILDVER package -pl dist -am -DskipTests -Dmaven.scaladoc.skip $MVN_OPT \
        -Dincluded_buildvers=$UPSTREAM_BUILDVER,$BUILDVER
fi

# "Delete the unused object files to reduce the size of the Spark Rapids built tar."
# Determine the correct dist target directory based on which POM was used
if [[ "$SCALA_BINARY_VER" == "2.13" ]]; then
    DIST_TARGET="scala2.13/dist/target"
else
    DIST_TARGET="dist/target"
fi
rm -rf $DIST_TARGET/jni-deps/ $DIST_TARGET/jni-archive/
find $DIST_TARGET/parallel-world/ -mindepth 1 -maxdepth 1 ! -name META-INF -exec rm -rf {} +

cd /home/ubuntu
tar -zcf spark-rapids-built.tgz spark-rapids

# Back up spark rapids built jars for the CI_PART2 job to run integration tests
TEST_MODE=${TEST_MODE:-'DEFAULT'}
PLUGIN_BUILT_TGZ=${PLUGIN_BUILT_TGZ:-"$1"}
if [[ "$TEST_MODE" == "CI_PART1"  && -n "$PLUGIN_BUILT_TGZ" ]]; then
   mkdir -p $(dirname $PLUGIN_BUILT_TGZ)
   cp spark-rapids-built.tgz $PLUGIN_BUILT_TGZ
fi
