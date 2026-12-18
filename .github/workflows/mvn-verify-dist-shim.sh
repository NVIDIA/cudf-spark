#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Stage one shim's input to the multi-shim dist jar as a Maven repository tree.
#
# Usage: mvn-verify-dist-shim.sh SCALA_BINARY_VERSION BUILDVER OUTPUT_DIR [--installed]
#
# By default, copy the module jars that dist/build/package-parallel-worlds.py reads
# for every shim from this checkout's build output: sql-plugin-api, aggregator and
# the modules in dist/root-safe-module-classes.txt.
#
# The dist build also resolves the dependencies of the dist module's aggregator,
# so the job for the -Dbuildver shim passes --installed. It copies the POM, the
# main jar and the shim's jar of every module that Maven installed in the local
# repository, except the dist module.
set -euo pipefail

scala_ver=${1:?Scala binary version}
classifier=spark${2:?build version}
out=${3:?output directory}
mode=${4:-}

case "$scala_ver" in
    2.12) project_dir=. ;;
    2.13) project_dir=scala2.13 ;;
    *) echo "Unsupported Scala binary version: $scala_ver" >&2; exit 1 ;;
esac
mkdir -p "$out/com/nvidia"

if [[ "$mode" == --installed ]]; then
    repo=${MAVEN_REPOSITORY:-$HOME/.m2/repository}
    shopt -s nullglob
    staged=0
    # Maven writes maven-metadata-local.xml only for artifacts it installs, not for downloads.
    for metadata in "$repo"/com/nvidia/*/maven-metadata-local.xml; do
        artifact_dir=${metadata%/*}
        artifact=${artifact_dir##*/}
        [[ "$artifact" == "cudf-spark_$scala_ver" ]] && continue
        for version_dir in "$artifact_dir"/*/; do
            version=$(basename "$version_dir")
            mkdir -p "$out/com/nvidia/$artifact/$version"
            for file in "$artifact-$version.pom" "$artifact-$version.jar" "$artifact-$version-$classifier.jar"; do
                if [[ -f "$version_dir$file" ]]; then
                    cp "$version_dir$file" "$out/com/nvidia/$artifact/$version/"
                fi
            done
        done
        staged=$((staged + 1))
    done
    (( staged > 0 )) || { echo "No installed modules in $repo" >&2; exit 1; }
    exit 0
fi
[[ -z "$mode" ]] || { echo "Unknown option: $mode" >&2; exit 1; }

modules=(sql-plugin-api aggregator)
while read -r module || [[ -n "$module" ]]; do
    [[ -z "$module" || "$module" == \#* ]] || modules+=("$module")
done < dist/root-safe-module-classes.txt

for module in "${modules[@]}"; do
    artifact=cudf-spark-${module}_$scala_ver
    jars=("$project_dir/$module/target/$classifier/$artifact"-*-"$classifier.jar")
    if (( ${#jars[@]} != 1 )) || [[ ! -f "${jars[0]}" ]]; then
        echo "Expected one $artifact $classifier jar, found: ${jars[*]}" >&2
        exit 1
    fi
    version=${jars[0]##*/"$artifact"-}
    version=${version%-"$classifier".jar}
    dest=$out/com/nvidia/$artifact/$version
    mkdir -p "$dest"
    cp "${jars[0]}" "$dest/"
    cp "$project_dir/$module/pom.xml" "$dest/$artifact-$version.pom"
done
