#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

# Resolve the POM in the build image, but fingerprint it on the runner: the image has no curl.
name="spark-ci-key-${GITHUB_RUN_ID:?}-${GITHUB_RUN_ATTEMPT:?}"
model_dir=$(mktemp -d "${RUNNER_TEMP:?}/gpu-effective.XXXXXXXX")
trap 'timeout 10s docker rm -f "$name" >/dev/null 2>&1 || :; rm -rf -- "$model_dir"' EXIT
case "$SCALA" in
  2.12) pom=dist/pom.xml ;;
  2.13) pom=scala2.13/dist/pom.xml ;;
  *) echo "Unsupported Scala version: $SCALA" >&2; exit 1 ;;
esac
# Use the test image's Maven and Java, not the runner's toolchain.
# shellcheck disable=SC2016
timeout -k 5s 5m docker run --rm --init --name "$name" --pull=never --platform "linux/$GPU_ARCH" \
  --user "$(id -u):$(id -g)" --mount "type=bind,src=$PWD,dst=/repo,readonly" --workdir /repo \
  --mount "type=bind,src=$model_dir,dst=/model" \
  -e HOME=/tmp/ci -e JAVA_HOME="/usr/lib/jvm/java-17-openjdk-$GPU_ARCH" \
  -e MAVEN_OPTS=-Duser.home=/tmp/ci --entrypoint /bin/bash "$IMAGE" -ec '
    mkdir -p "$HOME/.m2"
    cp .github/actions/maven-cache/settings.xml "$HOME/.m2/settings.xml"
    export PATH="$JAVA_HOME/bin:$PATH"
    exec mvn -B -q -N -f "$1" org.apache.maven.plugins:maven-help-plugin:3.5.1:effective-pom \
      -Doutput=/model/effective.xml' bash "$pom" >&2
snapshot=$(python3 - "$model_dir/effective.xml" <<'PY'
import runpy
import sys
from xml.etree import ElementTree

fingerprint = runpy.run_path(".github/actions/maven-cache/dependency-key.py")["dependency_key"]
print(fingerprint(ElementTree.parse(sys.argv[1]).getroot()))
PY
)
if [[ ! $snapshot =~ ^s1(\.[0-9a-f]{64})+$ || -z $INPUT_HASH || -z $PREMERGE_HASH ]]; then
  echo "Could not determine the Maven cache identity; continuing cold" >&2
  exit 1
fi
SCALA_VER=$SCALA bash .github/actions/maven-cache/cache-keys.sh "$snapshot"
