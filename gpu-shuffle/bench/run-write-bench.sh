#!/bin/bash
#
# Copyright (c) 2026, NVIDIA CORPORATION.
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
# Run the GSM store's write benchmark (GsmWriteBench) in one JVM. Builds nothing: build the
# module first, which also writes the classpath this script uses:
#
#   mvn -pl gpu-shuffle -Dbuildver=357 -DskipTests package
#
#   gpu-shuffle/bench/run-write-bench.sh [key=value ...]
#
# Arguments go to GsmWriteBench: seconds or maps (one is required), parts, partKB, ingestThreads,
# zeroFrac, dirs, removeAfterWrite, disk, nvtx, conf.<key>=<value>. Environment: BUILDVER (default 357), JAVA_OPTS (default
# -Xmx8g), VERBOSE=1 for the store's INFO lines.
#
# NVTX ranges for an nsys capture: nvtx=true, e.g.
#   nsys profile -t nvtx,osrt -o rwb gpu-shuffle/bench/run-write-bench.sh nvtx=true seconds=30
set -euo pipefail

HERE=$(cd "$(dirname "$0")/.." && pwd)
BUILDVER=${BUILDVER:-357}
TARGET="$HERE/target/spark$BUILDVER"
CP_FILE="$TARGET/bench.classpath"

if [ ! -f "$CP_FILE" ] || [ ! -d "$TARGET/test-classes" ]; then
  echo "gpu-shuffle is not built for buildver $BUILDVER; run:" >&2
  echo "  mvn -pl gpu-shuffle -Dbuildver=$BUILDVER -DskipTests package" >&2
  exit 1
fi

LOGCONF="$HERE/bench/logging.properties"
if [ "${VERBOSE:-0}" = "1" ]; then
  LOGCONF="$HERE/bench/logging-verbose.properties"
else
  export GSM_LIFE_LOG=0
fi

exec java ${JAVA_OPTS:--Xmx8g} -Djava.util.logging.config.file="$LOGCONF" \
  -cp "$TARGET/test-classes:$TARGET/classes:$(cat "$CP_FILE")" \
  com.nvidia.spark.rapids.gsm.store.GsmWriteBench "$@"
