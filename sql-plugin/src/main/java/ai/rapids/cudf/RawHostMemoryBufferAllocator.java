/*
 * Copyright (c) 2026-2027, NVIDIA CORPORATION.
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
package ai.rapids.cudf;

/**
 * Allocates raw host buffers without losing the native address when constructing the Java
 * owner fails. Native allocation refusal is returned as null when {@code refuseAsNull} is set
 * so callers can treat it separately from Java heap failures.
 */
public final class RawHostMemoryBufferAllocator {
  private RawHostMemoryBufferAllocator() {
  }

  public static HostMemoryBuffer allocateRaw(long bytes, boolean refuseAsNull) {
    long address;
    try {
      address = UnsafeMemoryAccessor.allocate(bytes);
    } catch (OutOfMemoryError e) {
      if (refuseAsNull) {
        return null;
      }
      throw e;
    }

    try {
      return new HostMemoryBuffer(address, bytes);
    } catch (Throwable t) {
      UnsafeMemoryAccessor.free(address);
      throw t;
    }
  }
}
