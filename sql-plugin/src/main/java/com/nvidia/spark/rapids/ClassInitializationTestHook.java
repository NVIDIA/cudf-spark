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
package com.nvidia.spark.rapids;

/**
 * A dependency-free cooperative hook for testing concurrent class initialization.
 *
 * <p>The hook is null in production. Tests install it before initializing {@code GpuOverrides},
 * so the holder is already initialized and cannot add a class-initialization dependency to the
 * scenario under test.</p>
 */
public final class ClassInitializationTestHook {
  private static volatile Runnable gpuOverridesInitializerHook;

  private ClassInitializationTestHook() {
  }

  public static void onGpuOverridesInitialization() {
    Runnable hook = gpuOverridesInitializerHook;
    if (hook != null) {
      hook.run();
    }
  }

  static void setGpuOverridesInitializerHook(Runnable hook) {
    gpuOverridesInitializerHook = hook;
  }

  static void clearGpuOverridesInitializerHook() {
    gpuOverridesInitializerHook = null;
  }
}
