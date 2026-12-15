/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream_view.hpp>

#include <cuda/memory_resource>

#include <memory>

std::unique_ptr<cudf::column> integer_multiply_by_2(
  cudf::column_view const& input,
  rmm::cuda_stream_view stream                           = cudf::get_default_stream(),
  cuda::mr::resource_ref<cuda::mr::device_accessible> mr = cudf::get_current_device_resource_ref());
