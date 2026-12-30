/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "placeholder_udf_name.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

std::unique_ptr<cudf::column> placeholder_udf_name(
  cudf::column_view const& input,
  cuda::stream_ref stream,
  cuda::mr::resource_ref<cuda::mr::device_accessible> mr)
{
  // TODO: Replace this placeholder with the actual CUDA/libcudf implementation.
  auto null_mask = cudf::create_null_mask(input.size(), cudf::mask_state::ALL_NULL, stream, mr);
  return cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, input.size(), std::move(null_mask), input.size(), stream, mr);
}
