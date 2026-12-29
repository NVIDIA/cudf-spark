/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION.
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

import ai.rapids.cudf.ColumnVector;
import ai.rapids.cudf.DType;
import ai.rapids.cudf.HostColumnVector;
import ai.rapids.cudf.HostColumnVectorCore;
import ai.rapids.cudf.HostMemoryBuffer;

import java.math.BigDecimal;
import java.math.BigInteger;
import java.math.RoundingMode;
import java.nio.Buffer;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.IntBuffer;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.StringJoiner;
import java.util.function.Supplier;

/**
 * This is a copy of the cudf HostColumnVector.ColumnBuilder class.
 * Moving this here to allow for iterating on host memory oom handling.
 */
public final class RapidsHostColumnBuilder implements AutoCloseable {

  /**
   * The most a column can hold. String data bytes are addressed by Int offsets, and offsets need
   * one more entry than there are rows. Fixed-width elements and struct rows stop one below
   * Integer.MAX_VALUE, where the capacity caps of the original cuDF builder stopped them.
   */
  static final class Limits {
    final long maxStringBytes;
    final long maxFixedWidthElements;
    final long maxOffsetRows;
    final long maxStructRows;

    Limits(long maxStringBytes, long maxFixedWidthElements, long maxOffsetRows,
        long maxStructRows) {
      this.maxStringBytes = maxStringBytes;
      this.maxFixedWidthElements = maxFixedWidthElements;
      this.maxOffsetRows = maxOffsetRows;
      this.maxStructRows = maxStructRows;
    }
  }

  static final Limits PRODUCTION_LIMITS = new Limits(Integer.MAX_VALUE,
      Integer.MAX_VALUE - 1, Integer.MAX_VALUE - 2, Integer.MAX_VALUE - 1);

  private static final ThreadLocal<Limits> TEST_LIMITS = new ThreadLocal<>();

  /**
   * Test-only: runs body with lower limits for every builder this thread creates inside it.
   * Production code must never call this.
   */
  static <T> T withTestLimits(Limits limits, Supplier<T> body) {
    checkTestLimit(limits.maxStringBytes, PRODUCTION_LIMITS.maxStringBytes);
    checkTestLimit(limits.maxFixedWidthElements, PRODUCTION_LIMITS.maxFixedWidthElements);
    checkTestLimit(limits.maxOffsetRows, PRODUCTION_LIMITS.maxOffsetRows);
    checkTestLimit(limits.maxStructRows, PRODUCTION_LIMITS.maxStructRows);
    Limits previous = TEST_LIMITS.get();
    TEST_LIMITS.set(limits);
    try {
      return body.get();
    } finally {
      if (previous == null) {
        TEST_LIMITS.remove();
      } else {
        TEST_LIMITS.set(previous);
      }
    }
  }

  private static void checkTestLimit(long limit, long productionLimit) {
    if (limit <= 0 || limit > productionLimit) {
      throw new IllegalArgumentException("A test limit must be in (0, " + productionLimit +
          "], got " + limit);
    }
  }

  private static Limits currentLimits() {
    Limits testLimits = TEST_LIMITS.get();
    return testLimits == null ? PRODUCTION_LIMITS : testLimits;
  }

  private final Limits limits;
  private HostColumnVector.DataType dataType;
  private DType type;
  private HostMemoryBuffer data;
  private HostMemoryBuffer valid;
  private HostMemoryBuffer offsets;
  private long nullCount = 0l;
  //TODO nullable currently not used
  private boolean nullable;
  private long rows;
  private long estimatedRows;
  private long estimatedDataSize;
  private long rowCapacity = 0L;
  private long validCapacity = 0L;
  private List<RapidsHostColumnBuilder> childBuilders = new ArrayList<>();
  private Runnable nullHandler;

  // The limit checks in the grow methods keep currentIndex within Int32.Max. Storing it as a
  // long is to adapt HostMemoryBuffer.setXXX, which requires a long offset.
  private long currentIndex = 0;
  // Only for Strings: pointer of the byte (data) buffer
  private int currentStringByteIndex = 0;
  // Use bit shift instead of multiply to transform row offset to byte offset
  private int bitShiftBySize = 0;
  /**
   * The size in bytes of an offset entry
   */
  static final int OFFSET_SIZE = DType.INT32.getSizeInBytes();
  private static final int BIT_SHIFT_BY_OFFSET = (int) (Math.log(OFFSET_SIZE) / Math.log(2));
  private static final String ROW_COUNT_OVERFLOW_MSG =
      "Row count cannot go over Integer.MAX_VALUE";

  public RapidsHostColumnBuilder(HostColumnVector.DataType dataType, long estimatedRows) {
    this(dataType, estimatedRows, 0L, currentLimits());
  }

  /**
   * Creates a builder whose first allocations hold {@code estimatedRows} rows and
   * {@code estimatedDataSize} bytes of a STRING column or child rows of a LIST column.
   */
  public RapidsHostColumnBuilder(HostColumnVector.DataType dataType, long estimatedRows,
      long estimatedDataSize) {
    this(dataType, estimatedRows, estimatedDataSize, currentLimits());
  }

  private RapidsHostColumnBuilder(HostColumnVector.DataType dataType, long estimatedRows,
      long estimatedDataSize, Limits limits) {
    this.limits = limits;
    this.dataType = dataType;
    this.type = dataType.getType();
    this.nullable = dataType.isNullable();
    this.rows = 0;
    this.estimatedRows = Math.max(estimatedRows, 1L);
    this.estimatedDataSize = estimatedDataSize;
    this.bitShiftBySize = (int) (Math.log(this.type.getSizeInBytes()) / Math.log(2));

    // initialize the null handler according to the data type
    this.setupNullHandler();

    long childRows = type.equals(DType.LIST) && estimatedDataSize > 0
        ? estimatedDataSize : estimatedRows;
    for (int i = 0; i < dataType.getNumChildren(); i++) {
      childBuilders.add(
          new RapidsHostColumnBuilder(dataType.getChild(i), childRows, 0L, limits));
    }
  }

  /**
   * Snapshot of a builder and all of its children so the state can be restored if an exception
   * happens while appending a row. {@link #captureState(BuilderSnapshot)} can refill it.
   */
  public static final class BuilderSnapshot {
    private long rows;
    private long currentIndex;
    private long currentStringByteIndex;
    private final BuilderSnapshot[] childStates;

    private BuilderSnapshot(long rows,
        long currentIndex,
        long currentStringByteIndex,
        BuilderSnapshot[] childStates) {
      this.rows = rows;
      this.currentIndex = currentIndex;
      this.currentStringByteIndex = currentStringByteIndex;
      this.childStates = childStates;
    }
  }

  private BuilderSnapshot[] captureChildStates() {
    if (childBuilders.isEmpty()) {
      return null;
    }
    BuilderSnapshot[] childStates = new BuilderSnapshot[childBuilders.size()];
    for (int i = 0; i < childBuilders.size(); i++) {
      childStates[i] = childBuilders.get(i).captureState();
    }
    return childStates;
  }

  /**
   * Capture the current state of this builder and all of its children. This is intended to be
   * inexpensive state used to rollback partial row additions if host memory allocation fails
   * while materializing the row.
   */
  public BuilderSnapshot captureState() {
    return new BuilderSnapshot(rows, currentIndex, currentStringByteIndex, captureChildStates());
  }

  /**
   * Refills a snapshot that {@code captureState()} returned for this builder, so that a caller
   * taking one per row allocates it only once.
   */
  public void captureState(BuilderSnapshot into) {
    into.rows = rows;
    into.currentIndex = currentIndex;
    into.currentStringByteIndex = currentStringByteIndex;
    if (into.childStates != null) {
      for (int i = 0; i < into.childStates.length; i++) {
        childBuilders.get(i).captureState(into.childStates[i]);
      }
    }
  }

  /**
   * Restore the builder to a previously captured snapshot. This will also restore child builders
   * to their corresponding snapshots.
   *
   * @param snapshot the snapshot captured earlier via {@code captureState()}
   */
  public void restoreState(BuilderSnapshot snapshot) {
    if (snapshot == null) {
      throw new IllegalArgumentException("snapshot cannot be null");
    }
    long previousIndex = this.currentIndex;
    if (valid != null) {
      // Non-null appends can grow the data buffers without growing the validity bitmap.
      // Unallocated validity bits are implicitly valid and need no rollback.
      long allocatedEnd = Math.min(previousIndex, valid.getLength() * Byte.SIZE);
      for (long index = snapshot.currentIndex; index < allocatedEnd; index++) {
        nullCount -= setValidAt(valid, index);
      }
    }
    this.rows = snapshot.rows;
    this.currentIndex = snapshot.currentIndex;
    this.currentStringByteIndex = Math.toIntExact(snapshot.currentStringByteIndex);
    if (snapshot.childStates != null) {
      if (snapshot.childStates.length != childBuilders.size()) {
        throw new IllegalStateException(
            "Mismatch between snapshot child count and current child builders");
      }
      for (int i = 0; i < snapshot.childStates.length; i++) {
        childBuilders.get(i).restoreState(snapshot.childStates[i]);
      }
    }
  }

  private void setupNullHandler() {
    if (this.type == DType.LIST) {
      this.nullHandler = () -> {
        this.growListBuffersAndRows();
        this.growValidBuffer();
        setNullAt(currentIndex++);
        offsets.setInt(currentIndex << BIT_SHIFT_BY_OFFSET, childBuilders.get(0).getCurrentIndex());
      };
    } else if (this.type == DType.STRING) {
      this.nullHandler = () -> {
        this.growStringBuffersAndRows(0);
        this.growValidBuffer();
        setNullAt(currentIndex++);
        offsets.setInt(currentIndex << BIT_SHIFT_BY_OFFSET, currentStringByteIndex);
      };
    } else if (this.type == DType.STRUCT) {
      this.nullHandler = () -> {
        this.growStructBuffersAndRows();
        this.growValidBuffer();
        setNullAt(currentIndex++);
        for (RapidsHostColumnBuilder childBuilder : childBuilders) {
          childBuilder.appendNull();
        }
      };
    } else {
      this.nullHandler = () -> {
        this.growFixedWidthBuffersAndRows();
        this.growValidBuffer();
        setNullAt(currentIndex++);
      };
    }
  }

  public HostColumnVector build() {
    List<HostColumnVectorCore> hostColumnVectorCoreList = new ArrayList<>();
    HostColumnVector hostColumnVector = null;
    try {
      for (RapidsHostColumnBuilder childBuilder : childBuilders) {
        hostColumnVectorCoreList.add(childBuilder.buildNestedInternal());
      }
      // Aligns the valid buffer size with other buffers in terms of row size, because it grows lazily.
      if (valid != null) {
        growValidBuffer();
      }
      // Increment the reference counts before creating the HostColumnVector, so we can
      // keep track of them properly
      if (data != null) {
        data.incRefCount();
      }
      if (valid != null) {
        valid.incRefCount();
      }
      if (offsets != null) {
        offsets.incRefCount();
      }
      hostColumnVector = new HostColumnVector(type, rows,
          Optional.of(nullCount), data, valid, offsets, hostColumnVectorCoreList);
    } finally {
      if (hostColumnVector == null) {
        // Something bad happened, and we need to clean up after ourselves
        for (HostColumnVectorCore hcv : hostColumnVectorCoreList) {
          if (hcv != null) {
            hcv.close();
          }
        }
      }
    }
    return hostColumnVector;
  }

  private HostColumnVectorCore buildNestedInternal() {
    List<HostColumnVectorCore> hostColumnVectorCoreList = new ArrayList<>();
    HostColumnVectorCore ret = null;
    try {
      for (RapidsHostColumnBuilder childBuilder : childBuilders) {
        hostColumnVectorCoreList.add(childBuilder.buildNestedInternal());
      }
      // Aligns the valid buffer size with other buffers in terms of row size, because it grows lazily.
      if (valid != null) {
        growValidBuffer();
      }
      // Increment the reference counts before creating the HostColumnVector, so we can
      // keep track of them properly
      if (data != null) {
        data.incRefCount();
      }
      if (valid != null) {
        valid.incRefCount();
      }
      if (offsets != null) {
        offsets.incRefCount();
      }
      ret = new HostColumnVectorCore(type, rows, Optional.of(nullCount), data, valid,
          offsets, hostColumnVectorCoreList);
    } finally {
      if (ret == null) {
        // Something bad happened, and we need to clean up after ourselves
        for (HostColumnVectorCore hcv : hostColumnVectorCoreList) {
          if (hcv != null) {
            hcv.close();
          }
        }
      }
    }
    return ret;
  }

  @SuppressWarnings({"rawtypes", "unchecked"})
  public RapidsHostColumnBuilder appendLists(List... inputLists) {
    for (List inputList : inputLists) {
      // one row
      append(inputList);
    }
    return this;
  }

  public RapidsHostColumnBuilder appendStructValues(List<HostColumnVector.StructData> inputList) {
    for (HostColumnVector.StructData structInput : inputList) {
      // one row
      append(structInput);
    }
    return this;
  }

  public RapidsHostColumnBuilder appendStructValues(HostColumnVector.StructData... inputList) {
    for (HostColumnVector.StructData structInput : inputList) {
      append(structInput);
    }
    return this;
  }

  /**
   * Grows valid buffer lazily. The valid buffer won't be materialized until the first null
   * value appended. This method reuses the rowCapacity to track the sizes of column.
   * Therefore, please call specific growBuffer method to update rowCapacity before calling
   * this method.
   */
  private void growValidBuffer() {
    if (valid == null) {
      // This is the same as ColumnView.getValidityBufferSize
      // number of bytes required = Math.ceil(number of bits / 8)
      long actualBytes = ((rowCapacity) + 7) >> 3;
      // padding to the adding boundary(64 bytes)
      long maskBytes = ((actualBytes + 63) >> 6) << 6;
      valid = HostMemoryBuffer.allocate(maskBytes);
      valid.setMemory(0, valid.getLength(), (byte) 0xFF);
      validCapacity = rowCapacity;
      return;
    }
    if (validCapacity < rowCapacity) {
      // This is the same as ColumnView.getValidityBufferSize
      // number of bytes required = Math.ceil(number of bits / 8)
      long actualBytes = ((rowCapacity) + 7) >> 3;
      // padding to the adding boundary(64 bytes)
      long maskBytes = ((actualBytes + 63) >> 6) << 6;
      HostMemoryBuffer newValid = HostMemoryBuffer.allocate(maskBytes);
      newValid.setMemory(0, newValid.getLength(), (byte) 0xFF);
      valid = copyBuffer(newValid, valid);
      validCapacity = rowCapacity;
    }
  }

  /**
   * A method automatically grows data buffer for fixed-width columns as needed along with
   * incrementing the row counts. Please call this method before appending any value or null.
   */
  private void growFixedWidthBuffersAndRows() {
    growFixedWidthBuffersAndRows(1);
  }

  /**
   * A method automatically grows data buffer for fixed-width columns for a given size as needed
   * along with incrementing the row counts. Please call this method before appending
   * multiple values or nulls.
   */
  private void growFixedWidthBuffersAndRows(int numRows) {
    // Capacities never exceed the limits, so only a buffer that must grow can reach one.
    if ((data == null || rows + numRows > rowCapacity) &&
        rows + numRows > limits.maxFixedWidthElements) {
      throw limitExceeded("The number of elements", rows + numRows,
          limits.maxFixedWidthElements);
    }
    assert rows + numRows <= Integer.MAX_VALUE : ROW_COUNT_OVERFLOW_MSG;
    rows += numRows;

    if (data == null) {
      long neededSize = Math.min(Math.max(rows, estimatedRows), limits.maxFixedWidthElements);
      data = HostMemoryBuffer.allocate(neededSize << bitShiftBySize);
      rowCapacity = neededSize;
    } else if (rows > rowCapacity) {
      long neededSize = Math.max(rows, rowCapacity * 2);
      long newCap = Math.min(neededSize, limits.maxFixedWidthElements);
      data = copyBuffer(HostMemoryBuffer.allocate(newCap << bitShiftBySize), data);
      rowCapacity = newCap;
    }
  }

  /**
   * A method automatically grows offsets buffer for list columns as needed along with
   * incrementing the row counts. Please call this method before appending any value or null.
   */
  private void growListBuffersAndRows() {
    growListBuffersAndRows(1);
  }

  private void growListBuffersAndRows(int numRows) {
    if (offsets == null || rows + numRows > rowCapacity) {
      checkOffsetRows(numRows);
    }
    assert rows + numRows + 1 <= Integer.MAX_VALUE : ROW_COUNT_OVERFLOW_MSG;
    rows += numRows;

    if (offsets == null) {
      long initialRows = Math.max(rows, Math.min(estimatedRows, limits.maxOffsetRows));
      offsets = HostMemoryBuffer.allocate((initialRows + 1) << BIT_SHIFT_BY_OFFSET);
      offsets.setInt(0, 0);
      rowCapacity = initialRows;
    } else if (rows > rowCapacity) {
      long newCap = Math.min(Math.max(rows, rowCapacity * 2), limits.maxOffsetRows);
      offsets = copyBuffer(HostMemoryBuffer.allocate((newCap + 1) << BIT_SHIFT_BY_OFFSET), offsets);
      rowCapacity = newCap;
    }
  }

  /**
   * A method automatically grows offsets and data buffer for string columns as needed along with
   * incrementing the row counts. Please call this method before appending any value or null.
   *
   * @param stringLength number of bytes required by the next row
   */
  private void growStringBuffersAndRows(int stringLength) {
    // Short enough for the JIT to inline into each per-row append, which it does not do for the
    // general method below.
    if (offsets != null && rows < rowCapacity &&
        currentStringByteIndex + (long) stringLength <= data.getLength()) {
      rows++;
      return;
    }
    growStringBuffersAndRows(1, stringLength);
  }

  /**
   * Grows the offsets and data buffers of a string column for {@code numRows} more rows that
   * hold {@code numBytes} bytes, along with incrementing the row count.
   */
  private void growStringBuffersAndRows(int numRows, long numBytes) {
    long currentLength = currentStringByteIndex + numBytes;
    if (offsets == null || rows + numRows > rowCapacity || currentLength > data.getLength()) {
      checkOffsetRows(numRows);
      if (currentLength > limits.maxStringBytes) {
        throw limitExceeded("The string data size in bytes", currentLength,
            limits.maxStringBytes);
      }
    }
    assert rows + numRows + 1 <= Integer.MAX_VALUE : ROW_COUNT_OVERFLOW_MSG;
    rows += numRows;

    if (offsets == null) {
      // Initialize data buffer with at least 1 byte in case the first appended value is null.
      data = HostMemoryBuffer.allocate(Math.max(1,
          Math.max(numBytes, Math.min(estimatedDataSize, limits.maxStringBytes))));
      long initialRows = Math.max(rows, Math.min(estimatedRows, limits.maxOffsetRows));
      offsets = HostMemoryBuffer.allocate((initialRows + 1) << BIT_SHIFT_BY_OFFSET);
      offsets.setInt(0, 0);
      rowCapacity = initialRows;
      return;
    }

    if (rows > rowCapacity) {
      long newCap = Math.min(Math.max(rows, rowCapacity * 2), limits.maxOffsetRows);
      offsets = copyBuffer(HostMemoryBuffer.allocate((newCap + 1) << BIT_SHIFT_BY_OFFSET), offsets);
      rowCapacity = newCap;
    }

    if (currentLength > data.getLength()) {
      long requiredLength = data.getLength();
      do {
        requiredLength = requiredLength * 2;
      } while (currentLength > requiredLength);
      requiredLength = Math.min(requiredLength, limits.maxStringBytes);
      data = copyBuffer(HostMemoryBuffer.allocate(requiredLength), data);
    }
  }

  private void checkOffsetRows(int numRows) {
    if (rows + numRows > limits.maxOffsetRows) {
      throw limitExceeded("The number of rows", rows + numRows, limits.maxOffsetRows);
    }
  }

  /**
   * For struct columns, we only need to update rows and rowCapacity (for the growth of
   * valid buffer), because struct columns hold no buffer itself.
   * Please call this method before appending any value or null.
   */
  private void growStructBuffersAndRows() {
    if ((rowCapacity == 0 || rows + 1 > rowCapacity) && rows + 1 > limits.maxStructRows) {
      throw limitExceeded("The number of rows", rows + 1, limits.maxStructRows);
    }
    assert rows + 1 <= Integer.MAX_VALUE : ROW_COUNT_OVERFLOW_MSG;
    rows++;

    if (rowCapacity == 0) {
      rowCapacity = Math.min(estimatedRows, limits.maxStructRows);
    } else if (rows > rowCapacity) {
      rowCapacity = Math.min(rowCapacity * 2, limits.maxStructRows);
    }
  }

  private HostMemoryBuffer copyBuffer(HostMemoryBuffer targetBuffer, HostMemoryBuffer buffer) {
    try {
      targetBuffer.copyFromHostBuffer(0, buffer, 0, buffer.getLength());
      buffer.close();
      buffer = targetBuffer;
      targetBuffer = null;
    } finally {
      if (targetBuffer != null) {
        targetBuffer.close();
      }
    }
    return buffer;
  }

  /**
   * Set the validity bit to null for the given index.
   *
   * @param valid the buffer to set it in.
   * @param index the index to set it at.
   * @return 1 if validity changed else 0 if it already was null.
   */
  static int setNullAt(HostMemoryBuffer valid, long index) {
    long bucket = index / 8;
    byte currentByte = valid.getByte(bucket);
    int bitmask = ~(1 << (index % 8));
    int ret = (currentByte >> (index % 8)) & 0x1;
    currentByte &= bitmask;
    valid.setByte(bucket, currentByte);
    return ret;
  }

  private static long setValidAt(HostMemoryBuffer valid, long index) {
    long bucket = index / 8;
    byte currentByte = valid.getByte(bucket);
    int bitmask = 1 << (index % 8);
    long wasNull = (currentByte & bitmask) == 0 ? 1 : 0;
    currentByte |= bitmask;
    valid.setByte(bucket, currentByte);
    return wasNull;
  }

  /**
   * Method that sets the null bit in the validity vector
   *
   * @param index the row index at which the null is marked
   */
  private void setNullAt(long index) {
    assert index < rows : "Index for null value should fit the column with " + rows + " rows";
    nullCount += setNullAt(valid, index);
  }

  private ColumnLimitExceededException limitExceeded(String what, long attempted, long limit) {
    return new ColumnLimitExceededException(what + " would be " + attempted +
        ", exceeding the limit of " + limit + " for a column of cuDF type " + type,
        "split the input into smaller batches or partitions, or reduce the size of individual " +
            "values");
  }

  public final long appendNull() {
    final long prevValidSize = valid == null ? 0L : valid.getLength();
    nullHandler.run();
    return valid.getLength() - prevValidSize;
  }

  //For structs
  private long append(HostColumnVector.StructData structData) {
    assert type.isNestedType();
    if (type.equals(DType.STRUCT)) {
      if (structData == null || structData.isNull()) {
        return appendNull();
      } else {
        long bytesAppended = 0;
        for (int i = 0; i < structData.getNumFields(); i++) {
          RapidsHostColumnBuilder childBuilder = childBuilders.get(i);
          bytesAppended += appendChildOrNull(childBuilder, structData.getField(i));
        }
        endStruct();
        return bytesAppended;
      }
    } else {
      return 0;
    }
  }

  private boolean allChildrenHaveSameIndex() {
    if (childBuilders.size() > 0) {
      int expected = childBuilders.get(0).getCurrentIndex();
      for (RapidsHostColumnBuilder child : childBuilders) {
        if (child.getCurrentIndex() != expected) {
          return false;
        }
      }
    }
    return true;
  }

  /**
   * If you want to build up a struct column you can get each child `builder.getChild(N)` and
   * append to all of them, then when you are done call `endStruct` to update this builder.
   * Do not start to append to the child and then append a null to this without ending the struct
   * first or you might not get the results that you expected.
   *
   * @return this for chaining.
   */
  public RapidsHostColumnBuilder endStruct() {
    assert type.equals(DType.STRUCT) : "This only works for structs";
    assert allChildrenHaveSameIndex() : "Appending structs data appears to be off " +
        childBuilders + " should all have the same currentIndex " + type;
    growStructBuffersAndRows();
    currentIndex++;
    return this;
  }

  /**
   * If you want to build up a list column you can get `builder.getChild(0)` and append to than,
   * then when you are done call `endList` and everything that was appended to that builder
   * will now be in the next list. Do not start to append to the child and then append a null
   * to this without ending the list first or you might not get the results that you expected.
   *
   * @return this for chaining.
   */
  public RapidsHostColumnBuilder endList() {
    assert type.equals(DType.LIST);
    growListBuffersAndRows();
    offsets.setInt(++currentIndex << BIT_SHIFT_BY_OFFSET, childBuilders.get(0).getCurrentIndex());
    return this;
  }

  // For lists
  private <T> long append(List<T> inputList) {
    if (inputList == null) {
      return appendNull();
    } else {
      long bytesAppended = 0;
      RapidsHostColumnBuilder childBuilder = childBuilders.get(0);
      for (Object listElement : inputList) {
        bytesAppended += appendChildOrNull(childBuilder, listElement);
      }
      endList();
      return bytesAppended;
    }
  }

  private long appendChildOrNull(RapidsHostColumnBuilder childBuilder, Object listElement) {
    if (listElement == null) {
      return childBuilder.appendNull();
    } else if (listElement instanceof Integer) {
      return childBuilder.append((Integer) listElement);
    } else if (listElement instanceof String) {
      return childBuilder.append((String) listElement);
    } else if (listElement instanceof Double) {
      return childBuilder.append((Double) listElement);
    } else if (listElement instanceof Float) {
      return childBuilder.append((Float) listElement);
    } else if (listElement instanceof Boolean) {
      return childBuilder.append((Boolean) listElement);
    } else if (listElement instanceof Long) {
      return childBuilder.append((Long) listElement);
    } else if (listElement instanceof Byte) {
      return childBuilder.append((Byte) listElement);
    } else if (listElement instanceof Short) {
      return childBuilder.append((Short) listElement);
    } else if (listElement instanceof BigDecimal) {
      return childBuilder.append((BigDecimal) listElement);
    } else if (listElement instanceof BigInteger) {
      return childBuilder.append((BigInteger) listElement);
    } else if (listElement instanceof List) {
      return childBuilder.append((List<?>) listElement);
    } else if (listElement instanceof HostColumnVector.StructData) {
      return childBuilder.append((HostColumnVector.StructData) listElement);
    } else if (listElement instanceof byte[]) {
      return childBuilder.appendUTF8String((byte[]) listElement);
    } else {
      throw new IllegalStateException("Unexpected element type: " + listElement.getClass());
    }
  }

  @Deprecated
  public void incrCurrentIndex() {
    currentIndex = currentIndex + 1;
  }

  public int getCurrentIndex() {
    return Math.toIntExact(currentIndex);
  }

  @Deprecated
  public int getCurrentByteIndex() {
    return currentStringByteIndex;
  }

  public final long append(byte value) {
    growFixedWidthBuffersAndRows();
    assert type.isBackedByByte();
    assert currentIndex < rows;
    data.setByte(currentIndex++ << bitShiftBySize, value);
    return 1;
  }

  public final long append(short value) {
    growFixedWidthBuffersAndRows();
    assert type.isBackedByShort();
    assert currentIndex < rows;
    data.setShort(currentIndex++ << bitShiftBySize, value);
    return 2;
  }

  public final long append(int value) {
    growFixedWidthBuffersAndRows();
    assert type.isBackedByInt();
    assert currentIndex < rows;
    data.setInt(currentIndex++ << bitShiftBySize, value);
    return 4;
  }

  public final long append(long value) {
    growFixedWidthBuffersAndRows();
    assert type.isBackedByLong();
    assert currentIndex < rows;
    data.setLong(currentIndex++ << bitShiftBySize, value);
    return 8;
  }

  public final long append(float value) {
    growFixedWidthBuffersAndRows();
    assert type.equals(DType.FLOAT32);
    assert currentIndex < rows;
    data.setFloat(currentIndex++ << bitShiftBySize, value);
    return 4;
  }

  public final long append(double value) {
    growFixedWidthBuffersAndRows();
    assert type.equals(DType.FLOAT64);
    assert currentIndex < rows;
    data.setDouble(currentIndex++ << bitShiftBySize, value);
    return 8;
  }

  public final long append(boolean value) {
    growFixedWidthBuffersAndRows();
    assert type.equals(DType.BOOL8);
    assert currentIndex < rows;
    data.setBoolean(currentIndex++ << bitShiftBySize, value);
    return 1;
  }

  public long append(BigDecimal value) {
    return append(value.setScale(-type.getScale(), RoundingMode.UNNECESSARY).unscaledValue());
  }

  private static byte[] convertDecimal128FromJavaToCudf(byte[] bytes) {
    byte[] finalBytes = new byte[16]; //hack
    byte lastByte = bytes[0];
    //Convert to 2's complement representation and make sure the sign bit is extended correctly
    byte setByte = (lastByte & 0x80) > 0 ? (byte) 0xff : (byte) 0x00;
    for (int i = bytes.length; i < finalBytes.length; i++) {
      finalBytes[i] = setByte;
    }
    // After setting the sign bits, reverse the rest of the bytes for endianness
    for (int k = 0; k < bytes.length; k++) {
      finalBytes[k] = bytes[bytes.length - k - 1];
    }
    return finalBytes;
  }

  public long append(BigInteger unscaledVal) {
    growFixedWidthBuffersAndRows();
    assert currentIndex < rows;
    if (type.getTypeId() == DType.DTypeEnum.DECIMAL32) {
      data.setInt(currentIndex++ << bitShiftBySize, unscaledVal.intValueExact());
      return 4;
    } else if (type.getTypeId() == DType.DTypeEnum.DECIMAL64) {
      data.setLong(currentIndex++ << bitShiftBySize, unscaledVal.longValueExact());
      return 8;
    } else if (type.getTypeId() == DType.DTypeEnum.DECIMAL128) {
      byte[] unscaledValueBytes = unscaledVal.toByteArray();
      byte[] result = convertDecimal128FromJavaToCudf(unscaledValueBytes);
      data.setBytes(currentIndex++ << bitShiftBySize, result, 0, result.length);
      return result.length;
    } else {
      throw new IllegalStateException(type + " is not a supported decimal type.");
    }
  }

  public long append(String value) {
    assert value != null : "appendNull must be used to append null strings";
    return appendUTF8String(value.getBytes(StandardCharsets.UTF_8));
  }

  public long appendUTF8String(byte[] value) {
    return appendUTF8String(value, 0, value.length);
  }

  public long appendUTF8String(byte[] value, int srcOffset, int length) {
    assert value != null : "appendNull must be used to append null strings";
    assert srcOffset >= 0;
    assert length >= 0;
    assert length <= value.length - srcOffset;
    assert type.equals(DType.STRING) : " type " + type + " is not String";
    growStringBuffersAndRows(length);
    assert currentIndex < rows;
    if (length > 0) {
      data.setBytes(currentStringByteIndex, value, srcOffset, length);
    }
    currentStringByteIndex += length;
    offsets.setInt(++currentIndex << BIT_SHIFT_BY_OFFSET, currentStringByteIndex);
    return length;
  }

  /**
   * Append multiple non-null byte values.
   */
  public RapidsHostColumnBuilder append(byte[] value, int srcOffset, int length) {
    assert type.isBackedByByte();
    assert srcOffset >= 0;
    assert length >= 0;
    assert length + srcOffset <= value.length;

    if (length > 0) {
      growFixedWidthBuffersAndRows(length);
      assert currentIndex < rows;
      data.setBytes(currentIndex, value, srcOffset, length);
    }
    currentIndex += length;
    return this;
  }

  /**
   * Appends byte to a LIST of INT8/UINT8
   */
  public RapidsHostColumnBuilder appendByteList(byte[] value) {
    return appendByteList(value, 0, value.length);
  }

  /**
   * Appends bytes to a LIST of INT8/UINT8
   */
  public RapidsHostColumnBuilder appendByteList(byte[] value, int srcOffset, int length) {
    assert value != null : "appendNull must be used to append null bytes";
    assert type.equals(DType.LIST) : " type " + type + " is not LIST";
    getChild(0).append(value, srcOffset, length);
    return endList();
  }

  // The bulk appends below take buffers laid out as in Arrow, which cuDF shares for these types:
  // values back to back, 32-bit offsets for variable-width rows, and a validity bitmap with bit i
  // for row i. nulls must be the number of null rows, and validity may be null when it is 0.
  // They must be public, as HostColumnarToGpu can be in another runtime package (see Classloader
  // Coupling in docs/dev/shims.md), so they check their arguments without assertions.

  /**
   * Appends {@code numRows} fixed-width values.
   *
   * @return the number of bytes appended
   */
  public long appendFixedWidth(ByteBuffer values, ByteBuffer validity, int numRows, long nulls) {
    checkBulkType(!type.isNestedType() && !type.equals(DType.STRING) && !type.equals(DType.BOOL8));
    checkNulls(validity, numRows, nulls);
    long firstRow = currentIndex;
    long bytes = (long) numRows << bitShiftBySize;
    if (numRows > 0) {
      growFixedWidthBuffersAndRows(numRows);
      copyFrom(values, 0, data, firstRow << bitShiftBySize, bytes);
      currentIndex += numRows;
      appendNulls(validity, firstRow, numRows, nulls);
    }
    return bytes;
  }

  /**
   * Appends {@code numRows} booleans packed one bit per row.
   *
   * @return the number of bytes appended
   */
  public long appendBooleanBits(ByteBuffer bits, ByteBuffer validity, int numRows, long nulls) {
    checkBulkType(type.equals(DType.BOOL8));
    checkNulls(validity, numRows, nulls);
    long firstRow = currentIndex;
    if (numRows > 0) {
      growFixedWidthBuffersAndRows(numRows);
      for (int i = 0; i < numRows; i++) {
        data.setByte(firstRow + i, (byte) ((bits.get(i >> 3) >> (i & 7)) & 1));
      }
      currentIndex += numRows;
      appendNulls(validity, firstRow, numRows, nulls);
    }
    return numRows;
  }

  /**
   * Appends {@code numRows} strings stored in {@code chars} at the given {@code offsets}.
   * Null rows must be empty.
   *
   * @return the number of bytes appended, including the offsets
   */
  public long appendStrings(ByteBuffer offsets, ByteBuffer chars, ByteBuffer validity,
      int numRows, long nulls) {
    checkBulkType(type.equals(DType.STRING));
    checkNulls(validity, numRows, nulls);
    if (numRows == 0) {
      return 0;
    }
    ByteBuffer srcOffsets = offsets.duplicate().order(ByteOrder.LITTLE_ENDIAN);
    int first = srcOffsets.getInt(0);
    int length = srcOffsets.getInt(numRows << BIT_SHIFT_BY_OFFSET) - first;
    long firstRow = currentIndex;
    int firstByte = currentStringByteIndex;
    growStringBuffersAndRows(numRows, length);
    copyFrom(chars, first, data, firstByte, length);
    copyOffsets(srcOffsets, first, firstByte, firstRow, numRows);
    currentStringByteIndex += length;
    currentIndex += numRows;
    appendNulls(validity, firstRow, numRows, nulls);
    return length + ((long) numRows << BIT_SHIFT_BY_OFFSET);
  }

  /**
   * Appends {@code numRows} byte lists stored in {@code bytes} at the given {@code offsets}, to
   * a LIST of INT8/UINT8. Null rows must be empty.
   *
   * @return the number of bytes appended, including the offsets
   */
  public long appendByteLists(ByteBuffer offsets, ByteBuffer bytes, ByteBuffer validity,
      int numRows, long nulls) {
    checkBulkType(type.equals(DType.LIST) && getChild(0).type.isBackedByByte());
    checkNulls(validity, numRows, nulls);
    if (numRows == 0) {
      return 0;
    }
    // Rejects too many rows before the child changes.
    checkOffsetRows(numRows);
    ByteBuffer srcOffsets = offsets.duplicate().order(ByteOrder.LITTLE_ENDIAN);
    int first = srcOffsets.getInt(0);
    int length = srcOffsets.getInt(numRows << BIT_SHIFT_BY_OFFSET) - first;
    RapidsHostColumnBuilder child = getChild(0);
    long firstRow = currentIndex;
    int firstChild = child.getCurrentIndex();
    if (length > 0) {
      child.growFixedWidthBuffersAndRows(length);
      copyFrom(bytes, first, child.data, firstChild, length);
      child.currentIndex += length;
    }
    growListBuffersAndRows(numRows);
    copyOffsets(srcOffsets, first, firstChild, firstRow, numRows);
    currentIndex += numRows;
    appendNulls(validity, firstRow, numRows, nulls);
    return length + ((long) numRows << BIT_SHIFT_BY_OFFSET);
  }

  private void checkBulkType(boolean supported) {
    if (!supported) {
      throw new IllegalStateException("This bulk append does not support a column of type " +
          type);
    }
  }

  // The column takes its null count from nulls, so it must match the validity.
  private static void checkNulls(ByteBuffer validity, int numRows, long nulls) {
    if (numRows < 0) {
      throw new IllegalArgumentException("The number of rows cannot be negative, got " + numRows);
    }
    long validityNulls = 0;
    if (validity != null) {
      int fullBytes = numRows >> 3;
      for (int b = 0; b < fullBytes; b++) {
        validityNulls += Byte.SIZE - Integer.bitCount(validity.get(b) & 0xFF);
      }
      int tailRows = numRows & 7;
      if (tailRows > 0) {
        validityNulls += tailRows -
            Integer.bitCount(validity.get(fullBytes) & ((1 << tailRows) - 1));
      }
    }
    if (nulls != validityNulls) {
      throw new IllegalArgumentException("The null count is " + nulls + ", but the validity has " +
          validityNulls + " nulls in " + numRows + " rows");
    }
  }

  private static void copyFrom(ByteBuffer src, int srcOffset, HostMemoryBuffer dst,
      long dstOffset, long length) {
    if (length > 0) {
      ByteBuffer from = src.duplicate();
      // Through Buffer, as JDK 9+ overrides these in ByteBuffer: the class must be the same
      // bytecode whichever JDK compiles it, and must run on Java 8.
      ((Buffer) from).limit(Math.toIntExact(srcOffset + length)).position(srcOffset);
      dst.asByteBuffer(dstOffset, Math.toIntExact(length)).put(from);
    }
  }

  // Rebases the offsets of rows 1..numRows from the source data start to this column's.
  private void copyOffsets(ByteBuffer srcOffsets, int srcFirst, long dstFirst, long firstRow,
      int numRows) {
    long delta = dstFirst - srcFirst;
    if (delta == 0) {
      copyFrom(srcOffsets, Integer.BYTES, offsets, (firstRow + 1) << BIT_SHIFT_BY_OFFSET,
          (long) numRows << BIT_SHIFT_BY_OFFSET);
      return;
    }
    // The limits keep the data length, and so every offset, within an int.
    int shift = Math.toIntExact(delta);
    IntBuffer src = srcOffsets.duplicate().order(ByteOrder.LITTLE_ENDIAN).asIntBuffer();
    IntBuffer dst = offsets.asByteBuffer((firstRow + 1) << BIT_SHIFT_BY_OFFSET,
        numRows << BIT_SHIFT_BY_OFFSET).order(ByteOrder.LITTLE_ENDIAN).asIntBuffer();
    for (int i = 0; i < numRows; i++) {
      dst.put(i, src.get(i + 1) + shift);
    }
  }

  private void appendNulls(ByteBuffer validity, long firstRow, int numRows, long nulls) {
    if (nulls > 0) {
      growValidBuffer();
      if ((firstRow & 7) == 0) {
        long firstByte = firstRow >> 3;
        int fullBytes = numRows >> 3;
        copyFrom(validity, 0, valid, firstByte, fullBytes);
        int tailRows = numRows & 7;
        if (tailRows > 0) {
          // The bits past the last row stay set for rows appended later.
          byte last = (byte) (validity.get(fullBytes) | (0xFF << tailRows));
          valid.setByte(firstByte + fullBytes, last);
        }
        nullCount += nulls;
        return;
      }
      // Clears the bits of the null rows a source byte at a time: the bits of rows not appended
      // yet are all set.
      int shift = (int) (firstRow & 7);
      long firstByte = firstRow >> 3;
      int srcBytes = (numRows + 7) >> 3;
      for (int b = 0; b < srcBytes; b++) {
        int bits = validity.get(b) & 0xFF;
        if (b == srcBytes - 1 && (numRows & 7) != 0) {
          bits |= (0xFF << (numRows & 7)) & 0xFF;
        }
        long low = firstByte + b;
        valid.setByte(low, (byte) (valid.getByte(low) & ((bits << shift) | ((1 << shift) - 1))));
        if ((b << 3) + 8 - shift < numRows) {
          valid.setByte(low + 1,
              (byte) (valid.getByte(low + 1) & ((bits >>> (8 - shift)) | (0xFF << shift))));
        }
      }
      nullCount += nulls;
    }
  }

  /**
   * Accepts a byte array containing the two's-complement representation of the unscaled value, which
   * is in big-endian byte-order. Then, transforms it into the representation of cuDF Decimal128 for
   * appending.
   * This method is more efficient than `append(BigInteger unscaledVal)` if we can directly access the
   * two's-complement representation of a BigDecimal without encoding via the method `toByteArray`.
   */
  public long appendDecimal128(byte[] binary) {
    growFixedWidthBuffersAndRows();
    assert type.getTypeId().equals(DType.DTypeEnum.DECIMAL128);
    assert currentIndex < rows;
    assert binary.length <= type.getSizeInBytes();
    byte[] cuBinary = convertDecimal128FromJavaToCudf(binary);
    data.setBytes(currentIndex++ << bitShiftBySize, cuBinary, 0, cuBinary.length);
    return cuBinary.length;
  }

  public RapidsHostColumnBuilder getChild(int index) {
    return childBuilders.get(index);
  }

  /**
   * Finish and create the immutable ColumnVector, copied to the device.
   */
  public final ColumnVector buildAndPutOnDevice() {
    try (HostColumnVector tmp = build()) {
      return tmp.copyToDevice();
    }
  }

  @Override
  public void close() {
    if (data != null) {
      data.close();
      data = null;
    }
    if (valid != null) {
      valid.close();
      valid = null;
    }
    if (offsets != null) {
      offsets.close();
      offsets = null;
    }
    for (RapidsHostColumnBuilder childBuilder : childBuilders) {
      childBuilder.close();
    }
  }

  @Override
  public String toString() {
    StringJoiner sj = new StringJoiner(",");
    for (RapidsHostColumnBuilder cb : childBuilders) {
      sj.add(cb.toString());
    }
    return "RapidsHostColumnBuilder{" +
        "type=" + type +
        ", children=" + sj +
        ", data=" + data +
        ", valid=" + valid +
        ", currentIndex=" + currentIndex +
        ", nullCount=" + nullCount +
        ", estimatedRows=" + estimatedRows +
        ", populatedRows=" + rows +
        '}';
  }
}
